"""Load LeRobot datasets (v2.1 and v3.0) from a local path or a Hugging Face repo id.

v3.0 layout (current):
    meta/info.json                  codebase_version "v3.0", fps, features, totals
    meta/episodes/chunk-*/file-*.parquet   one row per episode; includes
        episode_index, tasks, length, and per-episode stats/action/min|max|mean
    meta/tasks.parquet              task_index -> task string (in the index)
    data/chunk-*/file-*.parquet     frames: episode_index, frame_index,
        timestamp, action, observation.state, ...

v2.1 layout (legacy, still common on the Hub):
    meta/info.json                  codebase_version "v2.1", fps, features
    meta/episodes.jsonl             episode_index, tasks, length (one JSON/line)
    meta/episodes_stats.jsonl       per-episode min/max/mean/std per feature
    meta/tasks.jsonl                task_index -> task
    data/chunk-*/episode_*.parquet  one parquet per episode with the frames

Videos are never read — everything here is metadata + data parquet only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .stats import STAT_KEYS, action_quality

# Columns LeRobot adds to every dataset. Their stats describe position in the
# dataset (e.g. the global frame `index` shifts when an earlier episode is
# removed), not the recorded data, so they are left out of change detection.
BOOKKEEPING_FEATURES = frozenset(
    {"index", "episode_index", "frame_index", "timestamp", "task_index"})


@dataclass
class EpisodeInfo:
    index: int
    length: int
    tasks: list = field(default_factory=list)
    # per-feature stats from the dataset metadata: feature -> {stat: [floats]}
    stats: dict = field(default_factory=dict)
    idle_ratio: float | None = None
    spike_count: int | None = None
    # sha1 of the raw action + observation.state frames (content_hash=True)
    content_hash: str | None = None

    def stat(self, feature: str, name: str) -> list | None:
        return self.stats.get(feature, {}).get(name)

    @property
    def action_min(self):
        return self.stat("action", "min")

    @property
    def action_max(self):
        return self.stat("action", "max")

    @property
    def action_mean(self):
        return self.stat("action", "mean")

    @property
    def state_min(self):
        return self.stat("observation.state", "min")

    @property
    def state_max(self):
        return self.stat("observation.state", "max")


@dataclass
class DatasetView:
    name: str
    version: str
    fps: float | None
    features: dict  # feature name -> {"dtype": str, "shape": list}
    episodes: dict  # episode_index -> EpisodeInfo
    root: Path
    robot_type: str | None = None
    # filled by load_dataset(verify_stats=True): metadata stats that disagree
    # with a recomputation from data/ (stale meta after editing data)
    stats_verified: bool = False
    stats_mismatches: list = field(default_factory=list)
    # problems in the episode metadata itself, e.g. one episode_index listed
    # twice with different lengths: [{"episode", "issue", "detail"}]
    metadata_warnings: list = field(default_factory=list)
    # episode_index -> every conflicting EpisodeInfo, in file order; used to
    # pick the entry that matches data/ when frames are read
    duplicate_candidates: dict = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# reference resolution: local path or Hugging Face id
# ---------------------------------------------------------------------------

def _strip_no_proxy():
    # Opt-in workaround: some proxy setups put IPv6 entries in no_proxy that
    # httpx fails to parse. Only touch the environment when asked to.
    if os.environ.get("RDD_STRIP_NO_PROXY") != "1":
        return
    for k in ("no_proxy", "NO_PROXY"):
        os.environ.pop(k, None)


def _namespaced_cache_dir(cache_dir: str | Path, repo_id: str,
                          revision: str) -> Path:
    """Give each repo@revision its own subdirectory under cache_dir.

    snapshot_download() never evicts stale files from local_dir, so pointing
    two different repos/revisions at one flat directory silently mixes files
    and produces wrong diffs. Namespacing keeps every download isolated while
    still reusing the cache when the same ref is diffed again.
    """
    def safe(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]", "_", s)

    return (Path(cache_dir) / safe(repo_id.replace("/", "__"))
            / safe(revision or "main"))


class DatasetError(ValueError):
    """A dataset reference can't be resolved or doesn't look like LeRobot."""


def _looks_like_path(ref: str) -> bool:
    # Hub ids are exactly "org/name"; anything else that doesn't exist on
    # disk is a mistyped local path and must not be sent to the Hub.
    return (ref.startswith((".", "/", "~")) or "\\" in ref or ":" in ref
            or ref.count("/") != 1)


def resolve_ref(ref: str, cache_dir: str | Path | None = None,
                with_data: bool = True) -> Path:
    """Turn a dataset reference into a local directory Path.

    Accepts a local path, or a Hugging Face dataset id like
    "lerobot/pusht" or "lerobot/pusht@<revision>".  HF downloads fetch
    meta/** and data/** only — videos are skipped.  When cache_dir is given,
    each repo@revision gets its own subdirectory inside it, so diffs never
    read each other's files.
    """
    p = Path(ref).expanduser()
    if p.exists():
        if not p.is_dir():
            raise DatasetError(f"'{ref}' is a file, not a dataset directory")
        return p
    repo_id, _, revision = ref.removeprefix("hf://").partition("@")
    if not ref.startswith("hf://") and _looks_like_path(repo_id):
        raise DatasetError(f"'{ref}' does not exist (not a local directory, and "
                           "not a Hugging Face id like 'lerobot/pusht[@rev]')")
    _strip_no_proxy()
    from huggingface_hub import snapshot_download

    local_dir = (_namespaced_cache_dir(cache_dir, repo_id, revision)
                 if cache_dir is not None else None)
    try:
        local = snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision or None,
            allow_patterns=["meta/**", "data/**"] if with_data else ["meta/**"],
            local_dir=local_dir,
        )
    except Exception as e:
        first = (str(e).strip().splitlines() or [type(e).__name__])[0]
        raise DatasetError(f"'{ref}' is not a local directory, and downloading it "
                           f"from the Hugging Face Hub failed: {first}") from e
    return Path(local)


def _as_list(v):
    if v is None:
        return None
    return [float(x) for x in np.asarray(v, dtype=np.float64).ravel()]


def _put_stat(stats: dict, feature: str, stat: str, value) -> None:
    """Store one numeric stat if it is one we track; skip anything else."""
    if feature in BOOKKEEPING_FEATURES or stat not in STAT_KEYS or value is None:
        return
    try:
        stats.setdefault(feature, {})[stat] = _as_list(value)
    except (TypeError, ValueError):
        pass  # non-numeric stat; ignore


def _json_like(v):
    """Normalise a JSON value from info.json for stable comparison."""
    if isinstance(v, dict):
        return {str(k): _json_like(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_like(x) for x in v]
    return v


def _feature_specs(info: dict) -> dict:
    """Feature name -> spec kept for schema-drift comparison.

    Keeps `names` (the per-dimension joint/feature names) when present:
    swapping two joint names relabels every frame without changing dtype,
    shape or any stat, so dropping `names` made that swap invisible.
    `names: null` is omitted so datasets that spell it out compare equal
    to datasets that leave it out.
    """
    features = {}
    for k, v in (info.get("features") or {}).items():
        v = v or {}
        spec = {"dtype": str(v.get("dtype")), "shape": list(v.get("shape") or [])}
        if v.get("names") is not None:
            spec["names"] = _json_like(v["names"])
        features[k] = spec
    return features


# ---------------------------------------------------------------------------
# v3 loader
# ---------------------------------------------------------------------------

def _load_v3(root: Path, name: str) -> DatasetView:
    info = json.loads((root / "meta" / "info.json").read_text())
    features = _feature_specs(info)
    fps = info.get("fps")

    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise DatasetError(f"no episode metadata found under {root}/meta/episodes")
    episodes: dict[int, EpisodeInfo] = {}
    seen: dict[int, list[tuple[str, EpisodeInfo]]] = {}
    for f in ep_files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        stat_cols = [c for c in names if c.startswith("stats/") and c.count("/") >= 2]
        base = [c for c in ("episode_index", "length", "tasks") if c in names]
        cols = pf.read(columns=base + stat_cols).to_pydict()
        n = len(cols["episode_index"])
        parsed = [(c, *c[len("stats/"):].rsplit("/", 1)) for c in stat_cols]
        for i in range(n):
            idx = int(cols["episode_index"][i])
            ep = EpisodeInfo(
                index=idx,
                length=int(cols["length"][i]),
                tasks=[str(t) for t in (cols.get("tasks", [None] * n)[i] or [])],
            )
            for col, feat, stat in parsed:
                _put_stat(ep.stats, feat, stat, cols[col][i])
            seen.setdefault(idx, []).append((str(f.relative_to(root)), ep))
            episodes[idx] = ep
    ds = DatasetView(name=name, version=str(info.get("codebase_version", "")),
                     fps=fps, features=features, episodes=episodes, root=root,
                     robot_type=info.get("robot_type"))
    _note_duplicates(ds, seen)
    return ds


def _note_duplicates(ds: DatasetView, seen: dict) -> None:
    """Warn about an episode_index listed more than once with different data.

    Exact repeats are harmless and ignored. Conflicting entries (e.g. a stale
    35-frame row left in an old metadata file next to the real 469-frame
    row) used to be resolved silently by "last file wins". The last entry
    is still the default, but the conflict is now reported, and
    _resolve_duplicates() replaces it with the entry that matches data/
    when frames are read.
    """
    for idx, entries in sorted(seen.items()):
        if len(entries) < 2:
            continue
        sigs = {(e.length, tuple(sorted(e.tasks)),
                 json.dumps(e.stats, sort_keys=True, default=str))
                for _, e in entries}
        if len(sigs) < 2:
            continue
        ds.duplicate_candidates[idx] = [e for _, e in entries]
        listed = ", ".join(f"{e.length} frames in {f}" for f, e in entries)
        ds.metadata_warnings.append({
            "episode": idx, "issue": "duplicate_episode_index",
            "detail": f"listed {len(entries)} times with different values "
                      f"({listed}); using the last entry",
        })


def _resolve_duplicates(ds: DatasetView, frames: dict) -> None:
    """Pick, for each conflicting duplicate, the entry whose length matches
    the rows actually present in data/ (only if exactly one does)."""
    for w in ds.metadata_warnings:
        idx = w["episode"]
        if w["issue"] != "duplicate_episode_index":
            continue
        cols = frames.get(idx)
        if not cols:
            continue
        rows = len(next(iter(cols.values())))
        matching = [e for e in ds.duplicate_candidates.get(idx, [])
                    if e.length == rows]
        if len({id(e) for e in matching}) == 1:
            ds.episodes[idx] = matching[0]
            w["detail"] = w["detail"].replace(
                "using the last entry",
                f"using the {rows}-frame entry, which matches data/")
        else:
            w["detail"] = w["detail"].replace(
                "using the last entry",
                f"data/ has {rows} rows; using the last entry")


def _note_missing_rows(ds: DatasetView, frames: dict) -> None:
    """Warn about metadata episodes with no rows in data/ (only when some
    data was read at all, so a metadata-only snapshot stays quiet)."""
    if not frames:
        return
    for idx in sorted(ds.episodes):
        if idx not in frames:
            ds.metadata_warnings.append({
                "episode": idx, "issue": "no_data_rows",
                "detail": "listed in metadata but has no rows in data/",
            })


# ---------------------------------------------------------------------------
# v2 loader (documented v2.1 layout)
# ---------------------------------------------------------------------------

def _load_v2(root: Path, name: str) -> DatasetView:
    info = json.loads((root / "meta" / "info.json").read_text())
    features = _feature_specs(info)
    fps = info.get("fps")

    episodes: dict[int, EpisodeInfo] = {}
    ep_path = root / "meta" / "episodes.jsonl"
    if not ep_path.exists():
        raise DatasetError(f"{root}: v2 dataset without meta/episodes.jsonl")
    for line in ep_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        idx = int(rec["episode_index"])
        episodes[idx] = EpisodeInfo(
            index=idx,
            length=int(rec.get("length", 0)),
            tasks=[str(t) for t in (rec.get("tasks") or [])],
        )

    stats_path = root / "meta" / "episodes_stats.jsonl"
    if stats_path.exists():
        for line in stats_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ep = episodes.get(int(rec["episode_index"]))
            if ep is None:
                continue
            # real v2.1 nests under "stats"; accept older flat files too
            feats = rec.get("stats") or rec.get("features") or rec
            for feat, fstats in feats.items():
                if isinstance(fstats, dict):
                    for stat, value in fstats.items():
                        _put_stat(ep.stats, feat, stat, value)

    ds = DatasetView(name=name, version=str(info.get("codebase_version", "")),
                     fps=fps, features=features, episodes=episodes, root=root,
                     robot_type=info.get("robot_type"))
    return ds


# ---------------------------------------------------------------------------
# frame data (data/**/*.parquet), read column-wise with pyarrow + numpy
# ---------------------------------------------------------------------------

def _data_files(ds: DatasetView) -> list[Path]:
    pattern = "episode_*.parquet" if ds.version.startswith("v2") else "*.parquet"
    return sorted((ds.root / "data").rglob(pattern))


def _v2_file_episode(f: Path) -> int | None:
    """Episode index from a v2 file name like episode_000123.parquet."""
    if not f.stem.startswith("episode_"):
        return None
    try:
        return int(f.stem.split("_")[-1])
    except ValueError:
        return None


def _is_numeric(t: pa.DataType) -> bool:
    return pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)


def _vector_column(col: pa.ChunkedArray) -> np.ndarray:
    """(N, D) array (native dtype) from a list, fixed-size-list or scalar column."""
    arr = col.combine_chunks()
    n = len(arr)
    if _is_numeric(arr.type):
        return arr.to_numpy(zero_copy_only=False).reshape(n, 1)
    t = arr.type
    if (pa.types.is_list(t) or pa.types.is_large_list(t)
            or pa.types.is_fixed_size_list(t)) and arr.null_count == 0 and n:
        flat = pc.list_flatten(arr)
        if _is_numeric(flat.type) and len(flat) % n == 0:
            lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False)
            if (lens == len(flat) // n).all():
                return flat.to_numpy(zero_copy_only=False).reshape(n, -1)
    # ragged, nested or null-containing rows: slow but always correct
    return np.stack([np.asarray(v, dtype=np.float64).ravel() for v in arr.to_pylist()])


def _task_column(col: pa.ChunkedArray) -> np.ndarray:
    """One position per frame. Preserve missing IDs without promoting a shard to float."""
    if pa.types.is_signed_integer(col.type) and not col.null_count:
        return col.to_numpy()

    def position(value):
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        return value if type(value) is int else None

    return np.fromiter(map(position, col.to_pylist()), dtype=object, count=len(col))


def _scan_frames(files: list[Path], columns: list[str]) -> dict[int, dict[str, np.ndarray]]:
    """Read `columns` from data files, grouped as {episode: {column: (T, D) array}}.

    Task positions are one-dimensional. Only the requested columns are read
    (plus episode_index when needed).
    Frames keep their on-disk order; an episode split across files is joined
    in file order.
    """
    parts: dict[int, dict[str, list]] = {}
    for f in files:
        file_ep = _v2_file_episode(f)
        # an open OSFile skips pyarrow's per-path filesystem resolution, which
        # dominates when v2.1 datasets have thousands of small files
        with pa.OSFile(str(f)) as fh:
            pf = pq.ParquetFile(fh)
            names = set(pf.schema_arrow.names)
            cols = [c for c in columns if c in names]
            if not cols or (file_ep is None and "episode_index" not in names):
                continue
            table = pf.read(columns=cols + (["episode_index"] if file_ep is None else []))
        arrays = {c: _task_column(table[c]) if c == "task_index" else _vector_column(table[c])
                  for c in cols}
        if file_ep is not None:
            groups = [(file_ep, slice(None))]
        else:
            ep = table.column("episode_index").to_numpy()
            if len(ep) and (np.diff(ep) < 0).any():
                order = np.argsort(ep, kind="stable")
                ep = ep[order]
                arrays = {c: a[order] for c, a in arrays.items()}
            starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]) if len(ep) else []
            ends = list(starts[1:]) + [len(ep)]
            groups = [(int(ep[s]), slice(s, e)) for s, e in zip(starts, ends, strict=True)]
        for idx, sl in groups:
            d = parts.setdefault(idx, {})
            for c, a in arrays.items():
                d.setdefault(c, []).append(a[sl])
    return {idx: {c: v[0] if len(v) == 1 else np.concatenate(v) for c, v in d.items()}
            for idx, d in parts.items()}


def _verify_tasks(ds: DatasetView, task_ids: dict) -> None:
    """Check positional v3 lookup without changing the episode fingerprint."""
    import pandas as pd

    path = ds.root / "meta" / "tasks.parquet"
    labels = pd.read_parquet(path).index if path.is_file() else None

    def conflict(ep, ids):
        positions = dict.fromkeys(ids) if ids is not None else {}
        if ids is None or len(ids) != ep.length or None in positions:
            return "cannot check tasks without one integer task_index per frame"
        if labels is None:
            return "cannot check tasks without meta/tasks.parquet"
        for pos in positions:
            # LeRobot reads the row at this position, even if its stored ID differs.
            if not 0 <= pos < len(labels):
                return f"task_index {pos} is outside the zero-based task range"
            if not isinstance(labels[pos], str):
                return f"cannot check task_index {pos} without a string label in meta/tasks.parquet"
            if labels[pos] not in ep.tasks:
                return f"task_index {pos} selects a label absent from the episode tasks"
        return None

    for idx, ep in sorted(ds.episodes.items()):
        if ep.tasks and (detail := conflict(ep, task_ids.get(idx))):
            ds.metadata_warnings.append({"episode": idx, "issue": "task_lookup",
                                         "detail": detail})


def _verifiable_features(ds: DatasetView) -> list[str]:
    """Numeric (non-video, non-bookkeeping) features listed in info.json."""
    return [f for f, spec in ds.features.items()
            if f not in BOOKKEEPING_FEATURES
            and spec["dtype"].startswith(("float", "int", "uint", "bool"))]


def _verify_stats(ds: DatasetView, frames: dict, features: list[str]) -> None:
    """Recompute length and min/max/mean/std from frames; record disagreements."""
    def miss(idx, feat, stat, meta, data):
        ds.stats_mismatches.append({"episode": idx, "feature": feat, "stat": stat,
                                    "metadata": meta, "data": data})

    for idx in sorted(ds.episodes):
        ep, cols = ds.episodes[idx], frames.get(idx, {})
        n = len(next(iter(cols.values()))) if cols else 0
        if n != ep.length:
            miss(idx, None, "length", ep.length, n)
        for feat in features:
            if feat not in cols:
                continue
            x = cols[feat].astype(np.float64)
            for stat, val in (("min", x.min(0)), ("max", x.max(0)), ("mean", x.mean(0)),
                              ("std", x.std(0))):  # population std, as LeRobot
                meta = ep.stat(feat, stat)
                if meta is None:
                    continue
                if len(meta) != val.size or not np.allclose(meta, val, rtol=1e-4, atol=1e-5):
                    miss(idx, feat, stat, meta, _as_list(val))
    ds.stats_verified = True


HASHED_FEATURES = ("action", "observation.state")


def _add_content_hashes(ds: DatasetView, frames: dict) -> None:
    """Hash each episode's frames, in frame order, for matching across revisions.

    Order-sensitive on purpose: shuffling frames inside an episode leaves
    min/max/mean/std unchanged, so only an ordered hash can see it.
    Values are canonicalised to float64 (and NaN/-0.0 normalised) so a
    pure dtype conversion (float32 -> float64) is not a change.
    Tradeoff: hashing reads and copies every action/state frame once;
    that is the price of seeing reordering at all.
    """
    for idx, cols in frames.items():
        ep = ds.episodes.get(idx)
        if ep is None or not any(f in cols for f in HASHED_FEATURES):
            continue
        h = hashlib.sha1()
        for feat in HASHED_FEATURES:
            if feat in cols:
                x = np.asarray(cols[feat], dtype=np.float64) + 0.0
                if np.isnan(x).any():
                    x[np.isnan(x)] = np.nan
                x = np.ascontiguousarray(x)
                h.update(f"{feat}|{x.shape}|".encode())
                h.update(x.tobytes())
        ep.content_hash = h.hexdigest()


def _add_quality(ds: DatasetView, frames: dict) -> None:
    """Idle-ratio / spike-count per episode from its action frames."""
    for idx, cols in frames.items():
        ep = ds.episodes.get(idx)
        if ep is not None and "action" in cols:
            ep.idle_ratio, ep.spike_count = action_quality(cols["action"])


# ---------------------------------------------------------------------------

def load_dataset(ref: str, cache_dir: str | Path | None = None,
                 with_quality: bool = True,
                 verify_stats: bool = False,
                 content_hash: bool = False,
                 verify_tasks: bool = False) -> DatasetView:
    """Load a dataset reference into a DatasetView (v2.1 or v3.0).

    Metadata is always read. Frame data under data/ is read (and, for
    Hugging Face refs, downloaded) only when something needs it:
    with_quality (idle/spike heuristics), verify_stats (check the
    per-episode metadata stats against the frames) or content_hash (hash
    each episode's frames for diff_datasets(match_by="content")).

    with_quality also computes the order-sensitive content hash (it reads
    observation.state as well as action to do so): the default
    diff_datasets(match_by="auto") needs it to pair reindexed episodes
    correctly and to see frame reordering, which per-episode stats
    cannot. with_quality=False + content_hash=False stays metadata-only
    (no data/ read or download); auto matching then falls back to the
    stats fingerprint and cannot see frame reordering.

    verify_tasks checks v3 frame task indices against the episode's task
    list by row position. Requires a frame-reading mode and ignores v2.
    """
    read_data = with_quality or verify_stats or content_hash
    root = resolve_ref(ref, cache_dir, with_data=read_data)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise DatasetError(f"{root} does not look like a LeRobot dataset "
                           "(missing meta/info.json)")
    version = str(json.loads(info_path.read_text()).get("codebase_version", ""))
    name = ref if isinstance(ref, str) else str(ref)
    if version.startswith("v3"):
        if verify_tasks and not read_data:
            raise DatasetError("verify_tasks needs frame data (omit --no-quality)")
        ds = _load_v3(root, name)
    elif version.startswith("v2"):
        ds = _load_v2(root, name)
    else:
        raise DatasetError(f"{root}: unsupported LeRobot codebase_version {version!r} "
                           "(supported: v2.x, v3.x)")
    if read_data:
        verify = _verifiable_features(ds) if verify_stats else []
        columns = set(verify)
        if with_quality or content_hash:
            columns.update(HASHED_FEATURES)
        check_tasks = verify_tasks and version.startswith("v3")
        if check_tasks:
            columns.add("task_index")
        frames = _scan_frames(_data_files(ds), sorted(columns))
        if check_tasks:
            # Keep task-only rows out of length checks and duplicate resolution.
            task_ids = {i: cols.pop("task_index") for i, cols in frames.items()
                        if "task_index" in cols}
            frames = {i: cols for i, cols in frames.items() if cols}
        _resolve_duplicates(ds, frames)
        _note_missing_rows(ds, frames)
        if check_tasks:
            _verify_tasks(ds, task_ids)
        if with_quality:
            _add_quality(ds, frames)
        if verify_stats:
            _verify_stats(ds, frames, verify)
        if with_quality or content_hash:
            _add_content_hashes(ds, frames)
    return ds
