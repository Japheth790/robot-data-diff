"""0.3 correctness fixes: the four bugs verified against shipped 0.2.0.

Self-contained (own tiny v3 writer) so it does not depend on the
lerobot_fixtures helper used by the rest of the suite.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robot_data_diff.cli import main
from robot_data_diff.differ import diff_datasets
from robot_data_diff.loader import load_dataset
from robot_data_diff.report import render_text


def make_episodes(n=6, frames=10):
    eps = []
    for i in range(n):
        t = np.arange(frames, dtype=np.float32)
        action = np.stack([t * 0.1 + i, t * -0.05 + i * 2], axis=1).astype(np.float32)
        eps.append({"index": i, "action": action, "state": action + 0.5,
                    "tasks": ["pick cube"]})
    return eps


def _stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(),
            "mean": x.mean(0).tolist(), "std": x.std(0).tolist()}


def write_v3(root, episodes, action_names=("shoulder", "elbow"),
             state_names=("shoulder", "elbow")):
    root = Path(root)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0", "fps": 10, "robot_type": "testbot",
        "features": {
            "action": {"dtype": "float32", "shape": [2], "names": list(action_names)},
            "observation.state": {"dtype": "float32", "shape": [2],
                                  "names": list(state_names)},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    ep_cols = {"episode_index": [], "length": [], "tasks": []}
    for feat in ("action", "observation.state"):
        for stat in ("min", "max", "mean", "std"):
            ep_cols[f"stats/{feat}/{stat}"] = []
    data = {"episode_index": [], "frame_index": [], "timestamp": [],
            "index": [], "task_index": [], "action": [], "observation.state": []}
    g = 0
    for ep in episodes:
        ep_cols["episode_index"].append(ep["index"])
        ep_cols["length"].append(len(ep["action"]))
        ep_cols["tasks"].append(ep["tasks"])
        for feat, key in (("action", "action"), ("observation.state", "state")):
            for stat, vals in _stats(ep[key]).items():
                ep_cols[f"stats/{feat}/{stat}"].append(vals)
        for j in range(len(ep["action"])):
            data["episode_index"].append(ep["index"])
            data["frame_index"].append(j)
            data["timestamp"].append(j / 10.0)
            data["index"].append(g)
            data["task_index"].append(0)
            data["action"].append(ep["action"][j].tolist())
            data["observation.state"].append(ep["state"][j].tolist())
            g += 1
    pq.write_table(pa.table(ep_cols),
                   root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table(data), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def clone(eps):
    return copy.deepcopy(eps)


def test_middle_episode_deletion_default_matching_is_exact(tmp_path):
    a = make_episodes(n=6)
    b = [e for e in clone(a) if e["index"] != 2]
    for i, e in enumerate(b):
        e["index"] = i
    # default load + default diff: no --match-by content needed
    r = diff_datasets(load_dataset(str(write_v3(tmp_path / "a", a))),
                      load_dataset(str(write_v3(tmp_path / "b", b))))
    assert r.removed == [2]
    assert r.added == [] and r.changed == []
    assert r.moved == [(3, 2), (4, 3), (5, 4)]
    assert r.unchanged == 2
    assert ">3 moved" in render_text(r)


def test_middle_episode_deletion_metadata_only_is_exact(tmp_path):
    a = make_episodes(n=6)
    b = [e for e in clone(a) if e["index"] != 2]
    for i, e in enumerate(b):
        e["index"] = i
    kw = dict(with_quality=False)
    r = diff_datasets(load_dataset(str(write_v3(tmp_path / "a", a)), **kw),
                      load_dataset(str(write_v3(tmp_path / "b", b)), **kw))
    assert r.removed == [2] and r.changed == [] and r.added == []


def test_swapped_joint_names_are_flagged(tmp_path):
    eps = make_episodes(n=3)
    pa_ = write_v3(tmp_path / "a", eps)
    pb = write_v3(tmp_path / "b", clone(eps),
                  action_names=("elbow", "shoulder"),
                  state_names=("elbow", "shoulder"))
    r = diff_datasets(load_dataset(str(pa_)), load_dataset(str(pb)))
    changed = {f for f, _, _ in r.features_changed_specs}
    assert changed == {"action", "observation.state"}
    specs = {f: (sa, sb) for f, sa, sb in r.features_changed_specs}
    assert specs["action"][0]["names"] == ["shoulder", "elbow"]
    assert specs["action"][1]["names"] == ["elbow", "shoulder"]
    assert "SCHEMA DRIFT" in render_text(r)
    # and the CLI gate sees it as schema drift
    assert main(["diff", str(pa_), str(pb), "--fail-on", "schema"]) == 1


def test_shuffled_frames_within_episode_are_flagged(tmp_path):
    a = make_episodes(n=4)
    b = clone(a)
    b[1]["action"] = b[1]["action"][::-1].copy()   # same stats, new order
    b[1]["state"] = b[1]["state"][::-1].copy()
    r = diff_datasets(load_dataset(str(write_v3(tmp_path / "a", a))),
                      load_dataset(str(write_v3(tmp_path / "b", b))))
    assert [d.index for d in r.changed] == [1]
    assert r.changed[0].frames_changed is True
    assert r.changed[0].feature_deltas == {}       # stats really are identical
    assert r.unchanged == 3 and r.added == [] and r.removed == []
    assert "frames" in render_text(r)


def test_identical_datasets_with_nan_have_no_change(tmp_path):
    a = make_episodes(n=4)
    for ep in a:
        ep["action"][3, 0] = np.nan
        ep["state"][3, 0] = np.nan
    r = diff_datasets(load_dataset(str(write_v3(tmp_path / "a", a))),
                      load_dataset(str(write_v3(tmp_path / "b", clone(a)))))
    assert (r.added, r.removed, r.changed, r.unchanged) == ([], [], [], 4)
    assert r.features_changed == []


def test_nan_appearing_is_still_a_change(tmp_path):
    a = make_episodes(n=3)
    b = clone(a)
    b[0]["action"][2, 1] = np.nan
    b[0]["state"][2, 1] = np.nan
    r = diff_datasets(load_dataset(str(write_v3(tmp_path / "a", a))),
                      load_dataset(str(write_v3(tmp_path / "b", b))))
    assert [d.index for d in r.changed] == [0]
