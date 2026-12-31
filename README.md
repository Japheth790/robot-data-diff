# robot-data-diff

[![CI](https://github.com/Japheth790/robot-data-diff/actions/workflows/ci.yml/badge.svg)](https://github.com/Japheth790/robot-data-diff/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/robot-data-diff)](https://pypi.org/project/robot-data-diff/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Japheth790/robot-data-diff/blob/main/notebooks/try-robot-data-diff.ipynb)

**1 in 16 public robot datasets changed their existing data between
revisions. Would you have noticed?**

We checked 114 public LeRobot datasets (random sample, earliest vs latest
revision): 7 of them — 6.1% — had existing episode values changed, not just
episodes added. Only 2 of the 7 were the pure silent case; the rest changed
existing episodes alongside additions or removals. Either way, if you pinned
nothing, you trained on different data than last time.

`robot-data-diff` tells you exactly what changed between two versions of a
LeRobot dataset, episode by episode. CPU-only, pure Python, no GPU, no
account, and it never downloads videos.

```bash
pip install robot-data-diff
robot-data-diff diff lerobot/svla_so100_pickplace@a440cbb2 lerobot/svla_so100_pickplace@main --max-show 3
```

Real output: same 50 episodes, same lengths, but two joint dimensions changed
on every episode (dim 1 mirrored: `new = 90 − old`; dim 2 shifted:
`new = old − 90`). This did **not** come from the v2.1 → v3.0 format
conversion. LeRobot changed these joints on Jul 16, 2026, in a documented
commit titled "Fix SO-arm joint frame", well after the conversion:

```text
========================================================================
robot-data-diff  —  episode-aware dataset diff
========================================================================
A: lerobot/svla_so100_pickplace@a440cbb2   (v2.1, 50 episodes, 30 fps)
B: lerobot/svla_so100_pickplace@main   (v3.0, 50 episodes, 30 fps)

Episodes: 50 -> 50 (+0 added, -0 removed, ~50 changed, =0 unchanged)

CHANGED EPISODES (50):
  [ep 0] length 454 -> 454 (+0 frames)
           frames: ordered action/state frames differ
           d(action_min)  [+0.0000, -184.5703, -90.0000, +0.0000, +0.0000, +0.0000]
           d(action_max)  [+0.0000, -184.5703, -90.0000, +0.0000, +0.0000, +0.0000]
           d(action_mean) [+0.0000, -213.7291, -89.9998, +0.0000, +0.0001, +0.0000]
           ...
  ... and 47 more changed episodes (raise --max-show to see them)

DATASET-LEVEL CHANGES:
  ! codebase_version: v2.1 -> v3.0

Schema: identical feature sets.
```

The fix is in the dataset's commit history, but a training script that loads
the dataset without a pinned commit gets no warning. A policy trained on the
old joint convention and evaluated on the new one can misbehave on two joints.
That is the "was it the code or the data?" case this tool exists for.

**Try it with no install:** https://huggingface.co/spaces/Japheth24/robot-data-diff

Honest limits: this is a diff, not a validator — it tells you what changed,
not whether your data is good. It never downloads video, so video-only
changes are invisible. The 1-in-16 figure is earliest-vs-latest revision
over each dataset's lifetime (7/114, 95% interval 3.0%–12.1%), metadata
stats only, so it is a floor, not a ceiling.

## Does the LeRobot v2.1 → v3.0 conversion change your data?

**Not in what we checked.**

- **Action and state:** identical in the 15 most-downloaded `lerobot` datasets
  that have both a `v2.1` and a `v3.0` tag (Dec 29, 2026): 4,313 episodes, with
  no changes in length, tasks, schema or fps. `svla_so100_pickplace` and
  `svla_so100_stacking` differ at today's `v3.0` tag only because of the later
  joint fix above.
- **Camera video:** 84,912 of 84,912 decoded frames identical in 3 of the 15:
  `pusht`, `aloha_sim_transfer_cube_human` and `svla_so100_pickplace` at its
  first v3.0 commit (Dec 31, 2026). This used a separate script, because
  `robot-data-diff` does not compare video.

Not checked: video in the other 12 datasets, and `metaworld_mt50`, skipped
because its data is over 3 GB. This is 15 official datasets chosen by a fixed
rule, not a rate for the whole Hub.

Methods, commits and limits:
[action and state](https://discuss.huggingface.co/t/194890),
[video](https://discuss.huggingface.co/t/195220).

## Install

```bash
pip install robot-data-diff
```

Python 3.10+. Dependencies: `pyarrow`, `pandas`, `numpy`, `huggingface_hub`.

## Usage

```bash
# two local dataset directories
robot-data-diff diff ./my_dataset_v1 ./my_dataset_v2

# Hugging Face ids, optionally pinned to a revision (branch, tag or commit)
robot-data-diff diff lerobot/pusht ./my_local_copy
robot-data-diff diff lerobot/pusht@main lerobot/pusht@<commit-sha>

# link the diff to a policy checkpoint and write an HTML report
robot-data-diff diff v1 v2 --checkpoint ckpt-42 --html report.html

# metadata only: skips (and doesn't download) data/; fastest
robot-data-diff diff v1 v2 --no-quality
```

Each side is a local path or a Hugging Face dataset id (`org/repo`,
`org/repo@revision`, or `hf://org/repo@revision`).

| Option | What it does |
|---|---|
| `--format text\|json\|markdown` | what to print on stdout (default `text`) |
| `--html OUT` / `--json OUT` | also write an HTML report / the JSON result to a file |
| `--checkpoint LABEL` | record which policy checkpoint this diff belongs to |
| `--no-quality` | skip idle/spike heuristics and read only metadata unless `--verify-stats` or `--match-by content` needs frames |
| `--verify-tasks` | check v3 frame task labels against episode tasks when reading frames |
| `--verify-stats` | recompute per-episode length and min/max/mean/std from `data/` and flag stale metadata |
| `--match-by auto\|index\|content` | pair identical episodes first (default `auto`: frame hash, else stats fingerprint), so deleted/reordered episodes report as removed/*moved*; `content` requires frame hashes; `index` is the legacy strict `episode_index` pairing |
| `--episodes 0-50,99` | only diff these episode indices |
| `--task "pick cube"` | only diff episodes whose task (in A or B) contains the text; repeatable |
| `--max-show N` | truncate long episode lists with "... and K more" |
| `--fail-on RULES` | exit 1 when a rule hits (see [Use in CI](#use-in-ci)) |
| `--cache-dir DIR` | where to keep Hugging Face downloads |
| `--verbose` | show full tracebacks on errors |

## What the report shows

- **Episode inventory:** counts, plus episodes added / removed / changed /
  moved
- **Per-episode deltas** for changed episodes: frame count, task strings,
  and per-dimension min/max/mean/std deltas for *every* numeric feature
  that changed (`action`, `observation.state`, rewards, ...), plus
  idle-ratio and spike-count deltas
- **Task inventory:** episodes per task, old → new
- **Dataset-level changes:** `fps`, `robot_type`, `codebase_version`
- **Schema drift:** features added / removed / changed dtype, shape, or
  per-dimension `names` (e.g. swapped joint names)
- **Stale metadata** (with `--verify-stats`): metadata stats that disagree
  with the frames in `data/`
- **Quality summary:** mean idle-frame ratio and total action spikes,
  old → new (lightweight CPU heuristics, not a full validator)

The HTML report ([example](demo/diff-demo-report.html)) is one
self-contained file: summary cards, a sortable changed-episodes table,
colour-coded deltas, an episode-length histogram for A vs B, and dark mode.

## How "changed" is detected

An episode is **changed** when the same episode exists on both sides but
its fingerprint differs. The fingerprint is:

- length (frame count) and the sorted task strings
- min / max / mean / std of every feature in the per-episode stats
  (`meta/episodes/` in v3.0, `meta/episodes_stats.jsonl` in v2.1),
  rounded to 6 decimals so float noise isn't reported
- idle ratio and spike count computed from `action` in `data/` (unless
  `--no-quality`)

Some things are deliberately left out:

- LeRobot's bookkeeping columns (`index`, `frame_index`, `timestamp`,
  `episode_index`, `task_index`). Their stats only describe where an
  episode sits in the dataset; removing episode 3 shifts the global
  `index` of every later episode without changing their data.
- Features that exist on only one side. A feature added to the whole
  dataset is schema drift, not 2,000 changed episodes.

By default (`--match-by auto`) identical episodes are paired first — by a
SHA-1 of their ordered `action` + `observation.state` frames when data was
read, else by their stats fingerprint — so deleting a middle episode
reports that episode as removed and the shifted ones as `moved: 12 -> 11`,
not as a run of changed episodes. Episodes that weren't matched as
identical are then paired by index (edited in place → changed), and
anything left over is added or removed. `--match-by index` restores the
legacy strict `episode_index` pairing; `--match-by content` requires frame
hashes. An episode whose ordered frames differ counts as changed even when
every stat is identical (e.g. shuffled frames), unless `--no-quality`
skipped reading `data/`.

Per-episode stats come from the dataset's metadata. If someone edited
`data/` without regenerating the metadata, run with `--verify-stats` to
catch it.

### Check v3 task labels

Run `robot-data-diff diff A B --verify-tasks` to check each side separately.
[LeRobot's positional lookup](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/datasets/utils.py#L174-L176)
uses the frame's `task_index` as a row number in `meta/tasks.parquet`.
Reordering those rows can change the instruction while episode tasks and
action/state frames stay identical.

For episodes with declared tasks, a label outside that list or an unavailable
lookup produces one `task_lookup` entry in that side's `metadata_warnings`.
This checks membership only. It cannot see a swap between two declared
tasks. It leaves matching, counts and CI rules alone. It skips v2.
For v3, omit `--no-quality` unless `--verify-stats` or `--match-by content`
already reads the frames.

## Use in CI

`--fail-on` turns the diff into a gate. Exit codes: **0** OK, **1** a rule
hit, **2** error (bad path, not a LeRobot dataset, bad rule, ...).

```bash
robot-data-diff diff my-org/teleop-data@main my-org/teleop-data@candidate \
    --fail-on "schema,fps,removed,changed>5%,idle-increase>0.05"
```

| Rule | Fails when |
|---|---|
| `schema` | any feature added, removed, or changed dtype/shape |
| `fps`, `robot_type`, `codebase_version` | that field of `meta/info.json` changed |
| `dataset` | any of the three above changed |
| `tasks` | the number of episodes per task changed |
| `stale` | `--verify-stats` found metadata that disagrees with `data/` |
| `added`, `removed`, `changed`, `moved` | the count is > 0; or use `>N`, `>=N`, `>N%` (percent of A's episodes) |
| `idle-increase>X` | mean idle-frame ratio rose by more than X |
| `spikes-increase>N` | total action spikes rose by more than N |

Each hit is printed to stderr as `fail-on: changed>5%: 12 changed = 6.0% of
200 episodes in A`, and recorded under `"fail_on"` in the JSON output.

A GitHub Actions job that gates a dataset revision and writes the diff to
the job summary:

```yaml
name: dataset-diff
on: workflow_dispatch

jobs:
  diff:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install robot-data-diff
      - name: Diff dataset revisions
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}   # only needed for private datasets
        run: |
          robot-data-diff diff my-org/teleop-data@main my-org/teleop-data@candidate \
            --format markdown --max-show 50 --json diff.json \
            --fail-on "schema,fps,removed,changed>5%" >> "$GITHUB_STEP_SUMMARY"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: dataset-diff
          path: diff.json
```

`--format markdown` output can also be pasted straight into a PR comment or
a Hugging Face discussion.

## Use from Python

```python
import robot_data_diff as rdd

a = rdd.load_dataset("lerobot/pusht@v2.1")
b = rdd.load_dataset("lerobot/pusht@v3.0", verify_stats=True)
result = rdd.diff_datasets(a, b, checkpoint="ckpt-42")

print(rdd.render_text(result))
print(len(result.changed), "changed episodes")
for d in result.changed:
    print(d.index, d.d_length, d.feature_deltas.get("action"))

data = result.to_dict()          # JSON-ready, "schema_version": 1
html = rdd.render_html(result)   # or rdd.render_markdown(result)
```

`load_dataset(ref, cache_dir=None, with_quality=True, verify_stats=False,
content_hash=False, verify_tasks=False)` returns a `DatasetView`. `diff_datasets(a, b,
checkpoint=None, match_by="auto")` returns a `DiffResult`; pass
`match_by="content"` to require frame hashes, or `match_by="index"` for
the legacy strict pairing.
Loader errors raise `DatasetError` (a `ValueError`). The JSON layout is
documented in [docs/json-schema.md](docs/json-schema.md).

## Supported formats

- **LeRobot v3.0**: `meta/info.json`, `meta/episodes/chunk-*/file-*.parquet`,
  `data/chunk-*/file-*.parquet`.
- **LeRobot v2.1** (and v2.0): `meta/info.json`, `meta/episodes.jsonl`,
  `meta/episodes_stats.jsonl`, `data/chunk-*/episode_*.parquet`.

Both formats are tested with synthetic fixtures in CI, and against the real
`lerobot/pusht@v2.1` and `@v3.0` releases in the network tests
(`pytest -m network`). You can diff across formats, e.g. to check that a
v2.1 → v3.0 conversion didn't change any data.

RLDS, Zarr, HDF5 and rosbag are out of scope (LeRobot only).

## FAQ

**Why aren't videos downloaded?** Every number in the report comes from
`meta/` and the parquet files in `data/`. Videos are usually most of a
dataset's size, and decoding them would need a GPU or a lot of CPU time.
Per-episode image/video stats (when LeRobot recorded them in the metadata)
are still compared.

**How does caching work?** Without `--cache-dir`, downloads go to the
standard Hugging Face cache (`~/.cache/huggingface/hub`) and are reused on
the next run. With `--cache-dir DIR`, each `repo@revision` gets its own
subfolder, so two revisions never mix files. `--no-quality` downloads only
`meta/**`; a later full run fetches `data/**` on top.

**Private or gated datasets?** Log in with `huggingface-cli login` or set
`HF_TOKEN`; `huggingface_hub` picks it up.

**How fast is it?** On a synthetic 5,000-episode × 100-frame dataset
(`benchmarks/bench_load.py`), loading one side takes about 0.4 s for v3.0
and 3.5 s for v2.1 (one file per episode), or about 0.25 s for either with
`--no-quality`.

**My proxy's `no_proxy` breaks Hugging Face downloads.** Some proxy setups
put IPv6 entries in `no_proxy` that `httpx` can't parse. Set
`RDD_STRIP_NO_PROXY=1` and the tool drops `no_proxy`/`NO_PROXY` for its own
process.

## Honest limits

- This is a **diff**, not a validator: it tells you *what changed* between
  revisions, not whether your data is good.
- Change detection uses per-episode summary stats plus, when `data/` was
  read, a hash of the ordered `action` + `observation.state` frames — so
  shuffled frames are flagged, but changes in other frame columns (rewards,
  images) are only seen through their stats. With `--no-quality` (metadata
  only) frame-level changes are invisible.
- The idle/spike heuristics are deliberately simple; treat them as a
  prompt to look, not a verdict.

## Reproduce the demo

```bash
# a local copy of pusht v3.0 (meta + data only; `hf` ships with huggingface_hub >= 0.34)
hf download lerobot/pusht --repo-type dataset \
    --include "meta/*" --include "data/*" --local-dir testdata/pusht
python demo/make_modified_fixture.py             # builds testdata/pusht_v2
robot-data-diff diff testdata/pusht testdata/pusht_v2 \
    --checkpoint ckpt-42 --html demo/diff-demo-report.html
```

## Related work

- [openbot-data](https://github.com/openbotai/openbot-data) (MIT) is a
  broader robot-data toolkit whose `openbot-data diff` compares two
  *snapshot files* (`snapshot` first, then `diff`, with `--fail-on breaking`
  for CI). robot-data-diff is narrower on purpose: it diffs two dataset
  revisions *directly* (local dirs or Hugging Face ids, no snapshot step),
  episode by episode, with per-episode stat deltas.

## Contributing

Bug reports and PRs are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and
[CHANGELOG.md](CHANGELOG.md).

## License

Apache-2.0
