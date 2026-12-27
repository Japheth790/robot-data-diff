"""Fixes from the 0.3.0 review (Hugging Face forum, Dec 2026).

1. --episodes / --task filtered before pairing, so a moved episode showed
   as an in-place change and the move was lost.
2. A v3 episode_index listed twice in meta/episodes with different values
   was resolved silently by "last file wins" (a stale entry could replace
   the real one).
3. The text report claimed "identical stats and frames" on metadata-only
   runs, where frames were never read.
"""
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from robot_data_diff.cli import main
from robot_data_diff.differ import diff_datasets
from robot_data_diff.filters import selected_indices
from robot_data_diff.loader import load_dataset
from robot_data_diff.report import render_markdown, render_text
from test_correctness_0_3 import clone, make_episodes, write_v3


def _delete_middle(tmp_path, drop=2, n=6):
    a = make_episodes(n=n)
    b = [e for e in clone(a) if e["index"] != drop]
    for i, e in enumerate(b):
        e["index"] = i
    return write_v3(tmp_path / "a", a), write_v3(tmp_path / "b", b)


def test_episode_filter_keeps_moves(tmp_path):
    pa_, pb = _delete_middle(tmp_path)
    a, b = load_dataset(str(pa_)), load_dataset(str(pb))
    keep = selected_indices(a, b, episodes={3})
    r = diff_datasets(a, b, keep=keep)
    # old 3 now lives at 2; new 3 is old 4. Both are moves, nothing changed.
    assert r.moved == [(3, 2), (4, 3)]
    assert r.changed == [] and r.added == [] and r.removed == []
    assert r.selection == [3]
    assert r.to_dict()["selection"] == [3]


def test_episode_filter_keeps_moves_metadata_only(tmp_path):
    pa_, pb = _delete_middle(tmp_path)
    kw = dict(with_quality=False)
    a, b = load_dataset(str(pa_), **kw), load_dataset(str(pb), **kw)
    r = diff_datasets(a, b, keep={3})
    assert r.moved == [(3, 2), (4, 3)] and r.changed == []


def test_episode_filter_still_shows_removed_selection(tmp_path):
    pa_, pb = _delete_middle(tmp_path)
    r = diff_datasets(load_dataset(str(pa_)), load_dataset(str(pb)), keep={2})
    # the deleted episode is reported; new 2 (old 3) is a move into the selection
    assert r.removed == [2]
    assert r.moved == [(3, 2)]
    assert r.changed == []


def test_cli_episode_filter_reports_move(tmp_path, capsys):
    pa_, pb = _delete_middle(tmp_path)
    assert main(["diff", str(pa_), str(pb), "--episodes", "3"]) == 0
    out = capsys.readouterr().out
    assert "3 -> 2" in out and "~0 changed" in out


def _add_stale_duplicate(root, episode=1, length=3):
    meta = root / "meta" / "episodes" / "chunk-000"
    tbl = pq.read_table(meta / "file-000.parquet")
    row = tbl.slice(episode, 1).to_pydict()
    row["length"] = [length]
    pq.write_table(pa.table(row, schema=tbl.schema), meta / "file-001.parquet")


def test_conflicting_duplicate_is_resolved_from_data(tmp_path):
    root = write_v3(tmp_path / "a", make_episodes(n=4))
    _add_stale_duplicate(root)
    ds = load_dataset(str(root))
    assert ds.episodes[1].length == 10        # the real entry, not the stale 3
    [w] = ds.metadata_warnings
    assert w["episode"] == 1 and w["issue"] == "duplicate_episode_index"
    assert "matches data/" in w["detail"]


def test_conflicting_duplicate_is_reported_metadata_only(tmp_path):
    root = write_v3(tmp_path / "a", make_episodes(n=4))
    _add_stale_duplicate(root)
    ds = load_dataset(str(root), with_quality=False)
    [w] = ds.metadata_warnings
    assert "using the last entry" in w["detail"]
    clean = load_dataset(str(write_v3(tmp_path / "b", make_episodes(n=4))),
                         with_quality=False)
    r = diff_datasets(clean, ds)
    assert r.b_metadata_warnings and not r.a_metadata_warnings
    assert "METADATA WARNINGS" in render_text(r)
    assert "Metadata warnings" in render_markdown(r)
    assert r.to_dict()["b"]["metadata_warnings"][0]["episode"] == 1


def test_exact_duplicate_rows_are_quiet(tmp_path):
    root = write_v3(tmp_path / "a", make_episodes(n=4))
    meta = root / "meta" / "episodes" / "chunk-000"
    tbl = pq.read_table(meta / "file-000.parquet")
    pq.write_table(tbl.slice(1, 1), meta / "file-001.parquet")
    assert load_dataset(str(root)).metadata_warnings == []


def test_episode_without_data_rows_is_reported(tmp_path):
    eps = make_episodes(n=4)
    root = write_v3(tmp_path / "a", eps)
    data = root / "data" / "chunk-000" / "file-000.parquet"
    tbl = pq.read_table(data)
    mask = pc.not_equal(tbl.column("episode_index"), 2)
    pq.write_table(tbl.filter(mask), data)
    ds = load_dataset(str(root))
    assert [(w["episode"], w["issue"]) for w in ds.metadata_warnings] == \
        [(2, "no_data_rows")]


def test_text_report_does_not_claim_frames_on_metadata_only_run(tmp_path):
    eps = make_episodes(n=4)
    pa_, pb = write_v3(tmp_path / "a", eps), write_v3(tmp_path / "b", clone(eps))
    kw = dict(with_quality=False)
    r = diff_datasets(load_dataset(str(pa_), **kw), load_dataset(str(pb), **kw))
    assert r.frames_compared is False
    assert r.to_dict()["frames_compared"] is False
    assert "frames not compared" in render_text(r)
    assert "identical stats and frames" not in render_text(r)
    r = diff_datasets(load_dataset(str(pa_)), load_dataset(str(pb)))
    assert r.frames_compared is True
    assert r.to_dict()["frames_compared"] is True
    assert "identical stats and frames" in render_text(r)
