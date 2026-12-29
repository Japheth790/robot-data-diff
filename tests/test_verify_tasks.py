"""Opt-in consistency check between positional v3 task labels and episode tasks."""
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robot_data_diff import DatasetError, diff_datasets, load_dataset
from robot_data_diff.cli import main

from lerobot_fixtures import make_episodes, write_v21, write_v30


def _episodes():
    eps = make_episodes(n=3, T=2, task="Clean")
    eps[1]["tasks"] = ["Align"]
    return eps


def test_reversed_task_rows(tmp_path, capsys):
    a = write_v30(tmp_path / "a", _episodes())
    b = write_v30(tmp_path / "b", _episodes())
    path = b / "meta/tasks.parquet"
    tasks = pd.read_parquet(path)
    tasks.iloc[::-1].to_parquet(path)  # same label/ID pairs, different positional lookup

    plain = diff_datasets(load_dataset(str(a)), load_dataset(str(b))).to_dict()
    assert plain["summary"]["unchanged"] == 3 and not plain["b"]["metadata_warnings"]
    out = tmp_path / "report.json"
    assert main(["diff", str(a), str(b), "--verify-tasks", "--json", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    warnings = report["b"]["metadata_warnings"]
    assert [w["episode"] for w in warnings] == [0, 1, 2]
    assert all(w["issue"] == "task_lookup" for w in warnings)
    captured = capsys.readouterr()
    assert "METADATA WARNINGS" in captured.out and "warning: B: episode 0" in captured.err
    report["b"]["metadata_warnings"] = []
    assert report == plain

    tasks.to_parquet(path)
    assert not load_dataset(str(b), verify_tasks=True).metadata_warnings


def test_task_label_edit_and_valid_renumbering(tmp_path):
    root = write_v30(tmp_path / "ds", _episodes())
    path = root / "meta/tasks.parquet"
    tasks = pd.read_parquet(path)
    tasks.rename(index={"Clean": "Wipe"}).to_parquet(path)
    ds = load_dataset(str(root), verify_tasks=True)
    assert [w["episode"] for w in ds.metadata_warnings] == [0, 2]

    # Encounter Align first so the writer renumbers both tasks and their frames.
    eps = _episodes()
    write_v30(root, [eps[1], eps[0], eps[2]])
    assert pd.read_parquet(path).index.tolist() == ["Align", "Clean"]
    assert not load_dataset(str(root), verify_tasks=True).metadata_warnings


def test_all_frame_positions_and_unavailable_lookup(tmp_path):
    eps = _episodes()
    eps[1]["tasks"].append("Clean")
    root = write_v30(tmp_path / "ds", eps)
    data = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data)
    pos = table.schema.get_field_index("task_index")
    # Only the second frame disagrees in episode 0. Both labels are valid in 1.
    pq.write_table(table.set_column(pos, "task_index", pa.array([0, 1, 1, 0, 0, -1])), data)
    ds = load_dataset(str(root), verify_tasks=True)
    assert [w["episode"] for w in ds.metadata_warnings] == [0, 2]
    assert "outside" in ds.metadata_warnings[1]["detail"]
    (root / "meta/tasks.parquet").unlink()
    ds = load_dataset(str(root), verify_tasks=True)
    assert all("cannot check" in w["detail"] for w in ds.metadata_warnings)
    assert len(ds.metadata_warnings) == 3


def test_task_check_is_v3_only_and_requires_frames(tmp_path):
    old = str(write_v21(tmp_path / "old", _episodes()))
    assert load_dataset(old, verify_tasks=True) == load_dataset(old)
    root = str(write_v30(tmp_path / "new", _episodes()))
    with pytest.raises(DatasetError, match="frame"):
        load_dataset(root, with_quality=False, verify_tasks=True)


@pytest.mark.parametrize(("values", "affected"), [
    ([0, None, 1, 1, 0, 0], [0]),
    (["bad"] * 6, [0, 1, 2]),
    ([[0], [0], [1, 0], [1], [0], [0]], [1]),
])
def test_unusable_frame_indices_warn_per_episode(tmp_path, values, affected):
    root = write_v30(tmp_path / "ds", _episodes())
    data = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data)
    pos = table.schema.get_field_index("task_index")
    pq.write_table(table.set_column(pos, "task_index", pa.array(values)), data)
    warnings = load_dataset(str(root), verify_tasks=True).metadata_warnings
    assert [w["episode"] for w in warnings] == affected
    assert all(w["issue"] == "task_lookup" and "cannot check" in w["detail"] for w in warnings)


def test_null_label_only_affects_frames_using_it(tmp_path):
    root = write_v30(tmp_path / "ds", _episodes())
    path = root / "meta/tasks.parquet"
    pd.read_parquet(path).set_axis(["Clean", None]).to_parquet(path)
    [warning] = load_dataset(str(root), verify_tasks=True).metadata_warnings
    assert warning["episode"] == 1 and "cannot check" in warning["detail"]
