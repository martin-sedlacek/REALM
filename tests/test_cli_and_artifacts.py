"""Host-safe tests for `python -m realm` (`realm/__main__.py`) and `realm.results.artifacts.check_run`."""

from __future__ import annotations

import csv
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from realm import __main__ as realm_main
from realm.results.artifacts import check_run, trajectory_array


def _write_cell(root, *, task="put_green_block_into_bowl", pert="Default", rows, qpos_rows, act_rows,
                plan_ids, video_rows=None):
    (root / "reports").mkdir(parents=True)
    (root / "plans").mkdir(parents=True)
    (root / "qpos").mkdir(parents=True)
    (root / "actions").mkdir(parents=True)

    fieldnames = ["run_id", "task", "perturbation", "binary_SR", "task_progression", "stage", "steps"]
    with (root / "reports" / f"{task}_{pert}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    with (root / "plans" / f"{task}_{pert}.jsonl").open("w") as f:
        for rid in plan_ids:
            f.write(json.dumps({"run_id": rid, "task": task, "perturbation": pert}) + "\n")

    for folder, data_rows in (("qpos", qpos_rows), ("actions", act_rows)):
        tbl = pa.table({
            "repeat": pa.array([r[0] for r in data_rows], type=pa.int64()),
            "perturbation": pa.array([pert for _ in data_rows], type=pa.string()),
            "data": pa.array([r[1] for r in data_rows], type=pa.list_(pa.list_(pa.float64()))),
        })
        pq.write_table(tbl, root / folder / f"{task}.parquet")

    if video_rows is not None:
        (root / "videos").mkdir(parents=True)
        tbl = pa.table({
            "repeat": pa.array(video_rows, type=pa.int64()),
            "perturbation": pa.array([pert for _ in video_rows], type=pa.string()),
        })
        pq.write_table(tbl, root / "videos" / f"{task}.parquet")


def test_check_run_passes_valid_cell_with_video_and_sim_fault(tmp_path):
    rows = [
        {"run_id": 0, "task": "put_green_block_into_bowl", "perturbation": "Default",
         "binary_SR": "1.0", "task_progression": "1.0", "stage": "SUCCESS", "steps": 5},
        {"run_id": 1, "task": "put_green_block_into_bowl", "perturbation": "Default",
         "binary_SR": "", "task_progression": "", "stage": "PHYSICS_NAN", "steps": 0},
    ]
    _write_cell(
        tmp_path,
        rows=rows,
        qpos_rows=[(0, [[0.1, 0.2], [0.3, 0.4]]), (1, [])],
        act_rows=[(0, [[0.0, 0.0], [0.1, 0.1]]), (1, [])],
        plan_ids=[0, 1],
        video_rows=[0, 1],
    )
    check_run(tmp_path, repeats=2, task="put_green_block_into_bowl", perturbation="Default", video=True)


def test_check_run_rejects_scored_sim_fault_and_bad_args(tmp_path):
    with pytest.raises(ValueError, match="together"):
        check_run(tmp_path, repeats=1, task="put_green_block_into_bowl")

    rows = [
        {"run_id": 0, "task": "put_green_block_into_bowl", "perturbation": "Default",
         "binary_SR": "0.0", "task_progression": "0.2", "stage": "PHYSICS_DIVERGED", "steps": 3},
    ]
    _write_cell(tmp_path, rows=rows, qpos_rows=[(0, [[0.1, 0.2]])], act_rows=[(0, [[0.1, 0.2]])], plan_ids=[0])
    with pytest.raises(ValueError, match="not scored"):
        check_run(tmp_path, repeats=1)


def test_check_run_rejects_nonfinite_trajectory_and_ragged_array(tmp_path):
    rows = [
        {"run_id": 0, "task": "put_green_block_into_bowl", "perturbation": "Default",
         "binary_SR": "0.0", "task_progression": "0.2", "stage": "GRASP", "steps": 1},
    ]
    _write_cell(tmp_path, rows=rows, qpos_rows=[(0, [[float("nan"), 0.2]])], act_rows=[(0, [[0.1, 0.2]])], plan_ids=[0])
    with pytest.raises(ValueError, match="invalid qpos trajectory"):
        check_run(tmp_path, repeats=1)

    ragged = pa.array([[[1.0, 2.0], [3.0]]], type=pa.list_(pa.list_(pa.float64())))[0]
    with pytest.raises(ValueError, match="rectangular"):
        trajectory_array(ragged)


def test_realm_main_validate_and_check_run(monkeypatch, tmp_path, capsys):
    out_file = tmp_path / "out" / "val.json"
    monkeypatch.setattr("realm.run.validate.validate", lambda assets=False: {"valid": True, "assets": assets})
    monkeypatch.setattr(sys, "argv", ["realm", "validate", "--assets", "--out", str(out_file)])
    assert realm_main.main() == 0
    assert json.loads(out_file.read_text()) == {"valid": True, "assets": True}

    called = {}

    def _fake_check(path, repeats, *, task=None, perturbation=None, video=False):
        called.update(path=path, repeats=repeats, task=task, perturbation=perturbation, video=video)

    monkeypatch.setattr("realm.results.artifacts.check_run", _fake_check)
    monkeypatch.setattr(sys, "argv", ["realm", "check-run", "/tmp/run", "--repeats", "5", "--video"])
    assert realm_main.main() == 0
    assert called == {"path": "/tmp/run", "repeats": 5, "task": None, "perturbation": None, "video": True}
    assert "PASSED -- complete cell artifacts" in capsys.readouterr().out
