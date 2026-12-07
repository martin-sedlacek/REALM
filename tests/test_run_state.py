"""Restart one cell without losing other cells or mixing incompatible experiments."""

from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd
import pytest

from realm import realm_logging as logging
from realm.run_state import completed_rows, prepare_cell


@pytest.fixture(autouse=True)
def close_writers():
    yield
    logging.close_parquets()


def report(root, ids, kind="Default"):
    path = root / f"reports/task_{kind}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run_id"])
        writer.writeheader()
        writer.writerows({"run_id": rid} for rid in ids)
    return path


def trajectories(root, kind, ids):
    for rid in ids:
        logging.append_trajectory(str(root), "task", kind, rid, np.full((1, 8), rid), np.full((1, 8), rid))
        logging.append_video(str(root), "task", kind, rid, b"encoded")
    logging.close_parquets()


def assert_ids(root, expected):
    for folder in ("actions", "qpos", "videos"):
        frame = pd.read_parquet(root / folder / "task.parquet")
        assert list(zip(frame.perturbation, frame.repeat)) == expected


def test_fresh_cell_discards_only_its_own_artifacts(tmp_path):
    prepare_cell(tmp_path, "task", "Default", {"seed": 1})
    trajectories(tmp_path, "V-AUG", [0])
    trajectories(tmp_path, "Default", [0, 1])
    path = report(tmp_path, [0, 1])
    journal = tmp_path / "plans/task_Default.jsonl"
    journal.write_text('{"run_id": 0}\n{"interrupted":')
    assert prepare_cell(tmp_path, "task", "Default", {"seed": 2}) == []
    assert not path.exists() and journal.read_text() == ""
    assert_ids(tmp_path, [("V-AUG", 0)])


def test_resume_retains_committed_prefix_and_removes_pending_journal_rows(tmp_path):
    identity = dict(seed=7, cameras=("left", "right"))
    prepare_cell(tmp_path, "task", "Default", identity)
    trajectories(tmp_path, "Default", [0, 1, 2])
    trajectories(tmp_path, "V-AUG", [0])
    report(tmp_path, [1, 0])
    journal = tmp_path / "plans/task_Default.jsonl"
    journal.write_text("".join(json.dumps(dict(run_id=i)) + "\n" for i in range(3)) + '{"interrupted":')
    assert len(prepare_cell(tmp_path, "task", "Default", identity, resume=True)) == 2
    assert_ids(tmp_path, [("Default", 0), ("Default", 1), ("V-AUG", 0)])
    assert [json.loads(s)["run_id"] for s in journal.read_text().splitlines()] == [0, 1]


@pytest.mark.parametrize("ids", [[0, 0], [1], [0, 2]])
def test_resume_rejects_duplicate_or_noncontiguous_reports(tmp_path, ids):
    with pytest.raises(ValueError, match="contiguous prefix"):
        completed_rows(report(tmp_path, ids))


def test_resume_refuses_changed_identity_before_touching_artifacts(tmp_path):
    prepare_cell(tmp_path, "task", "Default", dict(seed=1))
    trajectories(tmp_path, "Default", [0, 1])
    report(tmp_path, [0])
    with pytest.raises(ValueError, match="configuration/source differs"):
        prepare_cell(tmp_path, "task", "Default", dict(seed=2), resume=True)
    assert_ids(tmp_path, [("Default", 0), ("Default", 1)])


@pytest.mark.parametrize("ids", [[], [0, 0]])
def test_resume_requires_exactly_one_trajectory_per_committed_row(tmp_path, ids):
    prepare_cell(tmp_path, "task", "Default", {})
    trajectories(tmp_path, "Default", ids)
    report(tmp_path, [0])
    with pytest.raises(ValueError, match="trajectory|trajectories"):
        prepare_cell(tmp_path, "task", "Default", {}, resume=True)


def test_resume_requires_the_committed_plan_journal(tmp_path):
    prepare_cell(tmp_path, "task", "Default", {})
    trajectories(tmp_path, "Default", [0])
    report(tmp_path, [0])
    with pytest.raises(ValueError, match="no plan journal"):
        prepare_cell(tmp_path, "task", "Default", {}, resume=True)


def test_failed_parquet_rewrite_preserves_committed_file(tmp_path, monkeypatch):
    path = str(tmp_path / "rows.parquet")
    logging._append_parquet_row(path, dict(repeat=0))
    before = (tmp_path / "rows.parquet").read_bytes()

    def interrupted(frame, target, **kwargs):
        from pathlib import Path

        Path(target).write_bytes(b"incomplete")
        raise OSError("write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            logging._append_parquet_row(path, dict(repeat=1))
    assert (tmp_path / "rows.parquet").read_bytes() == before
    assert pd.read_parquet(path)["repeat"].tolist() == [0]


def test_failed_csv_rewrite_preserves_report_prefix_and_summary(tmp_path, monkeypatch):
    rows = [dict(run_id=0, binary_SR=0, task_progression=0)]
    logging.save_results(rows, str(tmp_path / "reports"), "task", "Default")
    path = tmp_path / "reports/task_Default.csv"
    before = path.read_bytes()
    summary = path.with_suffix(".summary.json").read_bytes()

    def interrupted(writer, values):
        writer.writerow(values[0])
        raise OSError("write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(csv.DictWriter, "writerows", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            logging.save_results(rows*2, str(tmp_path / "reports"), "task", "Default")
    assert path.read_bytes() == before
    assert path.with_suffix(".summary.json").read_bytes() == summary


def test_unreadable_existing_parquet_is_not_silently_replaced(tmp_path):
    path = tmp_path / "rows.parquet"
    path.write_bytes(b"incomplete parquet")
    with pytest.raises(ValueError):
        logging._append_parquet_row(str(path), dict(repeat=0))
    logging.close_parquets()
    assert path.read_bytes() == b"incomplete parquet"


def test_failed_parquet_write_never_replaces_existing_file(tmp_path, monkeypatch):
    path = str(tmp_path / "rows.parquet")
    logging._append_parquet_row(path, dict(repeat=0))
    before = (tmp_path / "rows.parquet").read_bytes()

    def interrupted(*args, **kwargs):
        raise OSError("write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            logging._append_parquet_row(path, dict(repeat=1))
    assert (tmp_path / "rows.parquet").read_bytes() == before


def test_resume_and_compare_refuse_a_different_object_registry(tmp_path):
    "A51.7: the registry sha is part of a shared run's identity; runs on two registries are not compared."
    from realm.run_state import require_one_registry

    prepare_cell(tmp_path / "a", "task", "V-SC", dict(seed=1, registry_sha256="aaa"))
    trajectories(tmp_path / "a", "V-SC", [0])
    report(tmp_path / "a", [0], kind="V-SC")
    with pytest.raises(ValueError, match="registry_sha256"):
        prepare_cell(tmp_path / "a", "task", "V-SC", dict(seed=1, registry_sha256="bbb"), resume=True)
    prepare_cell(tmp_path / "b", "task", "V-SC", dict(seed=1, registry_sha256="bbb"))
    prepare_cell(tmp_path / "c", "task", "V-SC", dict(seed=1, registry_sha256="aaa"))
    first, second, third = (tmp_path / d / "plans/task_V-SC.run.json" for d in "abc")
    assert require_one_registry([first, third]) == "aaa"
    with pytest.raises(ValueError, match="different object registries"):
        require_one_registry([first, second])
