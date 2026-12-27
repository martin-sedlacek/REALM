"""Validate completed episodes without loading a simulator or video payloads."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def check_run(path, repeats, *, task=None, perturbation=None, video=False):
    import pyarrow.dataset as ds

    path = Path(path)
    if (task is None) != (perturbation is None):
        raise ValueError("task and perturbation must be supplied together")
    stem = f"{task}_{perturbation}" if task else "*"
    reports = list((path / "reports").glob(f"{stem}.csv"))
    journals = list((path / "plans").glob(f"{stem}.jsonl"))
    if len(reports) != 1 or len(journals) != 1:
        raise ValueError("expected one report and plan journal for this cell")
    with reports[0].open() as stream:
        rows = list(csv.DictReader(stream))
    expected = list(range(repeats))
    if sorted(int(row["run_id"]) for row in rows) != expected:
        raise ValueError("missing or duplicated report rows")
    from realm.results.stats import SIM_FAULT_STAGES

    empty = set()                                    # repeats a fault ended on their first step: no samples
    for row in rows:
        if row.get("stage") in SIM_FAULT_STAGES:     # not scored (realm.results.stats.SIM_FAULT_STAGES): no score to check
            if row.get("binary_SR") not in (None, "") or row.get("task_progression") not in (None, ""):
                raise ValueError(f"a {row['stage']} rollout carries a score; sim-fault rollouts are not scored")
            if int(row["steps"]) < 0:
                raise ValueError("invalid progression/step result")
            if int(row["steps"]) == 0:
                empty.add(int(row["run_id"]))
            continue
        if int(row["steps"]) < 1:
            raise ValueError("invalid progression/step result")
        if row.get("binary_SR") not in ("0.0", "1.0") or not 0 <= float(row["task_progression"]) <= 1:
            raise ValueError("invalid progression/step result")
        if row.get("unsupported") not in (None, "", "[]") or row.get("placeholders") not in (None, "", "[]"):
            raise ValueError("placeholder object or unimplemented scoring stage in a completed run")
    for folder in ("qpos", "actions", *(["videos"] if video else [])):
        files = list((path / folder).glob(f"{task or '*'}.parquet"))
        if len(files) != 1:
            raise ValueError(f"expected one {folder} parquet")
        columns = ["repeat", "perturbation"] if folder == "videos" else ["repeat", "perturbation", "data"]
        batches = ds.dataset(files[0], format="parquet").to_batches(
            columns=columns, filter=ds.field("perturbation") == perturbation if perturbation else None,
            batch_size=1, batch_readahead=1, fragment_readahead=1)
        ids = []
        for batch in batches:
            repeats = batch.column("repeat").to_pylist()
            ids.extend(repeats)
            if folder == "videos":
                continue
            for repeat, trajectory in zip(repeats, batch.column("data")):
                if repeat in empty and not len(trajectory.values):
                    continue
                try:
                    data = trajectory_array(trajectory)
                except (AttributeError, TypeError, ValueError) as exc:
                    raise ValueError(f"invalid {folder} trajectory") from exc
                if not np.isfinite(data).all():
                    raise ValueError(f"invalid {folder} trajectory")
        if sorted(ids) != expected:
            raise ValueError(f"incomplete {folder} rows")
    from realm.results.realm_logging import read_plan_lines

    ids = [record["run_id"] for record in read_plan_lines(journals[0])]
    if ids != expected:
        raise ValueError("plan journal does not cover every episode exactly once")


def trajectory_array(value):
    """Read a rectangular Arrow list scalar without boxing its numeric samples."""
    rows = value.values
    widths = np.diff(rows.offsets.to_numpy(zero_copy_only=False))
    if not len(widths) or not widths[0] or rows.null_count or not np.all(widths == widths[0]):
        raise ValueError("trajectory must be a nonempty rectangular array")
    return np.asarray(rows.flatten().to_numpy(zero_copy_only=False), float).reshape(len(rows), widths[0])
