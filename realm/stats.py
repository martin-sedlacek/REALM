"""Aggregates over a cell's rollout rows, and run-to-run comparison for the determinism gate."""

from __future__ import annotations

import csv
from math import isfinite
from pathlib import Path

import numpy as np

from realm.artifacts import trajectory_array


def beta_credible_interval(successes, trials, level=0.95):
    "Equal-tailed credible interval of a success rate under a uniform prior: Beta(k + 1, n - k + 1)."
    from scipy.stats import beta

    if trials == 0:
        return (0.0, 1.0)
    lo, hi = beta.ppf([(1 - level) / 2, 1 - (1 - level) / 2], successes + 1, trials - successes + 1)
    return (float(lo), float(hi))


def _finite_float(value):
    "A report cell as a finite float (CSV booleans included), or None."
    if isinstance(value, str) and value in ("True", "False"):
        value = value == "True"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


#: Report stages of an env the simulator, not the policy, ended: the world went non-finite or a read was unusable
#: (PHYSICS_NAN), its views stayed blank (``realm.wave.BLANK_FRAMES``), or it left what physics allows
#: (``realm.wave.PHYSICS_DIVERGED``). One treatment for the three: the rollout is not scored (its ``binary_SR`` and
#: ``task_progression`` are None) and counts in no statistic; it is tallied under ``sim_faults`` only (maintainer,
#: 2026-12-07; before, such a row counted as a rollout that did not succeed). A success reached before the fault
#: stands (``realm.wave.WaveRun.sim_fault``).
SIM_FAULT_STAGES = ("PHYSICS_NAN", "BLANK_FRAMES", "PHYSICS_DIVERGED")


def summarize(rows):
    """Cell summary: rollouts, successes, rate with its 95 % credible interval, progression, ``score_fail``, means.

    A row whose stage is in SIM_FAULT_STAGES is left out of every number here (``rollouts`` counts the scored rows
    only) and tallied per stage under ``sim_faults`` (a key only a cell with such rows has): the rollouts run are
    ``rollouts`` + the ``sim_faults`` counts."""
    sim_faults = {}
    for row in rows:
        if row.get("stage") in SIM_FAULT_STAGES:
            sim_faults[row["stage"]] = sim_faults.get(row["stage"], 0) + 1
    # episodes MuJoCo-Warp stepped with constraint rows or contacts dropped (realm/sim/solver_overflow.py), scored or not
    dropped = sum(1 for row in rows if row.get("constraint_rows_dropped") in (True, "True", 1))
    rows = [row for row in rows if row.get("stage") not in SIM_FAULT_STAGES]
    n = len(rows)
    success = np.array([float(r["binary_SR"]) for r in rows]) if n else np.zeros(0)
    progression = np.array([float(r["task_progression"]) for r in rows]) if n else np.zeros(0)
    k = int(success.sum())
    failed = progression[success < 1.0]
    means = {}
    for key in rows[0] if rows else ():
        if key in ("run_id", "binary_SR", "task_progression"):
            continue
        values = [v for v in (_finite_float(r.get(key)) for r in rows) if v is not None]
        if values:
            means[key] = float(np.mean(values))
    return {
        "rollouts": n, **({"sim_faults": sim_faults} if sim_faults else {}),
        **({"constraint_rows_dropped": dropped} if dropped else {}), "successes": k,
        "success_rate": float(success.mean()) if n else None,
        "success_ci95": list(beta_credible_interval(k, n)) if n else None,
        "task_progression_mean": float(progression.mean()) if n else None,
        "score_fail": float(failed.mean()) if len(failed) else None,
        "metric_means": means,
    }


def continuous_report_columns():
    """Report columns measured on continuous trajectories (joint / cart / EE motion metrics, the robot's environment
    contact force). On Newton they carry the run-to-run float spread; every other column is a stage, a count, a flag,
    a step index or text."""
    from realm.metrics import RESULT_COLUMNS

    return tuple(c for c in RESULT_COLUMNS if c.startswith(("joint_", "cart_", "ee_", "env_contact_")))


def solver_peak_columns():
    """MuJoCo-Warp's per-wave high-water marks of constraint rows and contacts (realm/sim/solver_overflow.py). Counts,
    but on Newton without ``--deterministic`` they move run to run with contacts at the detection margin; the overflow
    and drop columns beside them stay exact."""
    return ("nefc_peak", "ncon_peak")


def compare_runs(dir_a, dir_b, atol=1e-6, *, trajectory_atol=None, continuous=None):
    """Compare complete report and trajectory sets; missing or non-finite trajectories fail.

    ``atol`` bounds every report cell and every qpos / actions sample. ``trajectory_atol`` replaces it for the
    trajectories, and ``continuous`` (``{column: (atol, rtol)}``, columns of :func:`continuous_report_columns` or
    :func:`solver_peak_columns`) for the report columns it names (``|a - b| <= atol + rtol * |b|``); every other report column keeps ``atol``.
    ``continuous_spread`` records each named column's largest finite ``|a - b|``, so a run states its own spread."""

    roots = [Path(dir_a), Path(dir_b)]
    trajectory_atol = atol if trajectory_atol is None else trajectory_atol
    continuous = dict(continuous or {})
    unknown = set(continuous) - set(continuous_report_columns()) - set(solver_peak_columns())
    if unknown:
        raise ValueError(f"not continuous report columns: {sorted(unknown)}")
    out = {"reports": {}, "trajectories": {}, "missing": [], "continuous_spread": {},
           "tolerances": dict(report_atol=atol, trajectory_atol=trajectory_atol,
                              continuous={c: list(tol) for c, tol in sorted(continuous.items())})}

    def files(sub, pattern):
        sets = [{p.name for p in (root / sub).glob(pattern)} for root in roots]
        if not all(sets):
            out["missing"].append(f"{sub}/{pattern}")
        for name in sorted(sets[0] ^ sets[1]):
            out["missing"].append(f"{sub}/{name}")
        return sorted(sets[0] & sets[1])

    def equal(column, left, right):
        if left == right:
            return True
        try:
            a, b = float(left), float(right)
        except (TypeError, ValueError):
            return False
        if column in continuous:
            if isfinite(a) and isfinite(b):
                spread = out["continuous_spread"]
                spread[column] = max(spread.get(column, 0.0), abs(a - b))
            column_atol, column_rtol = continuous[column]
            return bool(np.isclose(a, b, atol=column_atol, rtol=column_rtol, equal_nan=True))
        return bool(np.isclose(a, b, atol=atol, rtol=0, equal_nan=True))

    for name in files("reports", "*.csv"):
        tables = []
        for root in roots:
            with (root / "reports" / name).open() as stream:
                reader = csv.DictReader(stream)
                tables.append((reader.fieldnames or [], list(reader)))
        (ca, a), (cb, b) = tables
        differing = ["row_count"] if len(a) != len(b) or not a else []
        if ca != cb:
            differing.append("columns")
        differing += [c for c in sorted(set(ca) | set(cb))
                      if not all([equal(c, ra.get(c), rb.get(c)) for ra, rb in zip(a, b)])]  # every row: the spread
        out["reports"][name] = differing
    for sub in ("qpos", "actions"):
        for name in files(sub, "*.parquet"):
            out["trajectories"][f"{sub}/{name}"] = _trajectory_difference(*(root / sub / name for root in roots))
    out["identical"] = (not out["missing"] and not any(out["reports"].values())
                        and all(v <= trajectory_atol for v in out["trajectories"].values()))
    return out


def _trajectory_difference(left, right):
    import pyarrow.parquet as pq

    with pq.ParquetFile(left) as a, pq.ParquetFile(right) as b:
        columns = a.schema_arrow.names
        if (columns != b.schema_arrow.names or "data" not in columns
                or a.metadata.num_rows != b.metadata.num_rows or not a.metadata.num_rows):
            return float("inf")
        metadata = [name for name in columns if name != "data"]
        worst = 0.0
        for ra, rb in zip(a.iter_batches(batch_size=16), b.iter_batches(batch_size=16)):
            if not ra.select(metadata).equals(rb.select(metadata), check_metadata=False):
                return float("inf")
            for va, vb in zip(ra.column("data"), rb.column("data")):
                empty = [v.is_valid and not len(v.values) for v in (va, vb)]
                if any(empty):      # an env blown at step 0 recorded no step: equal only to another such episode
                    if not all(empty):
                        return float("inf")
                    continue
                try:
                    ta, tb = trajectory_array(va), trajectory_array(vb)
                except (AttributeError, TypeError, ValueError):
                    return float("inf")
                if ta.shape != tb.shape or not np.isfinite(ta).all() or not np.isfinite(tb).all():
                    return float("inf")
                worst = max(worst, float(np.abs(ta - tb).max()))
        return worst
