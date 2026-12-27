"""Cell summaries, the credible interval and the run comparison the determinism gate uses."""

from __future__ import annotations

import numpy as np
import pytest

from realm.results import realm_logging
from realm.results.stats import beta_credible_interval, compare_runs, summarize


def test_credible_interval_is_wide_at_small_n_and_contains_the_rate():
    lo, hi = beta_credible_interval(10, 10)
    assert 0.70 < lo < 0.73 and hi > 0.99
    lo, hi = beta_credible_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.2
    assert beta_credible_interval(0, 0) == (0.0, 1.0)


def test_summarize_reports_rate_interval_score_fail_and_metric_means():
    rows = [dict(run_id=i, binary_SR=float(i % 2), task_progression=[0.4, 1.0][i % 2], joint_jerk=1.0 + i,
                 stage="x", collisions_env=None) for i in range(4)]
    s = summarize(rows)
    assert (s["rollouts"], s["successes"], s["success_rate"]) == (4, 2, 0.5)
    assert s["score_fail"] == 0.4 and s["task_progression_mean"] == 0.7
    assert s["metric_means"]["joint_jerk"] == 2.5 and "stage" not in s["metric_means"]
    assert summarize([])["success_rate"] is None
    assert "sim_faults" not in s


#: summarize's output on _PLAIN_ROWS as main 1bb7c0c wrote it (json.dumps(..., indent=1), as realm_logging does).
_PLAIN_SUMMARY = (
    '{\n "rollouts": 7,\n "successes": 3,\n "success_rate": 0.42857142857142855,\n "success_ci95": [\n'
    '  0.15701277048705797,\n  0.7551367836334484\n ],\n "task_progression_mean": 0.6428571428571429,\n'
    ' "score_fail": 0.375,\n "metric_means": {\n  "joint_jerk": 3.5,\n  "steps": 30.0,\n'
    '  "main_tipped": 0.42857142857142855\n }\n}')
_PLAIN_ROWS = [dict(run_id=i, binary_SR=float(i % 3 == 0), task_progression=[1.0, 0.5, 0.25][i % 3], joint_jerk=0.5 + i,
                    steps=10 * i, stage=["SUCCESS", "GRASP", "TOUCH"][i % 3], main_tipped=bool(i % 2)) for i in range(7)]


def test_a_summary_without_simulator_faults_is_byte_identical_to_before():
    import json

    assert json.dumps(summarize(_PLAIN_ROWS), indent=1) == _PLAIN_SUMMARY


@pytest.mark.parametrize("fault", ["PHYSICS_NAN", "BLANK_FRAMES", "PHYSICS_DIVERGED"])
def test_simulator_fault_rollouts_are_not_scored(fault):
    """A row ended by the simulator carries no score (binary_SR / task_progression None, or "" read back from the
    CSV) and counts in no statistic: the summary equals the one of the scored rows alone, plus ``sim_faults``. The
    three verdicts are treated identically."""
    from realm.results.stats import SIM_FAULT_STAGES
    from realm.run.wave import BLANK_FRAMES, PHYSICS_DIVERGED, PHYSICS_NAN

    assert SIM_FAULT_STAGES == (PHYSICS_NAN, BLANK_FRAMES, PHYSICS_DIVERGED)
    scored = [dict(run_id=0, binary_SR=1.0, task_progression=1.0, joint_jerk=1.0, stage="SUCCESS"),
              dict(run_id=1, binary_SR=0.0, task_progression=0.5, joint_jerk=2.0, stage="GRASP")]
    faulted = [dict(run_id=2, binary_SR=None, task_progression=None, joint_jerk=30.0, stage=fault),
               dict(run_id=3, binary_SR="", task_progression="", joint_jerk=40.0, stage=fault)]
    s = summarize(scored + faulted)
    assert (s["rollouts"], s["successes"], s["sim_faults"]) == (2, 1, {fault: 2})
    assert {k: v for k, v in s.items() if k != "sim_faults"} == summarize(scored) and list(s)[1] == "sim_faults"
    assert s["success_rate"] == 0.5 and s["score_fail"] == 0.5 and s["metric_means"]["joint_jerk"] == 1.5
    mixed = summarize(scored + [dict(faulted[0], run_id=2 + k, stage=stage) for k, stage in enumerate(SIM_FAULT_STAGES)])
    assert mixed["sim_faults"] == {"PHYSICS_NAN": 1, "BLANK_FRAMES": 1, "PHYSICS_DIVERGED": 1}
    assert {k: v for k, v in mixed.items() if k != "sim_faults"} == summarize(scored)
    only = summarize(faulted)
    assert (only["rollouts"], only["successes"], only["success_rate"], only["success_ci95"]) == (0, 0, None, None)


def test_summary_handles_resumed_booleans_and_partially_available_metrics():
    rows = [dict(binary_SR="0", task_progression="0.5", main_tipped="True", joint_rmse_mean=None),
            dict(binary_SR=1, task_progression=1, main_tipped=False, joint_rmse_mean=.03)]
    means = summarize(rows)["metric_means"]
    assert means["main_tipped"] == .5 and means["joint_rmse_mean"] == .03


def test_summary_scalar_finiteness_preserves_values_and_mean_order():
    values = [None, "True", "False", "nan", "inf", "-inf", np.nan, np.inf, -np.inf,
              -0., 1e100, -1e100, .125, np.nextafter(0., 1.), "3.5", "missing"]
    rows = [dict(binary_SR=0., task_progression=0., metric=value) for value in values]
    expected = []
    for value in values:
        try:
            value = float(value == "True" if isinstance(value, str) and value in ("True", "False") else value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            expected.append(value)
    actual = summarize(rows)["metric_means"]["metric"]
    assert np.float64(actual).tobytes() == np.mean(expected).tobytes()


def _run(root, qpos_scale):
    rows = [dict(run_id=r, binary_SR=1.0, task_progression=1.0, stage="SUCCESS", steps=5) for r in range(2)]
    realm_logging.save_results(rows, str(root / "reports"), "t", "Default")
    for r in range(2):
        traj = np.arange(10, dtype=float).reshape(5, 2) * qpos_scale
        realm_logging.append_trajectory(str(root), "t", "Default", r, traj, traj)
    realm_logging.close_parquets()


def test_compare_runs_detects_trajectory_drift(tmp_path):
    _run(tmp_path / "a", 1.0)
    _run(tmp_path / "b", 1.0)
    _run(tmp_path / "c", 1.0 + 1e-3)
    same = compare_runs(str(tmp_path / "a"), str(tmp_path / "b"))
    assert same["identical"] and same["reports"]["t_Default.csv"] == []
    drift = compare_runs(str(tmp_path / "a"), str(tmp_path / "c"))
    assert not drift["identical"] and drift["trajectories"]["qpos/t.parquet"] > 1e-6
    assert (tmp_path / "a" / "reports" / "t_Default.summary.json").exists()


def test_compare_runs_rejects_missing_artifacts_and_metric_changes(tmp_path):
    assert not compare_runs(tmp_path / "empty_a", tmp_path / "empty_b")["identical"]
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, 1.0)
    _run(b, 1.0)
    report = b / "reports/t_Default.csv"
    report.write_text(report.read_text().replace("SUCCESS", "FAILED", 1))
    assert "stage" in compare_runs(a, b)["reports"]["t_Default.csv"]
    (b / "actions/extra.parquet").write_bytes((b / "actions/t.parquet").read_bytes())
    assert "actions/extra.parquet" in compare_runs(a, b)["missing"]


def test_compare_runs_streams_rows_without_loading_whole_files(tmp_path, monkeypatch):
    import pandas as pd

    a, b = tmp_path/"a", tmp_path/"b"
    _run(a, 1.)
    try:
        _run(b, 1.)
    finally:
        realm_logging.close_parquets()
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pytest.fail("entire trajectory file was loaded"))
    assert compare_runs(a, b)["identical"]


@pytest.mark.parametrize("invalid", [np.nan, np.inf, None, [], [[1.], [2., 3.]]])
def test_compare_runs_rejects_invalid_trajectory_in_a_later_row(tmp_path, invalid):
    import pyarrow as pa
    import pyarrow.parquet as pq

    a, b = tmp_path/"a", tmp_path/"b"
    _run(a, 1.)
    _run(b, 1.)
    path = b/"qpos/t.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1]["data"] = [[invalid]] if isinstance(invalid, float) else invalid
    pq.write_table(pa.Table.from_pylist(rows), path)
    difference = compare_runs(a, b)
    assert not difference["identical"]
    assert difference["trajectories"]["qpos/t.parquet"] == float("inf")


def test_compare_runs_rejects_episode_metadata_type_drift(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    a, b = tmp_path/"a", tmp_path/"b"
    _run(a, 1.)
    _run(b, 1.)
    path = b/"qpos/t.parquet"
    table = pq.read_table(path)
    pq.write_table(table.set_column(table.schema.get_field_index("repeat"), "repeat", pa.array([0., 1.])), path)
    assert not compare_runs(a, b)["identical"]


def test_two_runs_with_an_env_blown_at_step_0_compare_equal(tmp_path, monkeypatch):
    "The empty trajectory the drivers write for that env (tests/test_step_faults.py) equals its twin, not a full one."
    from tests.test_driver_replay import FakeRealmEnv, droid_runner

    run = droid_runner(monkeypatch)
    for name, faults in (("a", {1: 1}), ("b", {1: 1}), ("clean", {})):
        monkeypatch.setattr(FakeRealmEnv, "FAULTS_AT", faults)
        run(tmp_path / name, repeats=2, num_envs=2, no_record=True)
    same = compare_runs(tmp_path / "a", tmp_path / "b")
    assert same["identical"] and set(same["trajectories"].values()) == {0.0}
    differs = compare_runs(tmp_path / "a", tmp_path / "clean")["trajectories"]
    assert differs["qpos/put_green_block_into_bowl.parquet"] == float("inf")


def _metric_run(root, jerk, sparc, progression=1.0, qpos_offset=0.0):
    rows = [dict(run_id=r, binary_SR=1.0, task_progression=progression, stage="SUCCESS", steps=5,
                 joint_jerk=jerk, ee_sparc=sparc) for r in range(2)]
    realm_logging.save_results(rows, str(root / "reports"), "t", "Default")
    for r in range(2):
        traj = np.arange(10, dtype=float).reshape(5, 2) + qpos_offset
        realm_logging.append_trajectory(str(root), "t", "Default", r, traj, traj)
    realm_logging.close_parquets()


def test_compare_runs_bounds_continuous_columns_and_trajectories_by_their_own_tolerances(tmp_path):
    "The Newton DROID rule: discrete columns exact, motion columns and trajectories within a stated spread."
    rule = dict(atol=0.0, trajectory_atol=1e-5, continuous={"joint_jerk": (1e-3, 0.0), "ee_sparc": (0.5, 0.0)})
    _metric_run(tmp_path / "a", 8.0, -2.0)
    _metric_run(tmp_path / "b", 8.0 + 4e-4, -2.2, qpos_offset=2e-6)
    exact = compare_runs(tmp_path / "a", tmp_path / "b")
    assert not exact["identical"] and set(exact["reports"]["t_Default.csv"]) == {"joint_jerk", "ee_sparc"}
    spread = compare_runs(tmp_path / "a", tmp_path / "b", **rule)
    assert spread["identical"] and spread["reports"]["t_Default.csv"] == []
    assert spread["continuous_spread"]["joint_jerk"] == pytest.approx(4e-4)
    assert spread["continuous_spread"]["ee_sparc"] == pytest.approx(0.2)
    assert spread["tolerances"]["trajectory_atol"] == 1e-5
    _metric_run(tmp_path / "c", 8.0 + 2e-3, -2.0)                     # a motion column beyond its bound
    assert compare_runs(tmp_path / "a", tmp_path / "c", **rule)["reports"]["t_Default.csv"] == ["joint_jerk"]
    _metric_run(tmp_path / "d", 8.0, -2.0, progression=1.0 + 1e-9)    # a discrete column: exact under atol=0
    assert compare_runs(tmp_path / "a", tmp_path / "d", **rule)["reports"]["t_Default.csv"] == ["task_progression"]
    _metric_run(tmp_path / "e", 8.0, -2.0, qpos_offset=2e-5)          # trajectories beyond trajectory_atol
    assert not compare_runs(tmp_path / "a", tmp_path / "e", **rule)["identical"]
    with pytest.raises(ValueError, match="not continuous"):
        compare_runs(tmp_path / "a", tmp_path / "b", continuous={"stage": (1.0, 0.0)})


def test_determinism_gate_runs_droid_on_newton_against_the_fresh_spread_and_everything_else_exactly():
    from realm.results.stats import continuous_report_columns, solver_peak_columns
    from tests.test_determinism import NEWTON_DROID, comparison_rule

    for preset in ("newton", "smoke"):
        assert comparison_rule("DROID", preset, 1e-6) == (False, NEWTON_DROID)
    assert comparison_rule("DROID", "physx", 1e-6) == (True, dict(atol=1e-6))
    assert NEWTON_DROID["atol"] == 0.0 and set(NEWTON_DROID["continuous"]) == {*continuous_report_columns(), *solver_peak_columns()}
    assert not {"stage", "steps", "binary_SR", "task_progression", "collisions_env"} & set(continuous_report_columns())
    assert not {"ncon_overflow_substeps", "nefc_overflow_substeps", "constraint_rows_dropped"} & set(NEWTON_DROID["continuous"])
