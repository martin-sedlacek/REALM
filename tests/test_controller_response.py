"""The controller diagnostic's metrics, pinned on synthetic responses without a simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tooling.robots.controller_response import load_trajectory, step_metrics, tracking_metrics

HZ = 30


def test_first_order_step_reports_rise_settle_and_no_overshoot():
    t = np.arange(1, 61) / HZ
    q = 0.1 + 0.2 * (1 - np.exp(-t / 0.1))
    m = step_metrics(q, 0.1, 0.3, HZ)
    assert 0.97 < m["reached"] <= 1.0
    assert abs(m["rise_s"] - 0.233) < 1 / HZ
    assert abs(m["settle_s"] - 0.4) < 2 / HZ
    assert m["overshoot"] == 0.0 and m["error"] < 1e-3


def test_unmoved_joint_and_oscillating_joint_are_distinguished():
    flat = step_metrics(np.full(30, 0.1), 0.1, 0.3, HZ)
    assert flat["reached"] == 0.0 and flat["rise_s"] is None and flat["settle_s"] is None
    t = np.arange(1, 30) / HZ
    ringing = 0.3 + 0.05 * np.sin(2 * np.pi * 4 * t)
    m = step_metrics(ringing, 0.1, 0.3, HZ)
    assert m["settle_s"] is None and abs(m["overshoot"] - 0.25) < 0.01


def test_tracking_lag_recovers_a_shifted_copy():
    rng = np.random.default_rng(0)
    commands = np.cumsum(rng.normal(size=(50, 3)), axis=0)
    states = np.vstack([commands[:2], commands[:-2]])
    m = tracking_metrics(commands, states)
    assert m["lag_steps"] == 2 and m["lag_error"][2] == 0.0
    assert len(m["p50"]) == len(m["p95"]) == len(m["max"]) == 3


def test_trajectories_load_from_npy_and_realm_parquet_rows(tmp_path):
    actions = np.arange(12, dtype=float).reshape(4, 3)
    np.save(tmp_path / "a.npy", actions)
    pd.DataFrame(
        [dict(task="t", perturbation="Default", repeat=r, data=(actions + r).tolist()) for r in range(2)]
    ).to_parquet(tmp_path / "t.parquet", index=False)
    np.testing.assert_array_equal(load_trajectory(tmp_path / "a.npy"), actions)
    np.testing.assert_array_equal(load_trajectory(tmp_path / "t.parquet", 1), actions + 1)
