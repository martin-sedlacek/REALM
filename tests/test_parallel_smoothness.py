"""Parallel column metrics preserve scalar results, error settings and worker ownership."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_ident

import numpy as np
import pytest

from realm.results import metrics


@pytest.mark.parametrize("samples", [1024, 1025, 2000, 10000])
@pytest.mark.parametrize("columns", [7, 14, 17])
def test_parallel_joint_smoothness_is_bit_identical(samples, columns):
    rng = np.random.default_rng(811)
    positions = rng.normal(size=(samples, columns)).cumsum(0)
    positions[:, 0] = 0.  # retain a stationary column's NaN filtering
    if columns == 14:
        storage = np.empty((samples, columns * 2), dtype=np.float32)
        storage[:, ::2] = positions
        positions = storage[:, ::2]
    elif columns == 17:
        positions = np.asfortranarray(positions)
    normalized = np.asarray(positions, float)
    profiles = [np.abs(np.gradient(normalized[:, j], 1/30)) for j in range(columns)]
    values = [metrics.sparc(profile, 30.) for profile in profiles]
    expected = dict(joint_isj=metrics.integrated_squared_jerk(positions, 1/30),
                    joint_sparc_mean=float(np.nanmean(values)))
    actual = metrics.smoothness_metrics(positions, 1/30, "joint")
    assert {key: np.float64(value).tobytes() for key, value in actual.items()} == {
        key: np.float64(value).tobytes() for key, value in expected.items()}


def test_parallel_metrics_keep_numpy_errors_order_and_close_workers(monkeypatch):
    barrier, threads, pools = Barrier(4), set(), []
    caller = get_ident()

    class Pool(ThreadPoolExecutor):
        def __init__(self, workers, **kwargs):
            assert workers == 4
            super().__init__(workers, **kwargs)
            pools.append(self)

    with np.errstate(divide="raise", over="raise", under="ignore", invalid="raise"):
        errors = np.geterr()

        def measure(profile, fs):
            assert np.geterr() == errors
            threads.add(get_ident())
            barrier.wait(timeout=5)
            return float(profile[0])

        original_mean = np.nanmean

        def mean(values):
            np.testing.assert_array_equal(values, [30., 60., 90., 120.])
            return original_mean(values)

        monkeypatch.setattr(metrics, "ThreadPoolExecutor", Pool)
        monkeypatch.setattr(metrics, "sparc", measure)
        monkeypatch.setattr(np, "nanmean", mean)
        positions = np.arange(1200)[:, None] * np.arange(1., 5.)
        assert metrics.smoothness_metrics(positions, 1/30, "joint")["joint_sparc_mean"] == 75.
        assert np.geterr() == errors
    assert len(threads) == 4 and caller not in threads
    assert len(pools) == 1 and all(not worker.is_alive() for worker in pools[0]._threads)


@pytest.mark.parametrize("shape", [(1, 7), (500, 16), (1024, 7), (2000, 3)])
def test_small_metric_workloads_stay_serial(monkeypatch, shape):
    def forbidden(*args, **kwargs):
        pytest.fail("worker overhead on a small metric workload")

    monkeypatch.setattr(metrics, "ThreadPoolExecutor", forbidden)
    out = metrics.smoothness_metrics(np.zeros(shape), 1/30, "joint")
    assert out["joint_isj"] == 0. and np.isnan(out["joint_sparc_mean"])


@pytest.mark.parametrize("mode", ["call", "log", "print"])
def test_stateful_numpy_error_handlers_stay_serial(monkeypatch, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("stateful NumPy error handlers must stay on the caller")

    monkeypatch.setattr(metrics, "ThreadPoolExecutor", forbidden)
    with np.errstate(all=mode):
        out = metrics.smoothness_metrics(np.zeros((1200, 7)), 1/30, "joint")
    assert out["joint_isj"] == 0. and np.isnan(out["joint_sparc_mean"])
