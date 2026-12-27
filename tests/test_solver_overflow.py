"""MuJoCo-Warp constraint-row overflow per episode (realm.sim.solver_overflow), on the host with plain inputs: the
per-env decision, the report columns and the summary tally; the wave zeroes before its reset and reads once."""
from __future__ import annotations

import numpy as np
import pytest

from realm.results.metrics import RESULT_COLUMNS, result_row
from realm.sim import solver_overflow as so
from realm.results.stats import summarize


@pytest.fixture(autouse=True)
def _no_source():
    so.clear()
    yield
    so.clear()


def counters(peak, over, cpeak=10, cover=0):
    return so.Counters(np.array(peak), np.array(over), cpeak, cover, njmax=4096, naconmax=2048)


def test_a_world_over_njmax_flags_its_own_env_only():
    out = so.per_env(counters([113, 8150, 4096], [0, 905, 0]), 3)
    assert out.dropped.tolist() == [False, True, False]      # 4096 rows exactly fit: nefc > njmax drops
    assert out.fields(1) == dict(constraint_rows_dropped=True, nefc_peak=8150, nefc_overflow_substeps=905,
                                 ncon_peak=10, ncon_overflow_substeps=0)
    assert out.fields(0)["constraint_rows_dropped"] is False


def test_contacts_are_shared_so_a_contact_overflow_flags_every_env():
    out = so.per_env(counters([100, 200], [0, 0], cpeak=2100, cover=3), 2)
    assert out.dropped.tolist() == [True, True]
    assert out.fields(0)["ncon_overflow_substeps"] == 3


def test_worlds_that_do_not_map_to_envs_give_every_env_the_all_world_counts():
    out = so.per_env(counters([50, 7000], [0, 12]), 3)
    assert out.nefc_peak.tolist() == [7000] * 3 and out.dropped.all()


def test_no_source_fills_nothing_and_logs_nothing():
    so.begin()                                   # no-op
    assert so.read(4) is None
    assert so.summary_line(None, [0, 1]) is None


def test_the_wave_zeroes_then_reads_the_registered_solver_once():
    state = dict(zeroed=0, reads=0)
    raw = counters([5000, 10], [7, 0])

    def zero():
        state["zeroed"] += 1

    def read():
        state["reads"] += 1
        return raw

    so.register(zero, read)
    so.begin()
    out = so.read(2)
    assert state == dict(zeroed=1, reads=1)
    assert so.summary_line(out, ["r0", "r1"]).startswith("CONSTRAINT_ROWS_DROPPED run_ids ['r0']: nefc peak 5000, 7")


def test_the_columns_are_report_columns_and_the_summary_tallies_flagged_episodes():
    assert set(so.COLUMNS) <= set(RESULT_COLUMNS)
    out = so.per_env(counters([8150, 100], [900, 0]), 2)
    rows = [result_row(run_id=i, binary_SR=0.0, task_progression=0.0, stage="GRASP", **out.fields(i))
            for i in range(2)]
    summary = summarize(rows)
    assert summary["constraint_rows_dropped"] == 1 and summary["metric_means"]["nefc_peak"] == 4125.0
    clean = [result_row(run_id=0, binary_SR=1.0, task_progression=1.0, stage="SUCCESS", **out.fields(1))]
    assert "constraint_rows_dropped" not in summarize(clean)
