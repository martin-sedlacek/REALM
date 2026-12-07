"""A41.5 evaluation-stream census (tooling/physics/stream_census.py): how a cell's rollouts are classified, and
that one real stream plans as the evaluation does (host). The full census (5,848 cells, about 5 min on 16
processes) is the tier-2 row ``python -m tooling.physics.stream_census --out tmp/p8/stream_census``."""
from __future__ import annotations

import pytest

from tooling.physics import stream_census as S


def _planner(fail_at=None, exc=None):
    seen = []

    def plan(run_id):
        seen.append(run_id)
        if run_id == fail_at:
            raise exc
    return plan, seen


def test_a_stream_that_plans_every_rollout_is_ok():
    plan, seen = _planner()
    assert S.stream(plan, 25) == dict(status="ok", planned=25)
    assert seen == list(range(25))


def test_a_later_rollout_that_cannot_be_laid_out_makes_the_cell_unplannable():
    "A46.2: a PlacementError is the drivers' third outcome, counted like a refusal; other exceptions are defects."
    from realm.placement import PlacementError

    plan, seen = _planner(9, PlacementError("x VB-POSE env 0 (run_id 9): no free spot for 'banana' among 5"))
    row = S.stream(plan, 25, "G1D/put_banana_into_box/VB-POSE", 1234)
    assert (row["status"], row["planned"], row["rollout"]) == ("unplannable", 9, 9)
    assert row["failure_class"] == "PlacementError: no free spot"
    assert "cannot plan 25 rollouts at seed 1234: rollout 9" in row["reason"]
    assert seen == list(range(10))                  # the evaluation's preflight stops there too
    bug = S.stream(_planner(4, KeyError("x"))[0], 25)
    assert (bug["status"], bug["rollout"]) == ("fails", 4)


def test_only_a_declared_refusal_at_rollout_zero_is_a_refusal():
    from realm.environments.capabilities import UnsupportedCell

    assert S.stream(_planner(0, UnsupportedCell("V-SC: no slots"))[0], 25)["status"] == "refused"
    assert S.stream(_planner(0, NotImplementedError("SB-NOUN ... deliberate refusal listed"))[0], 25)["status"] == \
        "refused"
    assert S.stream(_planner(3, UnsupportedCell("late"))[0], 25)["status"] == "fails"
    assert S.stream(_planner(0, ValueError("bug"))[0], 25)["status"] == "fails"


@pytest.mark.parametrize("exc,cls", [("PlacementError", "PlacementError: no free spot"),
                                     ("ValueError", "ValueError: other")])
def test_failure_class(exc, cls):
    message = "no free spot for 'x'" if exc == "PlacementError" else "something else"
    assert S.failure_class(exc, message) == cls


def test_cells_cover_both_suites():
    cells = S.cells(robots=["DROID", "YAM"], tasks=None, kinds=["Default"])
    suites = {c[0] for c in cells}
    assert suites == {"twin", "native"}
    assert not any(c[0] == "native" and c[1] == "DROID" for c in cells)


def test_a_real_twin_and_native_stream_plan_every_rollout():
    row = S.twin_cell("DROID", "put_green_block_into_bowl", "VB-POSE", repeats=5)
    assert (row["status"], row["planned"]) == ("ok", 5)
    row = S.native_cell("YAM_crank_bimanual_aligned_pd_control", "BIMANUAL/cap_the_pen", "VB-POSE", repeats=5)
    assert row["status"] in ("ok", "refused")
