"""P8.4.2 reset audit (tooling/physics/reset_audit.py): its margins agree with the predicates, it finds a plan
that is already credited, and the twin plans it samples are not (host)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from realm.config.shared import INSIDE_XY_SHRINK, ON_TOP_Z_TOL
from realm.environments import predicates as P
from tooling.physics import reset_audit as A
from tooling.physics.twin_matrix import plan_cell


def _random_boxes(rng, n):
    for _ in range(n):
        t_lo = rng.uniform(-0.1, 0.0, 3)
        t_hi = t_lo + rng.uniform(0.02, 0.2, 3)
        size = rng.uniform(0.01, 0.08, 3)
        centre = rng.uniform(-0.15, 0.25, 3)
        yield centre - size / 2, centre, t_lo, t_hi


def test_on_top_and_inside_margins_have_the_predicates_sign():
    rng = np.random.default_rng(3)
    for mo_lo, centre, t_lo, t_hi in _random_boxes(rng, 4000):
        on = A._conjunction(A.on_top_terms(mo_lo, centre, t_lo, t_hi, ON_TOP_Z_TOL))[0]
        inside = A._conjunction(A.inside_terms(mo_lo, centre, t_lo, t_hi, INSIDE_XY_SHRINK))[0]
        if abs(on) > 1e-9:
            assert (on <= 0) == bool(P.on_top_aabb(mo_lo, centre, t_lo, t_hi))
        if abs(inside) > 1e-9:
            assert (inside <= 0) == bool(P.inside_aabb(mo_lo, centre, t_lo, t_hi))


def test_ladder_credit_is_the_satisfied_prefix():
    rows = [dict(satisfied=s) for s in (True, True, False, True)]
    assert A.ladder_credit(rows) == 2
    assert A.ladder_credit([dict(satisfied=False)]) == 0


@pytest.mark.parametrize("robot", ["DROID", "G1D", "YAM_crank_bimanual_aligned_pd_control"])
def test_a_default_twin_plan_credits_nothing_at_reset(robot):
    row = plan_cell(robot, "put_green_block_into_bowl", "Default", 0)
    audit = A.audit_plan(row["plan"])
    assert [r["stage"] for r in audit["stages"]] == ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_INTO"]
    assert audit["credited"] == 0 and not any(r["satisfied"] for r in audit["stages"])
    by = {r["stage"]: r for r in audit["stages"]}
    assert by["LIFT_SLIGHT"]["decided"] == "construction" and by["LIFT_SLIGHT"]["margin"] == pytest.approx(0.01)


def test_reach_margin_is_the_predicates_distance():
    plan = plan_cell("DROID", "push_switch", "Default", 0)["plan"]
    state = A.reset_state(plan)
    reach = next(r for r in A.stage_rows(["REACH"], state))
    distance = float(np.min(np.linalg.norm(state["fingers"] - state["main_centre"], axis=1)))
    assert reach["margin"] == pytest.approx(min(distance - 0.1, state["robot_clearance"]))
    assert bool(P.reach(state["fingers"], state["main_centre"], False)) == (distance < 0.1)


def _moved(plan, name, position):
    plan = copy.deepcopy(plan)
    obj = next(o for o in plan["env_specs"][0]["objects"] if o["name"] == name)
    obj["position"] = list(position)
    return plan


def test_a_plan_with_the_block_in_the_bowl_is_found():
    plan = plan_cell("DROID", "put_green_block_into_bowl", "Default", 0)["plan"]
    spec = plan["env_specs"][0]
    bowl = next(o for o in spec["objects"] if o["role"] == "target")
    cube = next(o for o in spec["objects"] if o["role"] == "main")
    bottom = bowl["position"][2] - bowl["bounding_box"][2] / 2
    inside = _moved(plan, cube["name"], [bowl["position"][0], bowl["position"][1], bottom + 0.02])
    by = {r["stage"]: r for r in A.audit_plan(inside)["stages"]}
    assert by["MOVE_CLOSE"]["satisfied"] and by["PLACE_INTO"]["satisfied"]
    assert not by["REACH"]["satisfied"]


def test_an_object_at_the_fingers_is_reached_and_credited():
    plan = plan_cell("DROID", "pick_spoon", "Default", 0)["plan"]
    state = A.reset_state(plan)
    main = next(o for o in plan["env_specs"][0]["objects"] if o["role"] == "main")
    near = _moved(plan, main["name"], state["fingers"].mean(axis=0) + [0.0, 0.0, -0.06])
    audit = A.audit_plan(near)
    assert audit["stages"][0]["stage"] == "REACH" and audit["stages"][0]["satisfied"]
    assert audit["credited"] >= 1


def test_refused_cells_are_reported_not_audited():
    row = A.audit_cell(("G1D", "push_switch", "B-HOBJ", 0))
    assert row["status"] == "refused" and "stages" not in row
