"""R1.1 drawer reset audit (tooling/physics/drawer_audit.py) on the host: clearances, the drawer stage margins and a
sample of both drawer twins at 0 violations, nothing credited, with the drawer's geometry a stand-in (the measured one
needs pxr: tests/test_drawer_audit_usd.py)."""
from __future__ import annotations

import numpy as np
import pytest

from realm.config.shared import CLOSE_JOINT_SMALL, JOINT_MOVE_THRESHOLD, OPEN_JOINT_SMALL
from tooling.physics import drawer_audit as D
from tooling.physics import reset_audit as A


@pytest.fixture
def stand_in(monkeypatch):
    "The driven drawer as the top fifth of the cabinet's planned box, sliding 0.3 m along the file's +Z."
    def geometry(usd_path, joint):
        from realm.environments.spec import ScenePlan
        from tooling.physics.layout_diversity import plan_one

        main = ScenePlan.from_dict(plan_one("DROID", "open_drawer", "Default", np.random.default_rng(0), 0, 0)
                                   ).env_specs[0].main_object()
        offset, half = np.asarray(main.native_origin_offset), np.asarray(main.native_extent) / 2
        lo, hi = offset - half, offset + half
        lo[1] = hi[1] - 0.2 * (hi[1] - lo[1])
        return dict(lower_m=0.0, upper_m=0.3, axis=np.array([0.0, 0.0, 1.0]), body="drawer", box=(lo, hi))

    monkeypatch.setattr(D, "drawer_geometry", geometry)


def test_obb_clearance_is_the_gap_less_the_cube_half_diagonal():
    part = (np.zeros(3), np.eye(3), np.full(3, 0.1))
    assert D.obb_clearance(np.array([[0.3, 0.0, 0.0]]), 0.0, part) == pytest.approx(0.2)
    assert D.obb_clearance(np.array([[0.3, 0.0, 0.0]]), 0.02, part) == pytest.approx(0.2 - 0.01 * np.sqrt(3))
    assert D.obb_clearance(np.array([[0.05, 0.0, 0.0]]), 0.0, part) == 0.0


def _rows(task_type, touch, openness):
    from realm.environments.ladder import stage_lists

    state = dict(task_type=task_type, robot_clearance=touch, robot_link="link", openness=openness,
                 fingers=np.zeros((2, 3)), shared=False, main_centre=np.zeros(3))
    return {r["stage"]: r for r in A.stage_rows(stage_lists()[task_type], state)}


def test_drawer_stage_margins():
    opened = _rows("open_drawer", 0.2, 0.0)
    assert opened["OPEN_JOINT_SMALL"]["margin"] == pytest.approx(OPEN_JOINT_SMALL)
    assert opened["TOUCH_AND_MOVE_JOINT"]["margin"] == pytest.approx(0.2)
    # the 1.x rule: open_drawer's TOUCH_AND_MOVE_JOINT is met by touch alone (closed by less than the threshold)
    assert _rows("open_drawer", -0.001, 0.0)["TOUCH_AND_MOVE_JOINT"]["satisfied"]
    closing = _rows("close_drawer", -0.001, 1.0)
    assert closing["TOUCH_AND_MOVE_JOINT"]["margin"] == pytest.approx(JOINT_MOVE_THRESHOLD)
    assert not closing["TOUCH_AND_MOVE_JOINT"]["satisfied"]
    assert closing["CLOSE_JOINT_SMALL"]["margin"] == pytest.approx(1.0 - CLOSE_JOINT_SMALL)
    assert _rows("close_drawer", 0.2, 0.8)["CLOSE_JOINT_SMALL"]["satisfied"]


@pytest.mark.parametrize("task, kind", [("open_drawer", "Default"), ("close_drawer", "Default"),
                                        ("open_drawer", "V-SC"), ("close_drawer", "VB-POSE"),
                                        ("open_drawer", "SB-NOUN")])
def test_drawer_twin_sample_is_clear_and_credits_nothing(stand_in, task, kind):
    cell = D.audit_cell((task, kind, 1234, 3))
    assert cell["status"] == "ok", cell
    assert cell["violations"] == 0 and cell["layout_moves"] == [] and cell["credited"] == 0
    assert min(cell["clearance"][k]["m"] for k in ("cabinet", "drawer", "table")) > 0
    assert not any(s["satisfied"] for s in cell["stages"].values())
    if task == "close_drawer":
        assert cell["openness"] == [1.0] and cell["out_m"] == pytest.approx(0.3)


def test_declared_refusals_are_rows_not_plans():
    assert D.audit_cell(("close_drawer", "VB-MOBJ", 1234, 3))["status"] == "refused"
