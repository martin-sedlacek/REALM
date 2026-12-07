"""R1.1 drawer reset audit with the cabinet USD (tooling/physics/drawer_audit.py): the drawer measured with pxr, its
boxes in the env frame and a sample of both drawer twins at 0 violations, nothing credited (pxr on the host or in
the container)."""
from __future__ import annotations

import numpy as np
import pytest

from tooling.physics import drawer_audit as D
from tooling.physics.layout_diversity import plan_one

pytest.importorskip("pxr")


def _main(task):
    from realm.environments.spec import ScenePlan

    plan = plan_one("DROID", task, "Default", np.random.default_rng(1234), 0, 1234)
    return plan, ScenePlan.from_dict(plan).env_specs[0].main_object()


def test_the_top_drawer_slides_its_range_out_of_the_cabinet_front():
    _, main = _main("open_drawer")
    geo = D.drawer_geometry(main.usd_path, "drawer_joint_00")
    assert (geo["lower_m"], geo["upper_m"]) == pytest.approx((0.0, 0.3))
    assert np.linalg.norm(geo["axis"]) == pytest.approx(1.0, abs=1e-3)
    assert geo["axis"][2] > 0.99            # the cabinet file is Y-up; its drawers face +Z
    lo, hi = geo["box"]
    offset, half = np.asarray(main.native_origin_offset), np.asarray(main.native_extent) / 2
    # closed: inside the cabinet (its planned offset is rounded to 0.1 mm)
    assert np.all(lo >= offset - half - 1e-4) and np.all(hi <= offset + half + 1e-4)


def test_drawer_boxes_move_by_the_planned_openness():
    _, main = _main("close_drawer")
    closed, full = D.drawer_boxes(main, 0.0), D.drawer_boxes(main, 1.0)
    assert full["out_m"] == pytest.approx(0.3) and closed["out_m"] == 0.0
    assert np.linalg.norm(full["drawer"][0] - closed["drawer"][0]) == pytest.approx(0.3, abs=1e-3)
    np.testing.assert_allclose(closed["drawer"][2], full["drawer"][2])
    # the travel box holds the drawer at both ends
    for end in (closed, full):
        local = np.abs((end["drawer"][0] - full["travel"][0]) @ full["travel"][1]) + end["drawer"][2]
        assert np.all(local <= full["travel"][2] + 1e-9)


@pytest.mark.parametrize("task, kind", [("open_drawer", "Default"), ("close_drawer", "Default"),
                                        ("open_drawer", "V-SC"), ("close_drawer", "VB-POSE"),
                                        ("open_drawer", "SB-NOUN")])
def test_drawer_twin_sample_is_clear_and_credits_nothing(task, kind):
    cell = D.audit_cell((task, kind, 1234, 3))
    assert cell["status"] == "ok", cell
    assert cell["violations"] == 0 and cell["layout_moves"] == [] and cell["credited"] == 0
    assert min(cell["clearance"][k]["m"] for k in ("cabinet", "drawer", "table")) > 0
    assert not any(s["satisfied"] for s in cell["stages"].values())
    if task == "close_drawer":
        assert cell["openness"] == [1.0] and cell["out_m"] == pytest.approx(0.3)
