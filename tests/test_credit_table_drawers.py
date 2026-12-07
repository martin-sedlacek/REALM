"""A-R20: the drawer probe's allowed credit as data (tooling/physics/credit_table.DRAWER_PROBE_ALLOWED)."""
from __future__ import annotations

from tooling.physics import credit_table as C


def test_a_sweep_may_nudge_close_drawer_to_its_first_stage_never_beyond():
    assert C.drawer_credit_violations("close_drawer", "sweep", ["REACH", "TOUCH_AND_MOVE_JOINT", "CLOSE_JOINT_SMALL"]) == []
    assert C.drawer_credit_violations("close_drawer", "sweep", ["CLOSE_JOINT_SMALL", "CLOSE_JOINT_LARGE"]) == \
        ["CLOSE_JOINT_LARGE"]


def test_open_drawer_moving_probes_earn_touch_only_and_idle_ones_nothing():
    assert C.drawer_credit_violations("open_drawer", "sweep", ["REACH", "OPEN_JOINT_SMALL"]) == ["OPEN_JOINT_SMALL"]
    assert C.drawer_credit_violations("open_drawer", "push", ["REACH", "TOUCH_AND_MOVE_JOINT"]) == []
    assert C.drawer_credit_violations("close_drawer", "hold", ["REACH"]) == ["REACH"]
    assert C.drawer_credit_violations("close_drawer", "push", ["CLOSE_JOINT_FULL"]) == []     # the task's own skill
    assert C.REFERENCES == {"close_drawer": ("push",), "push_switch": ("push",)}
