"""No plan writes an object inside a shared rig that stands at a twin (a YAM profile, realm/robots/yam.py), moved out
of tests/test_solid_overlap.py: a shared robot's module, so the DROID release cut leaves this file behind."""
from __future__ import annotations

import numpy as np


def test_a_transferred_twin_plans_no_object_inside_the_robot_that_stands_there(monkeypatch):
    """Matrix 6e63436, YAM_bimanual push_switch V-SC seed 0: a swapped can under the right gripper was
    written 13.6 mm into its finger by the reset drop. The removed YAMLab bimanual profile (the yam variant on two arms,
    abc_aligned) is rebuilt here as the frozen reference: no shipped rig plans an object inside itself on any twin."""
    from realm.environments.shared_planner import build_plan as shared_plan
    from realm.environments.legalize import clear_robot
    from realm.environments.spec import ScenePlan
    from realm.environments.view_setup import shared_robot_boxes
    from realm.robots import occupancy
    from realm.robots import yam

    profiles = dict(yam.config()["profiles"], YAM_bimanual=dict(variant="yam", arms=2, gains="abc_aligned"))
    monkeypatch.setitem(yam.config(), "profiles", profiles)
    robot = yam.YamRobot(key="YAM_bimanual")
    plan = shared_plan("REALM_DROID10_TWIN/push_switch/default.yaml", robot, np.random.default_rng(0), [0], "V-SC",
                       "hdri:twin__push_switch")
    spec = ScenePlan.from_dict(plan).env_specs[0]
    assert any("distractor_0 was planned inside the robot (right_left_finger)" in note for note in spec.notes)
    translation = np.asarray(spec.transfer.translation, float)
    boxes = occupancy.translated(shared_robot_boxes(robot, spec.transfer.start), -translation)
    assert clear_robot(spec, boxes) == []                                 # nothing left inside it
