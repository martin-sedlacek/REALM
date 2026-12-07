"""Structural checks for the shipped robot USDs; requires usd-core, never a GPU."""

from __future__ import annotations

import pytest

from realm.robots.manipulators import ROBOTS

pytest.importorskip("pxr")
from pxr import Usd, UsdPhysics  # noqa: E402


@pytest.mark.parametrize("key", ROBOTS)
def test_robot_usd_matches_the_control_and_contact_layout(key):
    robot = ROBOTS[key]()
    stage = Usd.Stage.Open(robot.usd_path)
    root = stage.GetDefaultPrim()
    assert root.IsValid()
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    controlled = {
        j
        for side in robot.sides
        for j in robot.arm_joints[side] + robot.finger_joints[side]
    }
    if robot.waist:
        controlled.add(robot.waist_joint)
    assert controlled <= joints.keys()
    for name in controlled:
        assert not joints[name].IsA(UsdPhysics.FixedJoint)
    for links in robot.hand_links.values():
        for name in links:
            assert stage.GetPrimAtPath(root.GetPath().AppendChild(name)).IsValid()


@pytest.mark.parametrize("key", ROBOTS)
def test_collision_topology_covers_hands_and_excludes_fixed_support(key):
    from realm.sim.contact_topology import arm_topology, self_mask

    robot = ROBOTS[key]()
    sensing, bodies, edges = arm_topology(robot.usd_path, tuple(
        joint for side in robot.sides for joint in robot.arm_joints[side]))
    assert len(sensing) < len(bodies)
    assert all(link in sensing for links in robot.hand_links.values() for link in links)
    mask = self_mask(sensing, bodies, edges)
    assert mask.shape == (len(sensing), len(bodies))
    assert not any(mask[i, bodies.index(link)] for i, link in enumerate(sensing))
