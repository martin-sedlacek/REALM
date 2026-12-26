"""DROID kinematic contracts offline: the IK's Panda model against Franka's published kinematics, the EE
frame conventions, the joint/effort limits every layer agrees on, and the EE command error law.

The reference (tests/fakes/franka.py) is Franka's own modified-DH table, written independently of the MJCF the
DM Robotics mapper and the Coriolis model load; the MJCF is read with a NumPy body-chain walk, not MuJoCo.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.robots.definition import load_definition
from realm.robots.droid_control import EFFORT_LIMIT, pose_deltas
from realm.robots.robot_cfg import physics_actuators
from realm.robots.robot_ik.robot_ik_solver import MAX_LIN_DELTA, MAX_ROT_DELTA
from tests.fakes.franka import (FRANKA_DQ_MAX, FRANKA_Q_MAX, FRANKA_Q_MIN, FRANKA_TAU_MAX, HAND_IN_FLANGE, PANDA_XML,
                           franka_flange, mjcf_pose, random_q)

DEFINITIONS = ("droid",)


def test_ik_model_kinematics_match_frankas_published_dh_table():
    "The DM mapper's and Coriolis model's MJCF is the Panda: flange and hand poses to 1e-12 on random q."
    rng = np.random.default_rng(11)
    for q in random_q(rng, 64):
        flange = franka_flange(q)
        np.testing.assert_allclose(mjcf_pose(q, "panda_link8"), flange, atol=1e-12)
        hand = mjcf_pose(q, "panda_hand")
        np.testing.assert_allclose(hand[:3, 3], flange[:3, 3], atol=1e-12)          # same origin
        np.testing.assert_allclose(hand[:3, :3], flange[:3, :3] @ HAND_IN_FLANGE.as_matrix(), atol=1e-12)
    # The reset pose of every definition puts the flange in front of and above the base, gripper down.
    for name in DEFINITIONS:
        flange = franka_flange(load_definition(name).reset_joint_pos)
        assert flange[0, 3] > 0.3 and flange[2, 3] > 0.3 and flange[2, 2] < -0.99


def test_wrist_site_shares_the_origin_of_every_definitions_ee_link():
    """The DM effector drives wrist_site (on panda_hand); the env measures the definition's ee_link (panda_hand on
    franka.usd). Both share the flange origin, so position commands agree."""
    root = ET.parse(PANDA_XML).getroot()
    hand = next(b for b in root.iter("body") if b.get("name") == "panda_hand")
    assert [s.get("name") for s in hand.findall("site")] == ["wrist_site"] and hand.find("site").get("pos") is None
    rng = np.random.default_rng(2)
    for name in DEFINITIONS:
        link = load_definition(name).ee_link
        assert link in ("panda_hand", "panda_link8")
        for q in random_q(rng, 8):
            np.testing.assert_allclose(mjcf_pose(q, link)[:3, 3], mjcf_pose(q)[:3, 3], atol=1e-12)


@pytest.mark.parametrize("name", DEFINITIONS)
def test_ee_quat_of_the_ee_link_is_the_flange_frame(name):
    "Observation/command EE quaternions (xyzw) are the flange's (panda_link8): ee_quat undoes panda_hand's -45 deg."
    definition = load_definition(name)
    rng = np.random.default_rng(5)
    q = random_q(rng, 32)
    links = np.array([Rotation.from_matrix(mjcf_pose(row, definition.ee_link)[:3, :3]).as_quat() for row in q])
    flanges = Rotation.from_matrix(np.array([franka_flange(row)[:3, :3] for row in q]))
    measured = Rotation.from_quat(definition.ee_quat(links))
    np.testing.assert_allclose((measured * flanges.inv()).magnitude(), 0, atol=1e-9)


def test_joint_limits_agree_across_datasheet_ik_model_definitions_and_controller():
    root = ET.parse(PANDA_XML).getroot()
    joints = {j.get("name"): j for j in root.iter("joint")}
    ranges = np.array([[float(v) for v in joints[f"panda_joint{i}"].get("range").split()] for i in range(1, 8)])
    np.testing.assert_array_equal(ranges, np.c_[FRANKA_Q_MIN, FRANKA_Q_MAX])
    forces = {a.get("joint"): float(a.get("forcerange").split()[1]) for a in root.iter("velocity") if a.get("joint")}
    np.testing.assert_array_equal([forces[f"panda_joint{i}"] for i in range(1, 8)], FRANKA_TAU_MAX)
    np.testing.assert_array_equal(EFFORT_LIMIT, FRANKA_TAU_MAX)
    for name in DEFINITIONS:
        definition = load_definition(name)
        for family in ("physx", "newton"):
            groups = physics_actuators(definition, family)
            for i, joint in enumerate(definition.arm_joints):
                group = next(g for g in groups.values() if any(re.fullmatch(e, joint) for e in g.joints))
                assert group.effort_limit == FRANKA_TAU_MAX[i], (name, family, joint)
                assert group.velocity_limit == FRANKA_DQ_MAX[i], (name, family, joint)


def _poses(rng, count):
    position = rng.uniform(-0.6, 0.6, (count, 3))
    euler = rng.uniform(-np.pi, np.pi, (count, 3))
    euler[::4, 1] = np.pi / 2 - 1e-7                       # near gimbal lock in the command's Euler angles
    return position, Rotation.from_euler("xyz", euler)


def test_ee_absolute_error_is_the_base_frame_pose_difference():
    "Unclamped: position error = target - current; Euler-xyz delta composed on the current pose gives the target."
    rng = np.random.default_rng(3)
    position, current = _poses(rng, 200)
    step = rng.normal(size=(200, 6))
    step[:, :3] *= 0.07 / np.linalg.norm(step[:, :3], axis=1, keepdims=True) * rng.uniform(0, 1, (200, 1))
    step[:, 3:] *= 0.12 / np.linalg.norm(step[:, 3:], axis=1, keepdims=True) * rng.uniform(0, 1, (200, 1))
    target = Rotation.from_rotvec(step[:, 3:]) * current
    commands = np.c_[position + step[:, :3], target.as_euler("xyz")]
    delta = pose_deltas(commands, position, current.as_quat(), "ee_absolute")
    np.testing.assert_allclose(delta[:, :3], step[:, :3], atol=1e-12)
    assert np.all(np.linalg.norm(delta[:, 3:], axis=1) <= MAX_ROT_DELTA + 1e-12)
    unclamped = np.linalg.norm(delta[:, 3:], axis=1) < MAX_ROT_DELTA
    reached = Rotation.from_euler("xyz", delta[unclamped, 3:]) * current[unclamped]
    np.testing.assert_allclose((reached * target[unclamped].inv()).magnitude(), 0, atol=1e-9)


def test_ee_delta_clamp_keeps_direction_and_passes_small_commands_unchanged():
    rng = np.random.default_rng(9)
    commands = rng.normal(size=(300, 6)) * rng.choice([1e-3, 0.05, 1, 100], (300, 1))
    delta = pose_deltas(commands, np.zeros((300, 3)), np.tile([0, 0, 0, 1.0], (300, 1)), "ee_delta")
    for axes, limit in ((slice(0, 3), MAX_LIN_DELTA), (slice(3, 6), MAX_ROT_DELTA)):
        size, asked = np.linalg.norm(delta[:, axes], axis=1), np.linalg.norm(commands[:, axes], axis=1)
        np.testing.assert_allclose(size, np.minimum(asked, limit), rtol=1e-12)
        small = asked <= limit
        np.testing.assert_array_equal(delta[small][:, axes], commands[small][:, axes])
        cosine = np.sum(delta[:, axes] * commands[:, axes], axis=1) / (size * asked)
        np.testing.assert_allclose(cosine, 1, atol=1e-12)
    # The translation and rotation limits act independently.
    one = pose_deltas([[1, 0, 0, 0, 0, 1e-3]], np.zeros((1, 3)), [[0, 0, 0, 1]], "ee_delta")[0]
    np.testing.assert_allclose(one, [MAX_LIN_DELTA, 0, 0, 0, 0, 1e-3], atol=1e-15)


def test_ee_absolute_delta_does_not_depend_on_the_body_fixed_ee_frame():
    """The command is measured on the flange frame (ee_quat) while the DM mapper drives panda_hand: the base-frame
    rotation error target * current^-1 is the same for any body-fixed frame, so the two frames cannot disagree."""
    rng = np.random.default_rng(21)
    position, current = _poses(rng, 100)
    target = Rotation.from_rotvec(rng.normal(0, 0.05, (100, 3))) * current
    commands = np.c_[position, target.as_euler("xyz")]
    on_flange = pose_deltas(commands, position, current.as_quat(), "ee_absolute")
    offset = HAND_IN_FLANGE
    on_hand = pose_deltas(np.c_[position, (target * offset).as_euler("xyz")], position,
                          (current * offset).as_quat(), "ee_absolute")
    np.testing.assert_allclose(on_hand, on_flange, atol=1e-9)


def test_ee_absolute_rejects_unknown_modes_and_holds_still_at_the_target():
    rng = np.random.default_rng(1)
    position, current = _poses(rng, 50)
    with pytest.warns(UserWarning, match="Gimbal lock"):
        euler = current.as_euler("xyz")
    delta = pose_deltas(np.c_[position, euler], position, current.as_quat(), "ee_absolute")
    np.testing.assert_array_equal(delta[:, :3], 0)
    # A pose read back as Euler angles reproduces itself to 1e-12, except within 1e-7 of gimbal lock (pitch
    # +-pi/2), where the Euler angles themselves carry ~1e-7 rad of round-off.
    gimbal = np.abs(np.abs(euler[:, 1]) - np.pi / 2) < 1e-6
    np.testing.assert_allclose(delta[~gimbal, 3:], 0, atol=1e-12)
    np.testing.assert_allclose(delta[gimbal, 3:], 0, atol=1e-6)
    with pytest.raises(ValueError, match="unknown DROID EE mode"):
        pose_deltas(np.zeros((1, 6)), np.zeros((1, 3)), [[0, 0, 0, 1]], "joint")
