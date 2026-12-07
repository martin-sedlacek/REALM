"""The handheld frames (realm/robots/handheld/frames.py): the virtual chain's pose <-> joints map (round trips,
continuity, its one singularity) and the per-dataset frame adapters (round trips, the mirrored left hand, the
XTac-style mirrored and Daimon-style base_link conventions, both quaternion orders). Host only."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.robots.handheld import frames as F
from realm.robots.handheld.spec import Mirror, example_spec

RNG = np.random.default_rng(7)


def _pose(rotation=None, position=None):
    out = np.eye(4)
    out[:3, :3] = Rotation.random(random_state=RNG).as_matrix() if rotation is None else rotation
    out[:3, 3] = RNG.uniform(-0.5, 0.5, 3) if position is None else position
    return out


def test_chain_joints_reproduce_the_pose_away_from_the_singularity():
    for _ in range(500):
        pose = _pose()
        if F.singularity_margin_deg(pose) < 1.0:
            continue
        q = F.tcp_joints(pose)
        np.testing.assert_allclose(F.joints_tcp(q), pose, atol=1e-9)
        np.testing.assert_allclose(q[:3], pose[:3, 3])


def test_the_chain_end_frame_puts_the_singularity_at_a_vertical_opening_axis():
    np.testing.assert_allclose(F.TCP_TO_END[:, 0], [0, 1, 0])   # E_x is the TCP's opening axis
    assert np.linalg.det(F.TCP_TO_END) == pytest.approx(1.0)
    # a top grasp (approach down, opening axis horizontal) is as far from it as a pose can be
    top = _pose(Rotation.from_euler("y", 180, degrees=True).as_matrix(), np.zeros(3))
    assert F.singularity_margin_deg(top) == pytest.approx(90.0)
    assert abs(F.tcp_joints(top)[4]) < 1e-9                       # pitch 0
    # the opening axis vertical: pitch +-90, and the pose still round-trips
    vertical = _pose(Rotation.from_euler("x", 90, degrees=True).as_matrix(), np.zeros(3))
    assert F.singularity_margin_deg(vertical) == pytest.approx(0.0, abs=1e-6)
    q = F.tcp_joints(vertical, reference=[0, 0, 0, 0.3, 1.5, 0.0])
    assert abs(abs(q[4]) - math.pi / 2) < 1e-6 and q[3] == pytest.approx(0.3)
    np.testing.assert_allclose(F.joints_tcp(q), vertical, atol=1e-9)


def test_the_example_start_poses_are_far_from_the_singularity():
    spec = example_spec()
    for pose in spec.embodiment.start.values():
        assert F.singularity_margin_deg(pose.matrix()) > 60.0


def test_joint_values_stay_continuous_through_full_turns():
    "Yaw about the vertical twice around and a roll about the approach axis: no 2 pi jump, nothing flips."
    start = example_spec().embodiment.start["left"].matrix()
    q = F.tcp_joints(start)
    previous = q
    for k in range(1, 721):
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_euler("z", k, degrees=True).as_matrix() @ start[:3, :3] @ \
            Rotation.from_euler("z", 0.5 * k, degrees=True).as_matrix()
        turn[:3, 3] = start[:3, 3]
        q = F.tcp_joints(turn, previous)
        assert np.abs(q[3:] - previous[3:]).max() < math.radians(3.0), k
        np.testing.assert_allclose(F.joints_tcp(q), turn, atol=1e-9)
        previous = q


def test_a_spin_about_the_vertical_unwraps_the_yaw():
    start = example_spec().embodiment.start["left"].matrix()
    previous = q0 = F.tcp_joints(start)
    for k in range(1, 721):
        spin = start.copy()
        spin[:3, :3] = Rotation.from_euler("z", k, degrees=True).as_matrix() @ start[:3, :3]
        previous = F.tcp_joints(spin, previous)
    assert previous[3] - q0[3] == pytest.approx(4 * math.pi, abs=1e-6)   # two turns, not folded back
    np.testing.assert_allclose(previous[4:], q0[4:], atol=1e-9)


def test_the_other_euler_branch_is_taken_when_it_is_nearer():
    pose = _pose(Rotation.from_euler("ZYX", [0.2, 1.4, 0.1]).as_matrix() @ F.TCP_TO_END.T, np.zeros(3))
    near = F.tcp_joints(pose, reference=[0, 0, 0, 0.2 + math.pi, math.pi - 1.6, 0.1 + math.pi])
    assert near[4] > math.pi / 2                                  # past +90: the continuous continuation
    np.testing.assert_allclose(F.joints_tcp(near), pose, atol=1e-9)


def test_quaternions_on_the_wire_have_a_nonnegative_scalar_in_either_order():
    for _ in range(100):
        pose = _pose()
        for order in ("xyzw", "wxyz"):
            wire = F.wire_pose(pose, order)
            assert (wire[6] if order == "xyzw" else wire[3]) >= 0
            np.testing.assert_allclose(F.pose_from_wire(wire, order), pose, atol=1e-12)
    xyzw, wxyz = F.wire_pose(pose, "xyzw"), F.wire_pose(pose, "wxyz")
    np.testing.assert_allclose(wxyz[3:], xyzw[[6, 3, 4, 5]])


def _dataset(**changes):
    return dataclasses.replace(example_spec().dataset, **changes)


#: An XTac-style dataset: the left hand mirrored across the dataset world's y = 0 plane (its TCP's y flipped too),
#: the dataset world rotated about the vertical and offset from the torso.
XTAC_LIKE = dict(name="xtac_like", mirror={"left": Mirror("y", "y"), "right": None},
                 world_rotation=tuple(map(tuple, Rotation.from_euler("z", 90, degrees=True).as_matrix())),
                 world_origin=(0.3, 0.0, -0.4))
#: A Daimon-style dataset: base_link +X up, +Y right, +Z forward (REALM's TCP axes), its origin 0.16 m behind the
#: TCP along the approach axis; poses in a world with +X forward, +Z up.
DAIMON_LIKE = dict(name="daimon_like", mirror={"left": None, "right": None},
                   tcp_rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), tcp_offset=(0.0, 0.0, -0.16))


@pytest.mark.parametrize("convention", [{}, XTAC_LIKE, DAIMON_LIKE], ids=["example", "xtac_like", "daimon_like"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_dataset_adapters_round_trip(convention, side):
    frames = F.DatasetFrames(_dataset(**convention), side)
    for _ in range(50):
        realm = _pose()
        dataset = frames.from_realm(realm)
        assert np.linalg.det(dataset[:3, :3]) == pytest.approx(1.0)   # a proper rotation, mirrored or not
        np.testing.assert_allclose(frames.to_realm(dataset), realm, atol=1e-12)
        wire = frames.to_wire(dataset)
        np.testing.assert_allclose(frames.to_realm(frames.from_wire(wire)), realm, atol=1e-12)
    assert frames.opening_from_dataset(frames.opening_to_dataset(0.042)) == pytest.approx(0.042)


def test_the_mirrored_left_hand_sees_the_right_hand_mirror_image():
    "A left pose mirrored across the sagittal plane reads, on the wire, as the right hand at that mirror pose would."
    dataset = _dataset(**XTAC_LIKE)
    left, right = F.DatasetFrames(dataset, "left"), F.DatasetFrames(dataset, "right")
    assert left.mirrored and not right.mirrored
    mirror = np.diag([1.0, -1.0, 1.0, 1.0])   # the dataset world's y = 0 plane (and the TCP's y)
    for _ in range(50):
        right_dataset = right.from_realm(_pose())
        left_true = mirror @ right_dataset @ mirror               # the left hand at the right hand's mirror image
        left_pose = left.world @ left_true @ left.tcp_inv          # where that left hand is (no mirroring applied)
        np.testing.assert_allclose(left.from_realm(left_pose), right_dataset, atol=1e-12)
        np.testing.assert_allclose(right.from_realm(left_pose), left_true, atol=1e-12)
    # mirroring twice is the identity: the map is its own inverse on the reflections
    np.testing.assert_allclose(left.s_world @ left.s_world, np.eye(4))
    np.testing.assert_allclose(left.s_tcp @ left.s_tcp, np.eye(4))


def test_a_daimon_like_base_link_maps_to_the_tcp_by_its_offset_alone():
    frames = F.DatasetFrames(_dataset(**DAIMON_LIKE), "right")
    realm = _pose()
    dataset = frames.from_realm(realm)
    np.testing.assert_allclose(dataset[:3, :3], realm[:3, :3], atol=1e-12)       # the same axes
    np.testing.assert_allclose(dataset[:3, 3], realm[:3, 3] + realm[:3, 2] * -0.16, atol=1e-12)  # behind the TCP


def test_the_dataset_world_anchors_in_the_torso_frame():
    frames = F.DatasetFrames(_dataset(**XTAC_LIKE), "right")
    realm = np.eye(4)
    realm[:3, 3] = [0.3, 0.0, -0.4]          # the dataset world's origin
    dataset = frames.from_realm(realm)
    np.testing.assert_allclose(dataset[:3, 3], 0.0, atol=1e-12)
    np.testing.assert_allclose(dataset[:3, :3], Rotation.from_euler("z", -90, degrees=True).as_matrix(), atol=1e-12)


@pytest.mark.parametrize("margin_deg", [1.4, 0.07])
def test_a_pass_by_the_singularity_keeps_the_joints_continuous_and_exact(margin_deg):
    """The recorded closest passes (XTac 1.4 deg, Daimon 0.07 deg): sweeping the opening axis past vertical at that
    margin, every joint target reproduces the pose, nothing jumps by a turn, and yaw and roll swing at most half a
    turn per substep (their sum, the pose, moves smoothly)."""
    previous, worst = None, 0.0
    for k in range(-240, 241):
        pose = np.eye(4)   # turning about torso y at 2 rad/s, the opening axis passing margin_deg from vertical
        pose[:3, :3] = Rotation.from_rotvec([0.0, 2.0 * k / 240, 0.0]).as_matrix() @ \
            Rotation.from_euler("x", 90 - margin_deg, degrees=True).as_matrix()
        q = F.tcp_joints(pose, previous)
        np.testing.assert_allclose(F.joints_tcp(q), pose, atol=1e-9)
        if previous is not None:
            worst = max(worst, float(np.abs(q[3:] - previous[3:]).max()))
        previous = q
    assert worst < math.pi / 2
