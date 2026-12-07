"""G1 / G1-D arm IK offline: the expert's damped-least-squares ArmIK (NumPy) and, with casadi, the UnifoLM
adapter's dual-arm Unitree formulation, checked against the URDF forward kinematics of
realm.robots.g1_spec.UrdfKinematics (a separate code path: link-tree walk vs the IK's flattened chain)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.robots.arm_ik import ArmIK
from realm.robots import g1_spec as g1

MODELS = ("g1d", "g1s")


def urdf_tool(model, side, q, offset):
    "4x4 Dex1 base frame shifted ``offset`` along its x, in the torso frame, from the URDF link tree."
    pose = g1.kinematics(model).pose_in(g1.DEX1_BASE_LINK.format(side=side), g1.TORSO_LINK,
                                        dict(zip(g1.arm_joint_names(side), q)))
    pose[:3, 3] += pose[:3, 0] * offset
    return pose


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("side", g1.SIDES)
def test_arm_ik_forward_kinematics_is_the_urdf(model, side):
    ik = ArmIK(model, side)
    assert ik.names == g1.arm_joint_names(side)
    joints = g1.kinematics(model).joints
    np.testing.assert_array_equal(np.c_[ik.lo, ik.hi], [joints[n]["limit"] for n in ik.names])
    for q in np.random.default_rng(3).uniform(ik.lo, ik.hi, (64, 7)):
        np.testing.assert_allclose(ik.fk(q), urdf_tool(model, side, q, g1.EEF_X), atol=1e-12)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("side", g1.SIDES)
def test_arm_ik_round_trips_random_reachable_poses_inside_the_joint_limits(model, side):
    """Targets are the FK of random joints (0.1 rad inside the limits), seeds 0.3 rad away: every solve succeeds
    with the URDF pose of its answer within the solver's tolerances (4 mm, 8 deg on approach and finger axes)
    and every joint inside its limits. Measured: <= 2 mm and <= 1 deg."""
    ik = ArmIK(model, side)
    rng = np.random.default_rng(17)
    for q in rng.uniform(ik.lo + 0.1, ik.hi - 0.1, (24, 7)):
        target = ik.fk(q)
        seed = np.clip(q + rng.normal(0, 0.3, 7), ik.lo, ik.hi)
        result = ik.solve(target[:3, 3], target[:3, 0], finger=target[:3, 1], q0=seed)
        assert result.ok
        assert np.all(result.q >= ik.lo) and np.all(result.q <= ik.hi)
        reached = urdf_tool(model, side, result.q, g1.EEF_X)
        assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) < 0.004
        assert np.arccos(np.clip(reached[:3, 0] @ target[:3, 0], -1, 1)) < np.deg2rad(8)
        assert np.arccos(np.clip(abs(reached[:3, 1] @ target[:3, 1]), -1, 1)) < np.deg2rad(8)
        assert result.pos_err == pytest.approx(np.linalg.norm(reached[:3, 3] - target[:3, 3]), abs=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_arm_ik_degrades_gracefully_out_of_reach_and_is_deterministic(model):
    ik = ArmIK(model, "left")
    far = ik.solve(np.array([2.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert not far.ok and np.isfinite(far.q).all() and np.all(far.q >= ik.lo) and np.all(far.q <= ik.hi)
    assert far.pos_err > 1.0
    target = ik.fk((ik.lo + ik.hi) / 2 + 0.2)
    first, second = (ArmIK(model, "left").solve(target[:3, 3], target[:3, 0]) for _ in range(2))
    assert first.q.tobytes() == second.q.tobytes()


# ---- Unitree's dual-arm formulation (UnifoLM adapter), needs casadi ------------------------------------


@pytest.fixture(scope="module")
def dual_arm():
    pytest.importorskip("casadi")
    from realm.inference.unitree_ik import G1DualArmIK

    return {model: G1DualArmIK(model) for model in MODELS}


@pytest.mark.parametrize("model", MODELS)
def test_dual_arm_forward_kinematics_is_the_urdf_tcp(dual_arm, model):
    "Controlled frames: each Dex1 base shifted TCP_X along its x; joints [left 7, right 7]."
    ik = dual_arm[model]
    for q in np.random.default_rng(5).uniform(ik.lo, ik.hi, (16, 14)):
        left, right = ik.fk(q)
        np.testing.assert_allclose(left, urdf_tool(model, "left", q[:7], g1.TCP_X), atol=1e-12)
        np.testing.assert_allclose(right, urdf_tool(model, "right", q[7:], g1.TCP_X), atol=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_dual_arm_ik_reaches_random_poses_within_its_regularised_accuracy(dual_arm, model):
    """Upstream's cost (50 |dp|^2 + |log R|^2 + 0.02 |q|^2 + 0.1 |q - q_now|^2) trades accuracy for staying near
    zero and near the current joints: from seeds 0.1 rad off, every solve converges inside the joint limits and
    reaches each target within 2 cm / 0.1 rad (measured: <= 1.2 cm, <= 0.06 rad; median 6 mm). Even started at
    the exact answer it settles up to ~0.3 rad away in joint space: the regulariser, not a defect."""
    ik = dual_arm[model]
    rng = np.random.default_rng(23)
    for q in rng.uniform(ik.lo + 0.1, ik.hi - 0.1, (10, 14)):
        targets = ik.fk(q)
        solution, ok = ik.solve(*targets, np.clip(q + rng.normal(0, 0.1, 14), ik.lo, ik.hi))
        assert ok and np.all(solution >= ik.lo - 1e-9) and np.all(solution <= ik.hi + 1e-9)
        for reached, target in zip(ik.fk(solution), targets):
            assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) < 0.02
            assert Rotation.from_matrix(reached[:3, :3] @ target[:3, :3].T).magnitude() < 0.1


def test_dual_arm_ik_stays_bounded_out_of_reach_and_is_deterministic(dual_arm):
    ik = dual_arm["g1s"]
    q = (ik.lo + ik.hi) / 2
    far = np.eye(4)
    far[:3, 3] = [3.0, 0.0, 0.0]
    solution, _ = ik.solve(far, far, q)
    assert np.isfinite(solution).all() and np.all(solution >= ik.lo - 1e-9) and np.all(solution <= ik.hi + 1e-9)
    targets = ik.fk(q + 0.1)
    first, second = ik.solve(*targets, q)[0], ik.solve(*targets, q)[0]
    np.testing.assert_array_equal(first, second)


def test_weighted_moving_filter_is_unitrees_four_tap_average():
    pytest.importorskip("casadi")
    from realm.inference.unitree_ik import FILTER_WEIGHTS, WeightedMovingFilter

    assert FILTER_WEIGHTS == (0.4, 0.3, 0.2, 0.1) and sum(FILTER_WEIGHTS) == pytest.approx(1)
    smooth = WeightedMovingFilter()
    out = [float(smooth(np.array([float(v)]))[0]) for v in (0, 1, 2, 3, 3, 4)]
    # Pass-through until four samples, then 0.4 x_t + 0.3 x_t-1 + 0.2 x_t-2 + 0.1 x_t-3; a repeat is not re-added.
    assert out == pytest.approx([0, 1, 2, 2.0, 2.0, 0.4 * 4 + 0.3 * 3 + 0.2 * 2 + 0.1 * 1])
    smooth.reset()
    assert float(smooth(np.array([7.0]))[0]) == 7.0
