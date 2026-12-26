"""Numerical parity with DROID's matrix impedance law and original command limits."""

from __future__ import annotations

import numpy as np

from realm.robots.droid_control import EFFORT_LIMIT, KQ, KQD, KX, KXD, impedance_effort, pose_deltas


def pose_delta(command, position, quat_xyzw, mode):
    "``pose_deltas`` of one env."
    return pose_deltas(np.asarray(command, float)[None], np.asarray(position)[None], np.asarray(quat_xyzw)[None],
                       mode)[0]


def test_impedance_matches_original_matrix_law_and_clips_compensation_last():
    rng = np.random.default_rng(83)
    q, qd, target = rng.normal(0, .03, (3, 11, 7))
    jac = rng.normal(0, .1, (11, 6, 7))
    compensation = rng.normal(0, 3, (11, 7))
    vectors = [np.asarray(v) for v in (KQ, KQD, KX, KXD, EFFORT_LIMIT)]
    actual = impedance_effort(q, qd, target, jac, *vectors, compensation)
    expected = []
    for i, j in enumerate(jac):
        kp = j.T @ np.diag(KX) @ j + np.diag(KQ)
        kd = j.T @ np.diag(KXD) @ j + np.diag(KQD)
        expected.append(np.clip(kp @ (target[i] - q[i]) - kd @ qd[i] + compensation[i],
                                -vectors[-1], vectors[-1]))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(impedance_effort(q, qd, q, jac*0, *vectors, 10000),
                                  np.broadcast_to(vectors[-1], q.shape))


def test_ee_pose_command_units_angle_wrap_and_delta_limits():
    position, quat = np.zeros(3), [0, 0, 0, 1]
    np.testing.assert_array_equal(pose_delta(np.zeros(6), position, quat, "ee_absolute"), np.zeros(6))
    delta = pose_delta([1, 0, 0, 0, 0, 2*np.pi-.01], position, quat, "ee_absolute")
    np.testing.assert_allclose(delta, [.075, 0, 0, 0, 0, -.01], atol=1e-12)
    delta = pose_delta(np.ones(6), position, quat, "ee_delta")
    np.testing.assert_allclose([np.linalg.norm(delta[:3]), np.linalg.norm(delta[3:])], [.075, .15])


def test_ee_absolute_rotation_error_is_droid_base_frame_angle_diff():
    from scipy.spatial.transform import Rotation

    # Gripper down (roll near pi) at large yaw: a small base-frame x turn must come out as x only.
    current = Rotation.from_euler("xyz", [np.pi - .2, -.4, 1.8])
    target = Rotation.from_rotvec([.05, 0, 0]) * current
    delta = pose_delta(np.r_[0, 0, 0, target.as_euler("xyz")], np.zeros(3), current.as_quat(), "ee_absolute")
    np.testing.assert_allclose(delta, [0, 0, 0, .05, 0, 0], atol=2e-3)


def _scalar_pose_delta(command, position, quat_xyzw, mode):
    """The per-env implementation the batched one replaced, verbatim."""
    from scipy.spatial.transform import Rotation

    command = np.asarray(command, float)
    if mode == "ee_absolute":
        rotation = Rotation.from_euler("xyz", command[3:6]) * Rotation.from_quat(quat_xyzw).inv()
        delta = np.r_[command[:3] - position, rotation.as_euler("xyz")]
    elif mode == "ee_delta":
        delta = command.copy()
    else:
        raise ValueError(mode)
    for axes, limit in ((slice(0, 3), .075), (slice(3, 6), .15)):
        delta[axes] /= max(1.0, np.linalg.norm(delta[axes]) / limit)
    return delta


def test_batched_pose_deltas_equal_the_per_env_original_bitwise():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(41)
    for count in (1, 2, 16, 96):
        positions = rng.normal(0, .4, (count, 3)).astype(np.float32)   # host copies are float32
        quats = Rotation.random(count, random_state=count).as_quat().astype(np.float32)
        commands = rng.normal(0, .6, (count, 6)) * rng.choice([1e-6, 1, 30], (count, 1))
        commands[::5, 4] = np.pi / 2                                        # gimbal lock
        commands[1::7] = np.r_[positions[0], 0, 0, 0] if count > 1 else commands[1::7]
        for mode in ("ee_absolute", "ee_delta"):
            expected = [_scalar_pose_delta(c, p, q, mode) for c, p, q in zip(commands, positions, quats)]
            np.testing.assert_array_equal(pose_deltas(commands, positions, quats, mode), expected)
    nan = np.full((1, 6), np.nan)
    np.testing.assert_array_equal(pose_deltas(nan, np.zeros((1, 3)), [[0, 0, 0, 1]], "ee_delta"),
                                  [_scalar_pose_delta(nan[0], np.zeros(3), [0, 0, 0, 1], "ee_delta")])


def test_ee_modes_resolve_at_the_1x_120hz_physics_rate():
    from realm.environments.env_logic import ee_resolve_substeps

    # A 240 Hz tick (DROID's former Newton tick) / 16 substeps: re-solve on every 2nd substep after the first.
    assert ee_resolve_substeps(1 / 240, 16) == frozenset(range(2, 16, 2))
    # Both engines' 120 Hz tick / 8 substeps: re-solve on every substep after the first.
    assert ee_resolve_substeps(1 / 120, 8) == frozenset(range(1, 8))
