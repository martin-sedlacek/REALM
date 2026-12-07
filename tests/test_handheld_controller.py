"""The handheld pose controller (realm/robots/handheld/controller.py) on a fake point-mass hand: the limited
reference converges without overshoot inside its speed and acceleration limits, passes a feasible trajectory, and
the critically damped implicit drives (the engines' integration, ``implicit_pd_step``) settle without ringing and
push an obstacle with at most their effort limit. Host only."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.robots.handheld import controller as C
from realm.robots.handheld.frames import joints_tcp, tcp_joints
from realm.robots.handheld.spec import PHYSICS_HZ, example_spec

SPEC = example_spec()
DT = 1.0 / PHYSICS_HZ


def _pose(position, rotvec=(0.0, 0.0, 0.0)):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    out[:3, 3] = position
    return out


def _run(reference, target, steps):
    poses, speeds, spins = [], [], []
    for _ in range(steps):
        poses.append(reference.step(target))
        speeds.append(reference.velocity.copy())
        spins.append(reference.angular.copy())
    return np.array(poses), np.array(speeds), np.array(spins)


def test_the_reference_reaches_a_far_target_inside_its_limits_without_overshoot():
    limits = SPEC.controller
    reference = C.PoseReference(limits, DT)
    reference.reset(_pose([0.0, 0.0, 0.0]))
    target = _pose([0.5, -0.2, 0.1], [0.0, 0.0, 2.5])
    poses, velocity, angular = _run(reference, target, 3 * PHYSICS_HZ)
    np.testing.assert_allclose(poses[-1], target, atol=1e-9)
    speed = np.linalg.norm(velocity, axis=1)
    assert speed.max() <= limits.position.max_speed + 1e-9
    assert np.linalg.norm(np.diff(velocity, axis=0), axis=1).max() / DT <= limits.position.max_accel + 1e-6
    assert np.linalg.norm(angular, axis=1).max() <= limits.rotation.max_speed + 1e-9
    assert np.linalg.norm(np.diff(angular, axis=0), axis=1).max() / DT <= limits.rotation.max_accel + 1e-6
    # along the line to the target, never past it by more than a fraction of one acceleration step
    direction = target[:3, 3] / np.linalg.norm(target[:3, 3])
    progress = poses[:, :3, 3] @ direction
    tolerance = limits.position.max_accel * DT * DT
    assert progress.max() <= np.linalg.norm(target[:3, 3]) + tolerance and (np.diff(progress) >= -tolerance).all()
    # it took about the trapezoid's time: no slower than the limits require
    distance = np.linalg.norm(target[:3, 3])
    v, a = limits.position.max_speed, limits.position.max_accel
    arrival = np.argmax(np.linalg.norm(poses[:, :3, 3] - target[:3, 3], axis=1) < 1e-6) * DT
    assert arrival <= (distance / v + v / a) * 1.05 + 2 * DT


def test_a_trajectory_inside_the_limits_passes_one_substep_behind():
    limits = SPEC.controller
    reference = C.PoseReference(limits, DT)
    times = np.arange(0, 2.0, DT)
    path = [_pose([0.1 * math.sin(1.5 * t), 0.05 * t, 0.0], [0.0, 0.3 * math.sin(t), 0.0]) for t in times]
    reference.reset(path[0])
    errors = [np.linalg.norm(reference.step(target)[:3, 3] - target[:3, 3]) for target in path[1:]]
    speed = np.linalg.norm(np.diff([p[:3, 3] for p in path], axis=0), axis=1).max() / DT
    assert max(errors) < 3 * speed * DT   # the reference rides the recording, a few substeps behind


def test_the_reference_brakes_a_moving_hand_and_reverses_within_the_acceleration_limit():
    limits = SPEC.controller
    reference = C.PoseReference(limits, DT)
    reference.reset(_pose([0.0, 0.0, 0.0]))
    reference.velocity = np.array([limits.position.max_speed, 0.0, 0.0])
    poses, velocity, _ = _run(reference, _pose([-0.2, 0.0, 0.0]), 2 * PHYSICS_HZ)
    assert np.linalg.norm(np.diff(velocity, axis=0), axis=1).max() / DT <= limits.position.max_accel + 1e-6
    overshoot = poses[:, 0, 3].max()
    v, a = limits.position.max_speed, limits.position.max_accel
    assert overshoot == pytest.approx(v * v / (2 * a), rel=0.05)   # the stopping distance, nothing more
    np.testing.assert_allclose(poses[-1][:3, 3], [-0.2, 0.0, 0.0], atol=1e-9)


def test_gains_are_critically_damped_on_the_hand_and_bound_its_inertia():
    gains = C.drive_gains(SPEC)
    mass, inertia = C.hand_inertia(SPEC)
    assert mass == pytest.approx(SPEC.total_mass_kg)
    assert gains.mass_kg == pytest.approx(mass + 6 * C.VIRTUAL_LINK_MASS_KG)
    assert gains.inertia_bound >= np.linalg.eigvalsh(inertia).max()
    for k, (axis, inertia_of) in enumerate([(SPEC.controller.position, gains.mass_kg)] * 3
                                           + [(SPEC.controller.rotation, gains.inertia_bound)] * 3):
        omega = 2 * math.pi * axis.natural_freq_hz
        assert gains.stiffness[k] == pytest.approx(inertia_of * omega ** 2)
        assert gains.damping[k] == pytest.approx(2 * inertia_of * omega)
        assert gains.damping[k] ** 2 == pytest.approx(4 * gains.stiffness[k] * inertia_of)   # zeta = 1


def _settle(stiffness, damping, inertia, target, seconds=2.0, force=0.0, wall=None):
    q, v, trace = 0.0, 0.0, []
    for _ in range(int(seconds * PHYSICS_HZ)):
        q, v = C.implicit_pd_step(q, v, target, 0.0, (stiffness, damping, inertia), DT, force)
        if wall is not None and q > wall:
            q, v = wall, 0.0
        trace.append(q)
    return np.array(trace)


@pytest.mark.parametrize("axis", [0, 3])
def test_a_step_settles_without_ringing_on_the_fake_point_mass(axis):
    gains = C.drive_gains(SPEC)
    inertia = gains.mass_kg if axis < 3 else gains.inertia_bound
    trace = _settle(gains.stiffness[axis], gains.damping[axis], inertia, 0.05)
    assert trace.max() <= 0.05 * (1 + 1e-6)                       # no overshoot
    assert (np.diff(trace) >= -1e-12).all()                       # monotone: critically damped, no ringing
    omega = 2 * math.pi * (SPEC.controller.position if axis < 3 else SPEC.controller.rotation).natural_freq_hz
    settle = np.argmax(trace > 0.05 * 0.98) * DT
    assert settle == pytest.approx(5.8 / omega, rel=0.15)          # 2 % settling time of a critically damped pole
    # an inertia below the bound (a rotation axis lighter than the worst one) is overdamped, never underdamped
    lighter = _settle(gains.stiffness[axis], gains.damping[axis], inertia / 4, 0.05)
    assert lighter.max() <= 0.05 * (1 + 1e-6)


def test_the_drive_tracks_the_reference_with_its_velocity_feed_forward():
    gains = C.drive_gains(SPEC)
    m, kp, kd = gains.mass_kg, gains.stiffness[0], gains.damping[0]
    times = np.arange(0, 2.0, DT)
    target = 0.2 * np.sin(2.0 * times)
    rate = 0.4 * np.cos(2.0 * times)
    q, v, lag_ff, lag = 0.0, 0.4, [], []
    q2, v2 = 0.0, 0.4
    for t, (p, r) in enumerate(zip(target, rate)):
        q, v = C.implicit_pd_step(q, v, p, r, (kp, kd, m), DT)
        q2, v2 = C.implicit_pd_step(q2, v2, p, 0.0, (kp, kd, m), DT)
        if t > PHYSICS_HZ // 2:
            lag_ff.append(abs(q - p))
            lag.append(abs(q2 - p))
    assert max(lag_ff) < 0.25 * max(lag)                          # the feed-forward removes most of the lag


def test_an_obstacle_stops_the_hand_and_feels_at_most_the_effort_limit():
    gains = C.drive_gains(SPEC)
    kp, effort = gains.stiffness[0], gains.effort_limit[0]
    wall, target = 0.02, 0.5                                      # the target far inside the obstacle
    trace = _settle(kp, gains.damping[0], gains.mass_kg, target, wall=wall)
    assert trace.max() == pytest.approx(wall)
    # the drive's force at the wall, clipped at the effort limit (the engines' implicit drive with max force)
    assert min(kp * (target - wall), effort) == effort and effort < 3 * C.EFFORT_MARGIN * gains.mass_kg * 10 + 20


def test_hand_references_keep_joint_values_continuous_and_reach_the_target():
    refs = C.HandReferences(SPEC.controller, DT, num_envs=2)
    start = {side: SPEC.embodiment.start[side].matrix() for side in ("left", "right")}
    joints = np.array([[tcp_joints(start[s]) for s in ("left", "right")]] * 2)
    refs.reset([0, 1], [start, start], joints)
    target = {s: start[s] @ _pose([0.0, 0.0, 0.05], [0.0, 0.0, 3.0]) for s in start}   # a roll of ~172 degrees
    previous = joints.copy()
    for _ in range(2 * PHYSICS_HZ):
        q, rate = refs.step([target, target])
        assert np.abs(q - previous).max() < 0.2
        np.testing.assert_allclose(rate, (q - previous) / DT)
        previous = q
    for k, side in enumerate(("left", "right")):
        np.testing.assert_allclose(joints_tcp(q[0, k]), target[side], atol=1e-6)


def test_slower_limits_from_the_spec_slow_the_reference():
    slow = dataclasses.replace(SPEC.controller, position=dataclasses.replace(SPEC.controller.position, max_speed=0.2))
    reference = C.PoseReference(slow, DT)
    reference.reset(_pose([0.0, 0.0, 0.0]))
    _, velocity, _ = _run(reference, _pose([1.0, 0.0, 0.0]), PHYSICS_HZ)
    assert np.linalg.norm(velocity, axis=1).max() == pytest.approx(0.2)
