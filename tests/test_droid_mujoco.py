"""CPU MuJoCo dynamics and native DM Robotics solver; no Isaac Sim or GPU required."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from tests.droid_dynamics_reference import DroidDynamics

pytest.importorskip("mujoco")


def test_droid_reference_model_has_seven_joints_and_correct_coriolis_properties():
    dyn = DroidDynamics()
    assert dyn.model.nq == dyn.model.nv == 7
    q = np.array([[0, -.6, 0, -2.3, 0, 1.7, 0]])
    velocity = np.array([[.2, -.1, .3, -.2, .1, .05, -.2]])
    np.testing.assert_allclose(dyn.coriolis(q, q*0), 0, atol=1e-12)
    first = dyn.coriolis(q, velocity)
    assert np.isfinite(first).all() and np.linalg.norm(first) > 1e-5
    np.testing.assert_allclose(dyn.coriolis(q, velocity*2), first*4, atol=1e-10)
    np.testing.assert_allclose(dyn.coriolis(q, -velocity), first, atol=1e-10)


def _per_env_reference(model, q, velocity):
    """The previous implementation: one single-arm MjData, mj_fwdPosition + mj_fwdVelocity per env."""
    import mujoco

    data, rows = mujoco.MjData(model), []
    for position, speed in zip(q, velocity):
        data.qpos[:], data.qvel[:] = position, speed
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        bias = data.qfrc_bias.copy()
        data.qvel[:] = 0
        mujoco.mj_fwdVelocity(model, data)
        rows.append(bias - data.qfrc_bias)
    return np.asarray(rows)


def test_batched_reference_dynamics_are_bitwise_per_env_and_do_not_leak_state():
    dyn = DroidDynamics()
    rng = np.random.default_rng(17)
    limits = dyn.model.jnt_range
    for count in (1, 17, 3, 17, 96):
        q = rng.uniform(limits[:, 0], limits[:, 1], (count, 7))
        velocity = rng.uniform(-3, 3, q.shape)
        velocity[::3] = 0
        np.testing.assert_array_equal(dyn.coriolis(q, velocity), _per_env_reference(dyn.model, q, velocity))
        np.testing.assert_array_equal(dyn.coriolis(q, q*0), 0)
        # Each env is independent of its batch neighbours.
        np.testing.assert_array_equal(dyn.coriolis(q[-1:], velocity[-1:]), dyn.coriolis(q, velocity)[-1:])
    # Float32 states (the simulator's dtype) are widened exactly, as the old per-env copy did.
    q32, v32 = q.astype(np.float32), velocity.astype(np.float32)
    np.testing.assert_array_equal(dyn.coriolis(q32, v32), _per_env_reference(dyn.model, q32, v32))


def test_batched_dynamics_pipeline_is_bitwise_equal_to_original_full_forward():
    import mujoco

    dynamics = DroidDynamics()
    original = mujoco.MjData(dynamics.model)
    rng = np.random.default_rng(724)
    limits = dynamics.model.jnt_range
    q = np.r_[rng.uniform(limits[:, 0], limits[:, 1], (512,7)), limits.T]
    velocity = rng.uniform(-3, 3, q.shape)
    velocity[::4] = 0
    expected = []
    for position, speed in zip(q, velocity):
        original.qpos[:], original.qvel[:] = position, speed
        mujoco.mj_forward(dynamics.model, original)
        bias = original.qfrc_bias.copy()
        original.qvel[:] = 0
        mujoco.mj_forward(dynamics.model, original)
        expected.append(bias-original.qfrc_bias)
    np.testing.assert_array_equal(dynamics.coriolis(q, velocity), expected)
    np.testing.assert_array_equal(_per_env_reference(dynamics.model, q, velocity), expected)


#: |device - MuJoCo| Coriolis bound [N m]: MuJoCo diagonalises each ``fullinertia`` iteratively (mju_eig3), 4.6e-7 kg m^2
#: off the authored tensor; on MuJoCo's own compiled inertias the recursion agrees to 1.6e-13 (P5c).
CORIOLIS_ATOL = 5e-7


def test_device_coriolis_matches_the_reference_dynamics():
    """coriolis_rne, NumPy and torch, equals DroidDynamics within CORIOLIS_ATOL on random states, joint limits and
    speeds up to 3 rad/s; the torch path from float32 states (the simulator's) within float32 rounding."""
    from realm.robots.droid_control import TorchCoriolis, coriolis_rne, panda_chain

    dynamics, chain = DroidDynamics(), panda_chain()
    rng = np.random.default_rng(5)
    limits = dynamics.model.jnt_range
    q = np.r_[rng.uniform(limits[:, 0], limits[:, 1], (512, 7)), limits.T]
    velocity = rng.uniform(-3, 3, q.shape)
    velocity[::5] = 0
    reference = dynamics.coriolis(q, velocity)
    np.testing.assert_allclose(coriolis_rne(q, velocity, chain), reference, rtol=0, atol=CORIOLIS_ATOL)
    np.testing.assert_array_equal(coriolis_rne(q[::5], velocity[::5], chain), 0)
    torch = pytest.importorskip("torch")
    q32, v32 = torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(velocity, dtype=torch.float32)
    device = TorchCoriolis(torch, "cpu")(q32, v32)
    assert device.dtype == torch.float32
    np.testing.assert_allclose(device.numpy(), dynamics.coriolis(q32.numpy(), v32.numpy()).astype(np.float32),
                               rtol=1e-6, atol=CORIOLIS_ATOL)


@pytest.mark.skipif(sys.platform != "linux", reason="DM Robotics native controller wheels are Linux x86_64")
def test_native_dm_robotics_effector_holds_zero_and_limits_nonzero_commands():
    from realm.robots.robot_ik.robot_ik_solver import RobotIKSolver

    solver = RobotIKSolver()
    state = {"joint_positions": np.array([0, -.6, 0, -2.3, 0, 1.7, 0]),
             "joint_velocities": np.zeros(7)}
    zero = solver.cartesian_velocity_to_joint_velocity(np.zeros(6), state)
    assert np.isfinite(zero).all()
    command = solver.cartesian_velocity_to_joint_velocity(np.array([.1, 0, 0, 0, 0, 0]), state)
    delta = solver.joint_velocity_to_delta(command)
    assert np.isfinite(delta).all() and np.max(np.abs(delta)) <= .2 + 1e-8
    assert np.linalg.norm(delta) > 0


#: 500 joint deltas the mapper returned before its 2026-11 rewrite (droid-derived code, panda.xml with DROID's
#: inertials), for the inputs of :func:`_recorded_mapper_inputs`: the rewrite (and Franka's panda.xml) reproduce
#: them bit for bit on the control venv's lock (.docker/control-requirements.lock).
MAPPER_GOLDEN = Path(__file__).parent / "golden" / "droid_ik_solves.json"


def _recorded_mapper_inputs(count=500, seed=20261128):
    "Joint states inside the limits (qd zero on even rows) and normalised commands, about half of them saturated."
    from tests.fakes.franka import FRANKA_Q_MAX, FRANKA_Q_MIN

    rng = np.random.default_rng(seed)
    q = rng.uniform(np.add(FRANKA_Q_MIN, 5e-3), np.subtract(FRANKA_Q_MAX, 5e-3), (count, 7))
    qd = rng.uniform(-1, 1, (count, 7))
    qd[::2] = 0
    direction = rng.normal(size=(count, 2, 3))
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    velocity = (direction * rng.uniform(0, 2, (count, 2, 1))).reshape(count, 6)
    return q, qd, velocity


@pytest.mark.skipif(sys.platform != "linux", reason="native mapper requires Linux x86_64")
def test_mapper_reproduces_the_recorded_solves():
    """One solver, the cases in order (as one ik_worker env meets them): every joint delta equals the recorded
    one to 1e-9 rad (bitwise on the lock; the bound leaves room for another BLAS)."""
    from realm.robots.robot_ik.robot_ik_solver import RobotIKSolver

    expected = np.array(json.loads(MAPPER_GOLDEN.read_text())["delta"])
    solver = RobotIKSolver()
    actual = np.array([solver.joint_velocity_to_delta(solver.cartesian_velocity_to_joint_velocity(
        velocity, dict(joint_positions=q, joint_velocities=qd))) for q, qd, velocity in zip(*_recorded_mapper_inputs())])
    assert np.abs(expected).max() > 0.19 and (np.abs(expected).max(axis=1) > 0.2 - 1e-12).sum() > 10
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.skipif(sys.platform != "linux", reason="native mapper requires Linux x86_64")
def test_isolated_worker_solves_batches_and_keeps_zero_commands_stationary(monkeypatch):
    from realm.robots.ik_worker import IKWorker

    monkeypatch.setenv("REALM_CONTROL_PYTHON", sys.executable)
    worker = IKWorker()
    try:
        q = np.tile([0, -.6, 0, -2.3, 0, 1.7, 0], (2,1))
        qd = np.zeros_like(q)
        command = np.array([[0,0,0,0,0,0], [.1,0,0,0,0,0]])
        delta = worker.solve(q, qd, command)
        assert delta.shape == (2,7) and np.isfinite(delta).all()
        np.testing.assert_array_equal(delta[0], 0)
        assert 0 < np.linalg.norm(delta[1]) and np.abs(delta).max() <= .2 + 1e-8
        worker.reset()
        np.testing.assert_allclose(worker.solve(q, qd, command), delta, atol=1e-8)
    finally:
        worker.close()


@pytest.mark.skipif(sys.platform != "linux", reason="native mapper requires Linux x86_64")
def test_sharded_binary_workers_match_one_in_process_solver_per_env_bitwise(monkeypatch):
    """Envs split over 3 worker processes meet the same warm-started solver, call for call, as the
    original single JSON worker's loop (one RobotIKSolver per env, zero commands skip the solve)."""
    from realm.robots.ik_worker import IKWorker
    from realm.robots.robot_ik.robot_ik_solver import RobotIKSolver

    monkeypatch.setenv("REALM_CONTROL_PYTHON", sys.executable)
    count = 7
    rng = np.random.default_rng(31)
    worker = IKWorker(count, shards=3)
    solvers = []

    def reference(q, qd, velocity):
        while len(solvers) < len(q):
            solvers.append(RobotIKSolver())
        rows = []
        for solver, *state in zip(solvers, q.tolist(), qd.tolist(), velocity.tolist()):
            if np.linalg.norm(state[2]) < 1e-4:
                rows.append([0.] * 7)
            else:
                speed = solver.cartesian_velocity_to_joint_velocity(state[2], dict(
                    joint_positions=np.asarray(state[0]), joint_velocities=np.asarray(state[1])))
                rows.append(solver.joint_velocity_to_delta(speed).tolist())
        return np.asarray(rows, float)

    try:
        assert len(worker.processes) == 3
        q = np.tile(np.float32([0, -.6, 0, -2.3, 0, 1.7, 0]), (count, 1))
        for step in range(8):
            if step == 4:
                worker.reset()
                solvers.clear()
            qd = rng.uniform(-.3, .3, (count, 7)).astype(np.float32)
            velocity = rng.uniform(-1.2, 1.2, (count, 6))
            velocity[step % count] = 0
            delta = worker.solve(q, qd, velocity)
            np.testing.assert_array_equal(delta, reference(q, qd, velocity))
            q = (q + delta).astype(np.float32)
        with pytest.raises(ValueError):
            worker.solve(q[:2], qd[:2], velocity[:2])
    finally:
        worker.close()
