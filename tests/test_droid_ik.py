"""DROID EE control (the native DM Robotics constrained mapper) and Coriolis model against independent references.

MuJoCo CPU only, no Isaac Sim. The DM tests need the isolated control venv (``/opt/realm-control-venv``,
built from ``.docker/control-requirements.lock``) and skip without it; the Coriolis test needs only
MuJoCo. Kinematics come from Franka's published DH table (tests/fakes/franka.py), not from the MJCF the
mapper loads. The arm is moved kinematically: each solve's joint delta is applied exactly (the
simulator's impedance tracking is not part of this check). See wiki/Verification-Protocol.md.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.robots.droid_control import pose_deltas
from realm.robots.robot_ik.robot_ik_solver import MAX_LIN_DELTA, MAX_ROT_DELTA, RELATIVE_MAX_JOINT_DELTA
from tests.fakes.franka import FRANKA_Q_MAX, FRANKA_Q_MIN, HAND_IN_FLANGE, PANDA_XML, franka_flange, random_q

mujoco = pytest.importorskip("mujoco")

LIMITS = np.array([MAX_LIN_DELTA] * 3 + [MAX_ROT_DELTA] * 3)
#: DROID's reset pose (droid.yaml reset_joint_pos) and the pose the existing native-solver tests use.
RESET_Q = np.array([0.0, -0.6283185307179586, 0.0, -2.5132741228718345, 0.0, 1.8849555921538759, 0.0])
LO, HI = np.asarray(FRANKA_Q_MIN), np.asarray(FRANKA_Q_MAX)


def _flange(q):
    pose = franka_flange(q)
    return pose[:3, 3], Rotation.from_matrix(pose[:3, :3])


def test_mujoco_wrist_site_is_the_published_panda_hand():
    model = mujoco.MjModel.from_xml_path(str(PANDA_XML))
    data, site = mujoco.MjData(model), model.site("wrist_site").id
    for q in random_q(np.random.default_rng(8), 64):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        position, rotation = _flange(q)
        np.testing.assert_allclose(data.site_xpos[site], position, atol=1e-12)
        np.testing.assert_allclose(data.site_xmat[site].reshape(3, 3), (rotation * HAND_IN_FLANGE).as_matrix(),
                                   atol=1e-12)


def test_coriolis_term_obeys_the_mass_matrix_identity():
    """DroidDynamics.coriolis(q, qd) = Mdot qd - 1/2 d/dq (qd^T M qd) (Lagrange), with M from mj_mulM by
    central differences: an RNE-independent check of the compensation the impedance law adds."""
    from tests.droid_dynamics_reference import DroidDynamics

    dynamics = DroidDynamics()
    model = dynamics.model
    data = mujoco.MjData(model)

    def mass(q):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        columns = np.zeros((7, 7))
        for column, unit in zip(columns, np.eye(7)):    # mj_mulM: the same call on MuJoCo 3 and 4
            mujoco.mj_mulM(model, data, column, unit)
        return columns.T

    rng = np.random.default_rng(12)
    q = random_q(rng, 6, margin=0.1)
    qd = rng.uniform(-2, 2, q.shape)
    actual = dynamics.coriolis(q, qd)
    h = 1e-6
    for row, position, speed in zip(actual, q, qd):
        partials = [(mass(position + h * e) - mass(position - h * e)) / (2 * h) for e in np.eye(7)]
        mdot = sum(p * v for p, v in zip(partials, speed))
        expected = mdot @ speed - 0.5 * np.array([speed @ p @ speed for p in partials])
        np.testing.assert_allclose(row, expected, rtol=1e-5, atol=1e-6)
        # It does no work: qd . C(q, qd) qd = 1/2 qd^T Mdot qd.
        assert speed @ row == pytest.approx(0.5 * speed @ mdot @ speed, rel=1e-5, abs=1e-6)


@pytest.fixture
def solver_factory():
    pytest.importorskip("dm_control")
    pytest.importorskip("dm_robotics.moma")
    from realm.robots.robot_ik.robot_ik_solver import RobotIKSolver

    return RobotIKSolver


def _step(solver, q, velocity, qd=None):
    "One EE re-solve as ik_worker.main applies it: the joint delta for a normalised Cartesian velocity."
    speed = solver.cartesian_velocity_to_joint_velocity(
        np.asarray(velocity, float), dict(joint_positions=q, joint_velocities=np.zeros(7) if qd is None else qd))
    return solver.joint_velocity_to_delta(speed)


def _velocity(command, q, mode):
    "EEControl.joint_targets' Cartesian velocity for one env, with the pose from the DH reference."
    position, rotation = _flange(q)
    return pose_deltas(np.asarray(command, float)[None], position[None], rotation.as_quat()[None], mode)[0] / LIMITS


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_one_solve_moves_the_flange_along_the_commanded_base_axis(solver_factory, axis, sign):
    """A unit command along one base-frame axis moves the flange by 75-100 % of the per-step limit (7.5 cm /
    0.15 rad) along that axis, and by at most 12 % of the limits along every other axis (measured at the reset
    pose: 75-99 %, cross terms <= 9.3 %; the solve is a first-order velocity map applied as one finite step, and
    the 0.2 rad joint cap shortens the x steps)."""
    solver = solver_factory()
    command = np.zeros(6)
    command[axis] = sign
    delta = _step(solver, RESET_Q, command)
    assert np.isfinite(delta).all() and np.abs(delta).max() <= RELATIVE_MAX_JOINT_DELTA.max() + 1e-12
    (p0, r0), (p1, r1) = _flange(RESET_Q), _flange(RESET_Q + delta)
    motion = np.r_[p1 - p0, (r1 * r0.inv()).as_rotvec()] / LIMITS    # base-frame, in units of the step limit
    assert 0.75 <= sign * motion[axis] <= 1.001
    assert np.abs(np.delete(motion, axis)).max() <= 0.12


def _targets(rng, count):
    "Reachable flange poses: the DH pose of joints near DROID's reset, at least 0.35 rad inside every limit."
    q = np.clip(RESET_Q + rng.normal(0, 0.3, (count, 7)), LO + 0.35, HI - 0.35)
    return [_flange(row) for row in q]


@pytest.mark.parametrize("mode", ("ee_absolute", "ee_delta"))
def test_repeated_solves_reach_random_reachable_poses(solver_factory, mode):
    """Closed loop on kinematics (EE re-solved from the reached joints, as at every physics substep): every target
    within 3 mm / 3 mrad after 60 solves. The DM mapper's regularisation (1e-2) and null-space pull leave a
    0.4-1.7 mm / 0.6-1.3 mrad steady offset (measured, unchanged at 600 solves), far below the 17 mm EE
    sim-to-real alignment."""
    rng = np.random.default_rng(1)
    for position, rotation in _targets(rng, 8):
        solver, q = solver_factory(), RESET_Q.copy()
        for _ in range(60):
            current, now = _flange(q)
            if mode == "ee_absolute":
                command = np.r_[position, rotation.as_euler("xyz")]
            else:  # a policy sending the remaining base-frame error as xyz + rotation vector
                command = np.r_[position - current, (rotation * now.inv()).as_rotvec()]
            q = q + _step(solver, q, _velocity(command, q, mode))
            assert np.all(q > LO) and np.all(q < HI)
        reached, turned = _flange(q)
        assert np.linalg.norm(reached - position) < 3e-3
        assert (turned * rotation.inv()).magnitude() < 3e-3


def test_joint_position_limits_hold_under_sustained_commands(solver_factory):
    "300 full-scale solves into the workspace boundary along each base direction stay > 0.1 rad inside every limit."
    for command in np.r_[np.eye(6), -np.eye(6)]:
        solver, q = solver_factory(), RESET_Q.copy()
        margin = np.inf
        for _ in range(300):
            delta = _step(solver, q, command)
            assert np.isfinite(delta).all() and np.abs(delta).max() <= RELATIVE_MAX_JOINT_DELTA.max() + 1e-12
            q = q + delta
            margin = min(margin, np.min(np.r_[q - LO, HI - q]))
        assert margin > 0.1, command


def test_unreachable_target_degrades_to_a_bounded_reach(solver_factory):
    "A target 2 m away: every step finite and joint-capped, joints inside their limits, the flange gets closer."
    solver, q = solver_factory(), RESET_Q.copy()
    goal = np.array([2.0, 0.0, 0.5])
    start = np.linalg.norm(_flange(q)[0] - goal)
    for _ in range(200):
        delta = _step(solver, q, _velocity(np.r_[goal, np.pi, 0, 0], q, "ee_absolute"))
        assert np.isfinite(delta).all() and np.abs(delta).max() <= RELATIVE_MAX_JOINT_DELTA.max() + 1e-12
        q = q + delta
        assert np.all(q > LO) and np.all(q < HI)
    assert np.linalg.norm(_flange(q)[0] - goal) < start - 0.2


@pytest.mark.parametrize("q", [
    [0.0, 0.0, 0.0, -0.0698, 0.0, 0.0, 0.0],          # arm straight up: elbow at its limit, wrist aligned
    [0.0, 0.0, 0.0, -0.0698, 0.0, 3.0, 0.0],          # stretched, wrist folded back
    [0.0, -0.6, 0.0, -2.3, 0.0, 0.0, 0.0],            # joint 6 at zero: joints 5 and 7 nearly aligned
])
def test_singular_configurations_return_finite_capped_steps(solver_factory, q):
    q = np.asarray(q)
    for command in np.r_[np.eye(6), -np.eye(6)]:
        delta = _step(solver_factory(), q, command)
        assert np.isfinite(delta).all() and np.abs(delta).max() <= RELATIVE_MAX_JOINT_DELTA.max() + 1e-12


def test_solves_are_deterministic_and_independent_of_the_solvers_history(solver_factory):
    """Two fresh solvers give bit-identical sequences, and a reused solver answers as a fresh one: the
    per-env solver the worker keeps (and drops on reset) carries no state between solves."""
    rng = np.random.default_rng(4)
    commands = rng.uniform(-1.2, 1.2, (20, 6))
    speeds = rng.uniform(-0.3, 0.3, (20, 7))
    runs = []
    for _ in range(2):
        solver, q, rows = solver_factory(), RESET_Q.copy(), []
        for command, qd in zip(commands, speeds):
            rows.append(_step(solver, q, command, qd))
            q = q + rows[-1]
        runs.append(np.array(rows))
    np.testing.assert_array_equal(*runs)
    used = solver_factory()
    for command in commands[:5]:
        _step(used, RESET_Q + 0.1, command)
    np.testing.assert_array_equal(_step(used, RESET_Q, commands[7]), _step(solver_factory(), RESET_Q, commands[7]))


def test_nan_command_is_refused_by_the_native_mapper(solver_factory):
    """Backstop: TaskEnv.step refuses non-finite actions (realm.robots.joints.finite_actions) before any IK; were
    one to reach the native mapper it raises rather than return a NaN joint target."""
    with pytest.raises(ValueError, match="NaN"):
        _step(solver_factory(), RESET_Q, np.full(6, np.nan))


#: The joint state the R3.1 unreachable-target replay (synthetic episode 900005, PhysX and Newton, 05e1ec59) was
#: left in: 5 s at a target 1.2 m out along base x, then 3 s commanded back to the start pose, 248 mm short.
STUCK_Q = np.array([0.0078, 0.6239, -0.0446, -0.3718, 0.0315, 1.0345, 0.773])
SYNTHETIC_Q0 = np.array([0.0, -0.4, 0.0, -2.2, 0.0, 1.85, 0.785])


def test_after_an_unreachable_target_the_arm_stays_pinned_at_the_joint4_keep_out(solver_factory):
    """Inherited DROID behaviour, pinned (A-R38 b): from the stuck state the shipped solver does not return to the
    reachable start pose. The Cartesian solve wants joint 4 to move +0.08 rad towards its upper limit, but joint 4 sits
    at the 0.3 rad keep-out (MIN_DISTANCE_FROM_JOINT_LIMIT), which allows ~0.002 rad that way; with joint 4 held the
    other six joints move the flange < 1 mm per step. So the QP's step is ~0 and the flange stays ~248 mm off for
    360 solves (45 control steps at 8 substep re-solves); a fix would change ee_absolute results and depart from the
    real DROID stack, which runs this solver."""
    from realm.robots.robot_ik.robot_ik_solver import MIN_DISTANCE_FROM_JOINT_LIMIT

    home_position, home_rotation = _flange(SYNTHETIC_Q0)
    home = np.r_[home_position, home_rotation.as_euler("xyz")]
    # the mechanism, from the DH Jacobian at the stuck state: the least-squares step needs joint 4 towards its limit
    p0, r0 = _flange(STUCK_Q)
    jac = np.zeros((6, 7))
    for j in range(7):
        dq = np.zeros(7)
        dq[j] = 1e-6
        p, r = _flange(STUCK_Q + dq)
        jac[:, j] = np.r_[p - p0, (r * r0.inv()).as_rotvec()] / 1e-6
    error = np.r_[home_position - p0, (home_rotation * r0.inv()).as_rotvec()]
    wanted = error * np.r_[[MAX_LIN_DELTA / np.linalg.norm(error[:3])] * 3, [1.0] * 3]
    step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-2 * np.eye(6), wanted)
    assert step[3] > 0.05                                               # joint 4 towards its upper limit
    margin4 = HI[3] - STUCK_Q[3]
    assert abs(margin4 - MIN_DISTANCE_FROM_JOINT_LIMIT) < 0.005          # at the keep-out boundary
    held = np.delete(jac, 3, axis=1)
    rest = held.T @ np.linalg.solve(held @ held.T + 1e-2 * np.eye(6), wanted)
    assert np.linalg.norm((held @ rest)[:3]) < 0.002                     # the other joints cannot do it
    # the shipped solver, kinematically: no recovery
    solver, q = solver_factory(), STUCK_Q.copy()
    for _ in range(360):
        q = q + _step(solver, q, _velocity(home, q, "ee_absolute"))
    assert np.linalg.norm(_flange(q)[0] - home_position) > 0.2
    assert HI[3] - q[3] < MIN_DISTANCE_FROM_JOINT_LIMIT + 0.08


@pytest.mark.parametrize("x, pinned", [(0.75, False), (0.85, True)])
def test_the_first_unreachable_target_straight_ahead_already_pins_the_arm(solver_factory, x, pinned):
    """The bound in Known-Issues (NOTE 116): from DROID's reset pose, a target straight ahead at the reset flange height
    (0.49 m above the base) is reached at 0.75 m; from about 0.80 m it is not, joint 4 ends at the keep-out and the
    reset pose is then missed by ~340 mm (host sweep 0.55-1.35 m: 0.75 m reached, 0.80 m and beyond pinned)."""
    home_position, home_rotation = _flange(RESET_Q)
    euler = home_rotation.as_euler("xyz")
    solver, q = solver_factory(), RESET_Q.copy()
    for target in (np.r_[x, 0.0, home_position[2], euler], np.r_[home_position, euler]):
        for _ in range(360):
            q = q + _step(solver, q, _velocity(target, q, "ee_absolute"))
    missed = np.linalg.norm(_flange(q)[0] - home_position)
    assert (missed > 0.2) == pinned, missed
