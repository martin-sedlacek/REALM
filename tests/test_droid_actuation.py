"""DROID joint/torque level offline: the impedance law's physical properties, the actuator cfg each engine
gets from the definitions, and the Robotiq gripper command -> finger target path (PhysX drive, Newton slew)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.robots.definition import load_definition
from realm.robots.droid_control import EFFORT_LIMIT, KQ, KQD, KX, KXD, impedance_effort
from realm.robots import robot_cfg
from realm.robots.robot_cfg import actuator_kwargs, physics_actuators

GAINS = [np.asarray(v, float) for v in (KQ, KQD, KX, KXD, EFFORT_LIMIT)]
DEFINITIONS = ("droid",)
ENGINES = ("physx", "newton")
#: Recorded DROID episodes open/close the Robotiq in 0.4-0.8 s (droid.yaml gripper_drive.velocity_limit).
DROID_GRIPPER_STROKE_S = (0.4, 0.8)


def _case(rng, n=64, scale=0.05):
    q, qd, target = rng.normal(0, scale, (3, n, 7))
    jacobian = rng.normal(0, 0.3, (n, 6, 7))
    return q, qd, target, jacobian


def test_impedance_gains_are_the_original_droid_values():
    "Pinned so a change to the reference law is a deliberate, reviewed edit (DROID / REALM 1.x controller)."
    assert KQ == (40, 30, 50, 35, 35, 25, 10) and KQD == (4, 6, 5, 5, 3, 2, 1)
    assert KX == (400, 400, 400, 15, 15, 15) and KXD == (37, 37, 37, 2, 2, 2)


def test_impedance_is_a_symmetric_positive_definite_spring_and_a_dissipative_damper():
    rng = np.random.default_rng(31)
    q, qd, target, jacobian = _case(rng, scale=0.005)
    error = target - q
    spring = impedance_effort(q, np.zeros_like(qd), target, jacobian, *GAINS)
    damper = impedance_effort(q, qd, q, jacobian, *GAINS)
    assert np.all(np.abs(spring) < GAINS[-1]) and np.all(np.abs(damper) < GAINS[-1])   # nothing clipped
    assert np.all(np.sum(error * spring, axis=1) > 0)       # the effort does positive work toward the target
    assert np.all(np.sum(qd * damper, axis=1) < 0)          # and removes energy from any motion
    # Stiffness Kq + J^T Kx J and damping Kqd + J^T Kxd J, recovered column by column, are symmetric PD.
    for jac in jacobian[:4]:
        for gains, index in ((GAINS[0], 0), (GAINS[1], 1)):
            columns = []
            for k in range(7):
                unit = 1e-3 * np.eye(7)[k][None]                      # small enough never to saturate
                if index == 0:
                    column = impedance_effort(np.zeros((1, 7)), np.zeros((1, 7)), unit, jac[None], *GAINS)[0]
                else:
                    column = -impedance_effort(np.zeros((1, 7)), unit, np.zeros((1, 7)), jac[None], *GAINS)[0]
                assert np.all(np.abs(column) < GAINS[-1])
                columns.append(column / 1e-3)
            matrix = np.array(columns).T
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-9)
            assert np.linalg.eigvalsh(matrix).min() >= gains.min() - 1e-9
    # Superposition: spring + damper = the combined effort while nothing saturates.
    np.testing.assert_allclose(impedance_effort(q, qd, target, jacobian, *GAINS), spring + damper, atol=1e-12)


def test_impedance_at_rest_on_target_passes_the_compensation_and_without_jacobian_is_per_joint_pd():
    rng = np.random.default_rng(4)
    q, qd, target, jacobian = _case(rng)
    compensation = rng.normal(0, 30, q.shape)
    np.testing.assert_array_equal(impedance_effort(q, qd * 0, q, jacobian, *GAINS, compensation),
                                  np.clip(compensation, -GAINS[-1], GAINS[-1]))
    no_task = impedance_effort(q, qd, target, jacobian * 0, *GAINS)
    np.testing.assert_allclose(no_task, GAINS[0] * (target - q) - GAINS[1] * qd, atol=1e-12)


def test_impedance_saturates_exactly_at_each_joints_effort_limit():
    far = np.array([[3, -3, 3, -3, 3, -3, 3.0]])
    effort = impedance_effort(np.zeros((1, 7)), np.zeros((1, 7)), far, np.zeros((1, 6, 7)), *GAINS)
    np.testing.assert_array_equal(effort, np.sign(far) * GAINS[-1])
    fast = impedance_effort(np.zeros((1, 7)), -far * 50, np.zeros((1, 7)), np.zeros((1, 6, 7)), *GAINS)
    np.testing.assert_array_equal(fast, np.sign(far) * GAINS[-1])


#: The arm14 fit (realm/robots/definitions/droid.yaml); DROID_v15pre restores PRE_FIT_ARMATURE with no viscous friction.
FITTED_ARMATURE = {"panda_shoulder": {"panda_joint1": 0.124985, "panda_joint2": 0.427417, "panda_joint3": 0.079746,
                                      "panda_joint4": 0.143959},
                   "panda_forearm": {"panda_joint5": 0.060768, "panda_joint6": 0.045453, "panda_joint7": 0.057956}}
FITTED_VISCOUS = {"panda_shoulder": {"panda_joint1": 4.15549, "panda_joint2": 2.16979, "panda_joint3": 3.53731,
                                     "panda_joint4": 4.9885},
                  "panda_forearm": {"panda_joint5": 3.87466, "panda_joint6": 1.38898, "panda_joint7": 1.12539}}
PRE_FIT_ARMATURE = {"panda_shoulder": {"panda_joint1": 0.25, "panda_joint2": 0.5, "panda_joint3": 0.25, "panda_joint4": 0.5},
                    "panda_forearm": {"panda_joint5": 0.25, "panda_joint6": 0.15, "panda_joint7": 0.03}}


@pytest.mark.parametrize("engine", ENGINES)
def test_droid_v15pre_restores_the_pre_fit_arm(engine):
    "``--robot DROID_v15pre``: the arm as before the 1.5.0 sys-id (armature, no viscous friction), nothing else changed."
    from realm.robots.definition import resolve_robot

    settings, definition = resolve_robot("DROID_v15pre")
    groups = physics_actuators(definition, engine, settings.actuator_overrides)
    default = physics_actuators(definition, engine)
    for group, armature in PRE_FIT_ARMATURE.items():
        kwargs = actuator_kwargs(groups[group])
        assert kwargs["armature"] == armature
        assert set(kwargs["viscous_friction"].values()) == {0.0}
        fitted = actuator_kwargs(default[group])
        assert {k: v for k, v in kwargs.items() if k not in ("armature", "viscous_friction")} == \
            {k: v for k, v in fitted.items() if k not in ("armature", "viscous_friction")}
    assert settings.link_mass_scale == {} and settings.control == "joint"


@pytest.mark.parametrize("name", DEFINITIONS)
@pytest.mark.parametrize("engine", ENGINES)
def test_both_engines_get_zero_implicit_arm_pd_and_the_definitions_gripper_drive(name, engine):
    "The impedance effort is the only arm drive on either engine; the Robotiq keeps the definition's drive."
    definition = load_definition(name)
    groups = physics_actuators(definition, engine)
    for group in ("panda_shoulder", "panda_forearm"):
        kwargs = actuator_kwargs(groups[group])
        assert kwargs["stiffness"] == 0.0 and kwargs["damping"] == 0.0 and kwargs["friction"] == 0.0
    shoulder, forearm = (actuator_kwargs(groups[g]) for g in ("panda_shoulder", "panda_forearm"))
    assert (shoulder["joint_effort_limit"], forearm["joint_effort_limit"]) == (87.0, 12.0)
    assert (shoulder["joint_velocity_limit"], forearm["joint_velocity_limit"]) == (2.175, 2.61)
    # The arm's passive dynamics, fitted to real DROID 1.0.1 replays since 1.5.0 (tooling/robots/arm_replay/sysid.py,
    # stage arm14), one set for both engines; panda_joint7 stays above the 0.03 chatter floor.
    assert forearm["armature"] == FITTED_ARMATURE["panda_forearm"]
    assert shoulder["armature"] == FITTED_ARMATURE["panda_shoulder"]
    assert forearm["viscous_friction"] == FITTED_VISCOUS["panda_forearm"]
    assert shoulder["viscous_friction"] == FITTED_VISCOUS["panda_shoulder"]
    assert forearm["armature"]["panda_joint7"] >= 0.03
    drive = actuator_kwargs(groups["gripper_drive"])
    assert drive == dict(joint_names_expr=["finger_joint"], stiffness=17.0, damping=0.02, joint_effort_limit=4.0,
                         joint_velocity_limit=1.6)
    passive = actuator_kwargs(groups["gripper_passive"])
    assert passive["stiffness"] == passive["damping"] == 0.0


def test_actuator_overrides_layer_engine_first_then_the_robot_spec():
    definition = load_definition("droid")
    groups = physics_actuators(definition, "physx", {"panda_forearm": {"damping": 1.5},
                                                     "gripper_drive": {"effort_limit": 9.0}})
    assert groups["panda_forearm"].armature["panda_joint7"] == 0.057956 and groups["panda_forearm"].damping == 1.5
    assert groups["gripper_drive"].effort_limit == 9.0
    spec = physics_actuators(definition, "newton", {"panda_forearm": {"armature": {"panda_joint7": 0.5}}})
    assert spec["panda_forearm"].armature == {"panda_joint7": 0.5}
    assert definition.actuators["panda_forearm"].armature["panda_joint7"] == 0.057956    # the definition is not written
    # Optional fields reach the cfg only when set, under Isaac Lab's names.
    bare = actuator_kwargs(SimpleNamespace(joints=["j"], stiffness=1.0, damping=None, effort_limit=None,
                                           velocity_limit=2.0, armature=None, friction=0.0, viscous_friction=None))
    assert bare == dict(joint_names_expr=["j"], stiffness=1.0, damping=None, joint_velocity_limit=2.0, friction=0.0)


def test_physx_solver_iterations_state_what_the_gpu_solver_runs():
    """The GPU solver runs the scene maximum, the objects' 16/1: the former 8/0 measured bit-identical to 16/1
    in every probe cell (acd06d5). A change here is a PhysX + Kit re-baseline (32/1 moves hold/sweep)."""
    assert (robot_cfg.PHYSX_POSITION_ITERATIONS, robot_cfg.PHYSX_VELOCITY_ITERATIONS) == (16, 1)


@pytest.mark.parametrize("name", DEFINITIONS)
def test_gripper_command_maps_plus_one_open_and_anything_else_closed(name):
    definition = load_definition(name)
    assert (definition.gripper_open, definition.gripper_closed) == (0.0, 0.7853982)
    targets = [definition.gripper_target(c) for c in (1.0, 0.3, 1e-9, 0.0, -1e-9, -1.0)]
    assert targets == [0.0] * 3 + [0.7853982] * 3
    # State: closure in [0, 1], 0 open, clipped beyond the stroke.
    stroke = definition.gripper_closed - definition.gripper_open
    readings = [definition.gripper_fraction(q) for q in (-0.1, 0.0, 0.5 * stroke, stroke, 1.0)]
    np.testing.assert_allclose(readings, [0.0, 0.0, 0.5, 1.0, 1.0])
    assert definition.gripper_fraction(definition.gripper_target(1)) == 0.0
    assert definition.gripper_fraction(definition.gripper_target(-1)) == 1.0
    assert definition.gripper_joint_pos_dict[definition.gripper_joint] == definition.gripper_open


def slew_reference(goal, cmd, rate):
    "NumPy reference of realm.sim.arrays.slew_step: move toward the goal by at most ``rate``."
    return np.clip(goal, cmd - rate, cmd + rate)


@pytest.mark.parametrize("physics_hz", [120, 240])
def test_robotiq_strokes_in_the_recorded_time_on_both_engines(physics_hz):
    """PhysX enforces the 1.6 rad/s drive limit itself; Newton slews the target by limit * dt per substep
    (RealmEnv.step). Both cross the 0.785 rad stroke in 0.49 s, inside the recordings' 0.4-0.8 s."""
    definition = load_definition("droid")
    limit = physics_actuators(definition, "newton")["gripper_drive"].velocity_limit
    stroke = definition.gripper_closed - definition.gripper_open
    assert DROID_GRIPPER_STROKE_S[0] <= stroke / limit <= DROID_GRIPPER_STROKE_S[1]
    rate, cmd, substeps = limit / physics_hz, np.array([definition.gripper_target(1)]), 0
    goal = np.array([definition.gripper_target(-1)])
    while cmd[0] != goal[0]:
        nxt = slew_reference(goal, cmd, rate)
        assert 0 < nxt[0] - cmd[0] <= rate + 1e-15
        cmd, substeps = nxt, substeps + 1
    assert substeps == int(np.ceil(stroke / rate))
    assert DROID_GRIPPER_STROKE_S[0] <= substeps / physics_hz <= DROID_GRIPPER_STROKE_S[1]


def test_slew_step_is_the_numpy_reference():
    torch = pytest.importorskip("torch")
    from realm.sim.arrays import slew_step

    rng = np.random.default_rng(6)
    goal, cmd = rng.normal(0, 1, (2, 16, 5))
    rate = np.abs(rng.normal(0, 0.1, 5))
    rate[0] = np.inf                                   # a joint without a velocity limit (slew_rate) jumps
    actual = slew_step(torch.tensor(goal), torch.tensor(cmd), torch.tensor(rate)).numpy()
    np.testing.assert_array_equal(actual, slew_reference(goal, cmd, rate))
    np.testing.assert_array_equal(actual[:, 0], goal[:, 0])


def test_gripper_target_writes_the_gripper_joint_only():
    from realm.environments.env_logic import set_gripper_target as _set_gripper_target

    writes = []
    robot = SimpleNamespace(set_joint_position_target_index=lambda **kw: writes.append(kw))
    target = np.array([[0.4], [0.1]])
    _set_gripper_target(SimpleNamespace(robot=robot, gripper_joint_id=6), target)
    assert len(writes) == 1 and writes[0]["joint_ids"] == [6] and writes[0]["target"] is target
