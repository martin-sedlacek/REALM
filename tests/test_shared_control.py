"""Shared-engine controllers offline (G1D, YAM, official G1): canonical action -> joint targets for every
profile, the implicit-PD actuator cfg each profile hands Isaac Lab, Newton's finger-actuator edits and slew,
and the finger stroke times.

``articulation_cfg`` runs unchanged against recording stand-ins for the Isaac Lab cfg classes
(tests/fakes/isaaclab_cfg.py); what Isaac Lab then writes into PhysX / MuJoCo-Warp still needs the sim
(wiki/Verification-Protocol.md, "Controller verification (offline)").
"""
from __future__ import annotations

import os
import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.robots import g1_spec as spec
from realm.robots.g1 import ROBOTS as G1_ROBOTS
from realm.robots.g1 import WAIST_EFFORT_LIMIT, WAIST_JOINT, WAIST_KD, WAIST_KP, WAIST_VELOCITY_LIMIT
from realm.robots.joints import ActionDelay, JointLayout
from realm.robots.manipulators import ROBOTS
from realm.robots.unitree_g1 import ROBOTS as UNITREE_ROBOTS
from realm.robots.unitree_g1 import config as unitree_config
from realm.robots.unitree_g1 import measured
from realm.robots.yam import ROBOTS as YAM_ROBOTS
from realm.robots.yam import config as yam_config
from realm.sim.shared_backend import newton_finger_actuators
from realm.sim.step_rules import slew_rate
from tests.fakes import isaaclab_cfg as _fake_isaaclab

#: The stock-gripper profiles (the swappable grippers are parked; tests/test_grippers.py covers their mapping).
STOCK = [*G1_ROBOTS, *YAM_ROBOTS.keys() - {k for k in YAM_ROBOTS if k.endswith(("_specialist", "_yubi"))},
         *UNITREE_ROBOTS]
#: YAM gain sets as ported from add-yam afd736a / ABC 6bc6586 (realm/config/robots/yam/profiles.yaml).
YAM_GAINS = {"base": ([40, 40, 40, 10, 10, 10], [2.5, 2.5, 2.5, 1, 1, 1], [100, 10]),
             "high_pd": ([800, 800, 800, 800, 30, 30], [50, 50, 50, 50, 5, 5], [2000, 100]),
             "abc_aligned": ([160] * 6, [20] * 6, [2000, 100])}
YAM_PROFILE_GAINS = {"YAM": "high_pd", "YAM_base_pd_control": "base", "YAM_crank_bimanual_aligned_pd_control": "abc_aligned",
                     "YAM_default_bimanual_aligned_pd_control": "abc_aligned"}
#: Documented finger closing times (wiki/Robots.md): Dex1 about 0.2 s, YAM 0.3 s.
STROKE_S = {"g1": (0.15, 0.25), "yam": (0.25, 0.35), "unitree": (0.15, 0.25)}


def _robot(key, **knobs):
    return ROBOTS[key](knobs=BimanualKnobs(**knobs))   # defaults, independent of the caller's BIMAN_* environment


@pytest.fixture
def isaaclab(simulator):
    return _fake_isaaclab.install(simulator)


def _simulator_joint_names(robot, rng):
    "Every joint the layout drives plus unrelated ones, in a shuffled (simulator-like) order."
    names = [*robot.canonical_joint_names(), "unrelated_a", "unrelated_b"]
    if getattr(robot, "model", None) == "g1d" and WAIST_JOINT not in names:
        names.append(WAIST_JOINT)
    return [names[i] for i in rng.permutation(len(names))]


def _group_of(cfg, joint):
    groups = [name for name, group in cfg.actuators.items()
              if any(re.fullmatch(expr, joint) for expr in group.joint_names_expr)]
    assert len(groups) == 1, (joint, groups)
    return cfg.actuators[groups[0]]


def _value(group, field, joint):
    value = getattr(group, field)
    return value[joint] if isinstance(value, dict) else value


# ---- canonical action -> joint targets, and back -------------------------------------------------------


@pytest.mark.parametrize("key", STOCK)
def test_actions_land_on_named_joints_in_any_simulator_order(key):
    robot = _robot(key)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    names = _simulator_joint_names(robot, rng)
    layout = JointLayout(robot, names)
    actions = rng.uniform(-2, 2, (5, robot.action_dim))
    actions[:, list(robot.gripper_indices)] = rng.uniform(0, 1, (5, len(robot.sides)))
    targets = layout.targets(actions)
    by_name = [dict(zip((names[i] for i in layout.target_ids), row)) for row in targets]
    for row, action in zip(by_name, actions):
        for k, side in enumerate(robot.sides):
            start = robot.gripper_indices[k] - len(robot.arm_joints[side])
            assert [row[j] for j in robot.arm_joints[side]] == list(action[start:robot.gripper_indices[k]])
        if robot.waist:
            assert row[WAIST_JOINT] == action[-1]
    driven = {names[i] for i in layout.target_ids}
    assert "unrelated_a" not in driven and (WAIST_JOINT in driven) == robot.waist
    # Left first: the left arm's columns precede the right arm's, and grippers close each side's block.
    if len(robot.sides) == 2:
        assert robot.gripper_indices[0] < robot.gripper_indices[1] == robot.action_dim - 1 - int(robot.waist)
    # Rows are independent: one env's action never reaches another's targets.
    np.testing.assert_array_equal(layout.targets(actions[2:3]), targets[2:3])
    # A NaN gripper opening is refused, never clipped into a NaN finger target.
    actions[3, robot.gripper_indices[0]] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        layout.targets(actions)


@pytest.mark.parametrize("key", STOCK)
def test_gripper_opening_maps_to_finger_targets_at_both_extremes(key):
    robot = _robot(key)
    names = _simulator_joint_names(robot, np.random.default_rng(0))
    layout = JointLayout(robot, names)
    action = np.tile(robot.start_canonical(), (5, 1))
    action[:, list(robot.gripper_indices)] = np.array([1.0, 0.0, 0.5, 1.7, -0.4])[:, None]
    targets = layout.targets(action)
    columns = {names[i]: k for k, i in enumerate(layout.target_ids)}
    overdrive = robot.finger_overdrive
    for side in robot.sides:
        for joint, opened, closed in zip(robot.finger_joints[side], robot.finger_open_positions[side],
                                         robot.finger_closed_positions[side]):
            values = targets[:, columns[joint]]
            assert values[0] == pytest.approx(opened, abs=1e-12)                    # 1: open
            assert values[1] == pytest.approx(closed - overdrive, abs=1e-12)        # 0: closed, squeezing
            assert values[2] == pytest.approx((opened + closed) / 2 - overdrive / 2, abs=1e-12)
            assert values[3] == values[0] and values[4] == values[1]                # out of range: clipped
    # State readout: the first finger's position as an opening in [0, 1] (1 = open), float32.
    positions = np.zeros((5, len(names)))
    positions[:, layout.target_ids] = targets
    state = layout.state(positions)
    assert state.dtype == np.float32
    np.testing.assert_allclose(state[:, list(robot.gripper_indices)],
                               np.repeat([[1.0], [0.0], [0.5 - overdrive / 2 / layout.state_range[0]], [1.0], [0.0]],
                                         len(robot.sides), axis=1), atol=1e-6)
    arms = [i for i in range(robot.action_dim) if i not in robot.gripper_indices]
    np.testing.assert_allclose(state[:, arms], action[:, arms], atol=1e-6)


def test_finger_directions_follow_each_asset():
    "Which way is open: YAMLab both fingers negative, crank mirrored, Dex1 positive, official Dex1 to the lower limit."
    assert _robot("YAM").finger_open_positions["left"] == (-0.0475, -0.0475)
    assert _robot("YAM_crank_bimanual_aligned_pd_control").finger_open_positions["left"] == (0.0475, -0.0475)
    assert _robot("YAM").finger_closed_positions["left"] == (0.0, 0.0)
    g1d = _robot("G1D")
    assert g1d.finger_open_positions["left"] == (spec.G1_FINGER_QPOS_AT_GRIPPER_1,) * 2
    assert g1d.finger_closed_positions["left"] == (spec.FINGER_CLOSED_QPOS,) * 2 and g1d.finger_overdrive == 0.005
    assert _robot("G1D_g1dsort").finger_open_positions["right"] == (spec.G1D_FINGER_QPOS_AT_GRIPPER_1,) * 2
    official = _robot("G1_unitree")
    for side in official.sides:
        for joint, opened, closed in zip(official.finger_joints[side], official.finger_open_positions[side],
                                         official.finger_closed_positions[side]):
            assert (opened, closed) == tuple(measured()["finger_limits"][joint]) and opened < closed


@pytest.mark.parametrize("key", [k for k in STOCK if k.startswith("G1")])
def test_g1_command_delay_is_identity_without_a_fitted_delay(key):
    robot = _robot(key)
    assert robot.command_delay_frames == 0.0
    delay = ActionDelay(robot.command_delay_frames, np.tile(robot.start_canonical(), (2, 1)))
    action = np.ones((2, robot.action_dim))
    assert delay.apply(action) is action


# ---- implicit PD actuator cfg --------------------------------------------------------------------------


@pytest.mark.parametrize("key", list(G1_ROBOTS))
def test_g1_rig_actuators_carry_the_profile_gains_and_identified_dynamics(isaaclab, key):
    robot = _robot(key)
    cfg = robot.articulation_cfg()
    dyn = spec.fitted_dynamics(robot.model, robot.knobs.arm_dynamics)
    arms = cfg.actuators["arms"]
    for side in robot.sides:
        for i, joint in enumerate(robot.arm_joints[side]):
            assert _group_of(cfg, joint) is arms
            assert (arms.stiffness[joint], arms.damping[joint]) == (spec.ARM_KP[i], spec.ARM_KD[i])
            assert arms.armature[joint] == dyn["arm_armature"][i] and arms.friction[joint] == dyn["arm_friction"][i]
            if robot.model == "g1d":   # Chiral's identified Coulomb + viscous friction on every arm joint
                assert arms.dynamic_friction[joint] == spec.G1D_SYSID["friction"][i]
                assert arms.viscous_friction[joint] == spec.G1D_SYSID["viscous"][i]
                assert arms.armature[joint] == spec.G1D_SYSID["armature"][i]
            else:
                assert not hasattr(arms, "viscous_friction") and arms.friction[joint] == 0.0
    fingers = cfg.actuators["fingers"]
    assert fingers.joint_names_expr == [robot.finger_joints[s][0] for s in robot.sides]      # leaders
    assert (fingers.stiffness, fingers.damping) == (spec.DEX1_FINGER_KP, spec.DEX1_FINGER_KD) == (9400.0, 94.0)
    assert fingers.joint_effort_limit == robot.knobs.finger_effort == 40.0
    assert fingers.joint_velocity_limit == spec.DEX1_FINGER_MAX_VELOCITY
    followers = cfg.actuators["finger_followers"]
    assert followers.joint_names_expr == [robot.finger_joints[s][1] for s in robot.sides]
    assert followers.stiffness == followers.damping == 0.0                 # moved by the mimic joint only
    if robot.model == "g1d":
        waist = cfg.actuators["waist"]
        assert (waist.joint_names_expr, waist.stiffness, waist.damping) == ([WAIST_JOINT], WAIST_KP, WAIST_KD)
        assert (waist.joint_effort_limit, waist.joint_velocity_limit) == (WAIST_EFFORT_LIMIT, WAIST_VELOCITY_LIMIT)
        assert cfg.init_state.joint_pos[WAIST_JOINT] == 0.0
    else:
        assert "waist" not in cfg.actuators
    # Every joint a policy drives has one actuator; the reset state is the start action's targets.
    for joint in robot.canonical_joint_names():
        _group_of(cfg, joint)
    targets = robot.canonical_to_joint_targets(robot.start_canonical())
    assert {j: cfg.init_state.joint_pos[j] for j in targets} == targets and cfg.init_state.joint_vel == {".*": 0.0}
    assert cfg.spawn.rigid_props.disable_gravity is True and cfg.spawn.articulation_props.fix_root_link is True
    assert cfg.spawn.articulation_props.enabled_self_collisions is False


def test_g1_without_finger_mimic_drives_both_fingers(isaaclab):
    cfg = _robot("G1D", finger_mimic=False).articulation_cfg()
    assert "finger_followers" not in cfg.actuators
    assert cfg.actuators["fingers"].joint_names_expr == [j for s in spec.SIDES for j in spec.finger_joint_names(s)]


def test_yam_joint3_takes_the_real_arms_range():
    "V5: i2rt yam.xml joint3 range [0, 3.14159] rad, authored at spawn on every side (the YAM USDs have [0, 3.665])."
    assert _robot("YAM").joint_limits == {"joint3": (0.0, 3.14159)}
    for key in ("YAM_crank_bimanual_aligned_pd_control", "YAM_default_bimanual_aligned_pd_control"):
        assert _robot(key).joint_limits == {"left_joint3": (0.0, 3.14159), "right_joint3": (0.0, 3.14159)}


@pytest.mark.parametrize("key", YAM_PROFILE_GAINS)
def test_yam_actuators_carry_the_profile_gain_set(isaaclab, key):
    robot = _robot(key)
    assert robot.profile["gains"] == YAM_PROFILE_GAINS[key]
    kp, kd, (finger_kp, finger_kd) = YAM_GAINS[YAM_PROFILE_GAINS[key]]
    assert yam_config()["gains"][YAM_PROFILE_GAINS[key]] == dict(kp=kp, kd=kd, fingers=[finger_kp, finger_kd])
    cfg = robot.articulation_cfg()
    arms, wrists, fingers = cfg.actuators["arms"], cfg.actuators["arms_engine_velocity"], cfg.actuators["fingers"]
    effort = [28, 28, 28, 7, 7, 7]                 # V5: DM4310 peak 7 N m at joints 4-6
    velocity = [5.4, 5.4, 5.4, None, None, None]   # DM4340 no-load at 24 V; DM4310: no source, engine default
    for side in robot.sides:
        for i, joint in enumerate(robot.arm_joints[side]):
            # a joint without a velocity source sits in a group that passes no velocity limit (a partial dict
            # would give it 0 rad/s)
            group = arms if velocity[i] is not None else wrists
            assert _group_of(cfg, joint) is group
            assert (group.stiffness[joint], group.damping[joint], group.joint_effort_limit[joint]) == (kp[i], kd[i], effort[i])
            assert (getattr(group, "joint_velocity_limit", None) or {}).get(joint) == velocity[i]
        for joint in robot.finger_joints[side]:
            assert _group_of(cfg, joint) is fingers
    assert (fingers.stiffness, fingers.damping) == (finger_kp, finger_kd)
    assert (fingers.joint_effort_limit, fingers.joint_velocity_limit) == (50, 0.16)   # V3: i2rt limit_gripper_force
    assert cfg.init_state.joint_pos == robot.canonical_to_joint_targets(robot.start_canonical())
    assert cfg.init_state.pos == tuple(robot.setting("mount_position"))
    assert cfg.spawn.rigid_props.disable_gravity is True
    assert cfg.spawn.articulation_props.enabled_self_collisions == (len(robot.sides) == 2)


@pytest.mark.parametrize("key", list(UNITREE_ROBOTS))
def test_official_g1_actuators_are_upstreams(isaaclab, key):
    robot = _robot(key)
    cfg, upstream = robot.articulation_cfg(), unitree_config()
    arms = cfg.actuators["arms"]
    for side in robot.sides:
        for i, joint in enumerate(robot.arm_joints[side]):
            assert _group_of(cfg, joint) is arms
            assert (arms.stiffness[joint], arms.damping[joint]) == (upstream["arm_kp"][i], upstream["arm_kd"][i])
        for joint in robot.finger_joints[side]:
            assert _group_of(cfg, joint) is cfg.actuators["hands"]
    hands = cfg.actuators["hands"]
    assert (hands.stiffness, hands.damping, hands.joint_velocity_limit) == (800, 3, upstream["hand_velocity"])
    waist = cfg.actuators["waist"]
    assert (waist.stiffness, waist.damping) == (upstream["waist_kp"], upstream["waist_kd"])
    assert cfg.actuators["legs"].stiffness is None and cfg.actuators["feet"].stiffness is None   # USD values
    assert cfg.spawn.rigid_props.disable_gravity is False and cfg.soft_joint_pos_limit_factor == upstream["soft_limits"]
    for joint in measured()["joints"]:
        _group_of(cfg, joint)


# ---- Newton: finger actuators and target slew ---------------------------------------------------------


def _finger_groups():
    return {"fingers": SimpleNamespace(joint_names_expr=["l1", "r1"], damping=94.0),
            "finger_followers": SimpleNamespace(joint_names_expr=["l2", "r2"], damping=0.0)}


def test_newton_keeps_mimic_followers_by_default_and_drives_them_on_request():
    knobs = BimanualKnobs()
    groups = _finger_groups()
    assert newton_finger_actuators(groups, "g1", knobs) is True
    assert set(groups) == {"fingers", "finger_followers"} and groups["fingers"].damping == 94.0
    for changed in (dict(newton_driven_followers=True), dict(newton_finger_mimic=False)):
        groups = _finger_groups()
        assert newton_finger_actuators(groups, "g1", BimanualKnobs(**changed)) is True
        assert set(groups) == {"fingers"} and groups["fingers"].joint_names_expr == ["l1", "r1", "l2", "r2"]
    groups = _finger_groups()
    newton_finger_actuators(groups, "g1", BimanualKnobs(newton_finger_kd=300.0))
    assert groups["fingers"].damping == 300.0
    yam = {"fingers": SimpleNamespace(joint_names_expr=["a", "b"], damping=100)}
    assert newton_finger_actuators(yam, "yam", BimanualKnobs(newton_finger_kd=300.0)) is False
    assert yam["fingers"].damping == 100 and yam["fingers"].joint_names_expr == ["a", "b"]


@pytest.mark.parametrize("key", STOCK)
def test_finger_stroke_takes_the_documented_time_on_both_engines(isaaclab, key):
    """PhysX caps the finger speed at the actuator's velocity limit; Newton slews the target by limit / physics_hz
    per substep (decisions.slew_rate). Either way open -> closed takes stroke / limit, the documented time."""
    robot = _robot(key)
    cfg = robot.articulation_cfg()
    side = robot.sides[0]
    joint = robot.finger_joints[side][0]
    limit = _value(_group_of(cfg, joint), "joint_velocity_limit", joint)
    stroke = abs(robot.finger_open_positions[side][0] - robot.finger_closed_positions[side][0])
    low, high = STROKE_S[robot.family]
    assert low <= stroke / limit <= high, stroke / limit
    rate = slew_rate(np.array([limit, 0.0]), robot.physics_hz)
    assert rate[1] == np.inf                                        # an unlimited joint is not slewed
    goal, cmd, substeps = robot.finger_closed_positions[side][0], robot.finger_open_positions[side][0], 0
    while cmd != goal:
        cmd = float(np.clip(goal, cmd - rate[0], cmd + rate[0]))
        substeps += 1
    assert substeps == int(np.ceil(stroke / rate[0] - 1e-9))
    assert abs(substeps / robot.physics_hz - stroke / limit) <= 1 / robot.physics_hz


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_actions_are_refused_on_every_robot(bad):
    """Maintainer decision 2026-11-16: a NaN / inf action is an error on every robot, never a target."""
    from realm.robots.joints import finite_actions

    good = np.zeros((3, 8))
    np.testing.assert_array_equal(finite_actions(good), good)
    for column in (0, 6, 7):            # an arm joint / EE coordinate and the gripper column
        actions = good.copy()
        actions[1, column] = bad
        with pytest.raises(ValueError, match=r"row\(s\) \[1\]"):
            finite_actions(actions)


# ---- the plugin contract ------------------------------------------------------------------------------


#: Optional members the engine reads, with the type each must have on every robot.
OPTIONAL_MEMBERS = dict(waist=bool, finger_overdrive=float, command_delay_frames=float, held_joint_positions=dict,
                        camera_streams=dict, image_sizes=dict, camera_outside=dict, camera_photometry=dict)


@pytest.mark.parametrize("key", sorted(ROBOTS))
def test_every_robot_provides_the_full_contract(key):
    from realm.robots.manipulator import REQUIRED_MEMBERS, REQUIRED_METHODS, SharedSuiteRobot

    robot = _robot(key)
    for name in REQUIRED_MEMBERS:
        assert getattr(robot, name) is not None, name
    for name in REQUIRED_METHODS:
        assert getattr(type(robot), name) is not getattr(SharedSuiteRobot, name), name
    for name, kind in OPTIONAL_MEMBERS.items():
        assert isinstance(getattr(robot, name), kind), name
    assert robot.gripper is None or robot.gripper.name in robot.key
    assert robot.newton_substeps is None or robot.newton_substeps > 0
    assert not robot.waist or robot.waist_joint in robot.canonical_joint_names()
    assert len(robot.start_canonical()) == robot.action_dim
    assert len(robot.planning_hand_positions()) > 0
    assert np.asarray(robot.torso_in_base()).shape == (4, 4)
    assert np.isfinite(robot.table_z_in_torso())
    assert set(robot.camera_specs()) >= {"head_left"}
    assert len(robot.canonical_joint_names()) == len(set(robot.canonical_joint_names()))


def test_a_robot_missing_part_of_the_contract_fails_at_construction():
    from dataclasses import dataclass

    from realm.robots.manipulator import SharedSuiteRobot

    @dataclass
    class Partial(SharedSuiteRobot):
        key: str = "partial"
        family = "partial"

        def start_canonical(self):
            return np.zeros(2)

    with pytest.raises(NotImplementedError, match="name, model, sides") as error:
        Partial()
    assert "start_canonical" not in str(error.value) and "camera_specs" in str(error.value)


@pytest.mark.parametrize("key", sorted(ROBOTS))
def test_knobs_are_passed_in_and_default_to_the_environment(monkeypatch, key):
    for name in [name for name in os.environ if name.startswith("BIMAN_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("BIMAN_TORSO_PITCH", "0.25")
    assert ROBOTS[key]().knobs == BimanualKnobs(torso_pitch=0.25)
    knobs = BimanualKnobs(cam_crop=True)
    assert ROBOTS[key](knobs=knobs).knobs is knobs


def test_gripper_physics_rate_is_a_function_of_the_engine_family():
    from realm.config.engine import EngineSettings

    settings = EngineSettings()
    for key in ("YAM_crank_bimanual_specialist", "G1D_yubi"):
        robot = ROBOTS[key](knobs=BimanualKnobs())
        assert robot.gripper_physics_hz(120, "physx", settings) == 480
        assert robot.gripper_physics_hz(120, "newton", settings) == 120
        assert robot.gripper_physics_hz(120, "physx", EngineSettings(gripper_physx_hz=240)) == 240
    for key in ("YAM_crank_bimanual_aligned_pd_control", "G1D", "G1_unitree"):
        assert ROBOTS[key](knobs=BimanualKnobs()).gripper_physics_hz(120, "physx", settings) == 120
