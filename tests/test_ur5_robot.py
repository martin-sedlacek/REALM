"""Host-safe tests for the UR5e + Robotiq 2F-85 robot definition, planning, and 6-DoF joint control."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.environments.availability import require_droid_plan_execution
from realm.environments.planner import PlanRequest, build_plan
from realm.robots.definition import load_definition, load_robot_settings
from realm.robots.droid_franka import DroidFranka
from realm.robots.robot_cfg import actuator_kwargs, initial_joint_pos, physics_actuators
from realm.run.eval import SUPPORTED_TASKS


def test_ur5_definition_and_settings_load_cleanly():
    settings = load_robot_settings("RH20T")
    defn = load_definition(settings.definition)

    assert settings.name == "RH20T"
    assert settings.control == "joint"
    assert defn.name == "RH20T"
    assert defn.control_hz == 10.0
    assert defn.num_arm_joints == 6
    from realm.sim.presets import resolve_preset
    rh20t_preset = resolve_preset("physx").with_control_hz(defn.control_hz)
    assert rh20t_preset.decimation == 12
    assert rh20t_preset.control_dt == pytest.approx(0.1)
    assert load_definition("droid").control_hz == 15.0
    assert defn.ee_link == "wrist_3_link"
    assert defn.variants == {"Gripper": "Robotiq_2f_85"}
    assert defn.usd_path == "${ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur5e/ur5e.usd"
    assert defn.gripper_joint == "finger_joint"

    assert settings.actuator_overrides == {}
    acts = physics_actuators(defn, "physx", settings.actuator_overrides)
    shoulder = actuator_kwargs(acts["ur5_shoulder"])
    wrist = actuator_kwargs(acts["ur5_wrist"])
    assert shoulder["armature"]["elbow_joint"] == pytest.approx(0.307723)
    assert shoulder["stiffness"]["shoulder_lift_joint"] == pytest.approx(4995.09806)
    assert wrist["damping"]["wrist_1_joint"] == pytest.approx(321.12609)
    assert wrist["viscous_friction"]["wrist_3_joint"] == pytest.approx(4.658032)
    assert wrist["joint_effort_limit"] == 28.0
    init_q = initial_joint_pos(defn, None)
    assert len(defn.arm_joints) == 6
    assert all(j in init_q for j in defn.arm_joints)
    assert init_q[defn.gripper_joint] == defn.gripper_open


def test_ur5_gripper_properties_match_droid_exactly():
    ur5 = load_definition("ur5")
    droid = load_definition("droid")

    assert ur5.finger_links == droid.finger_links
    assert ur5.finger_offsets == droid.finger_offsets
    assert ur5.gripper_joint == droid.gripper_joint
    assert ur5.gripper_open == droid.gripper_open
    assert ur5.gripper_closed == droid.gripper_closed
    assert ur5.gripper_passive_joints == droid.gripper_passive_joints
    assert ur5.gripper_linkage_limits == droid.gripper_linkage_limits
    for group in ("gripper_drive", "gripper_finger", "gripper_passive"):
        assert ur5.actuators[group] == droid.actuators[group]


def test_ur5_plans_non_drawer_tasks_and_parks_drawers():
    for task_id in range(8):
        plan = build_plan(PlanRequest(
            task_cfg_path=f"REALM_DROID10_TWIN/{SUPPORTED_TASKS[task_id]}/default.yaml",
            perturbation="Default",
            robot="RH20T",
            num_envs=1,
            rng=np.random.default_rng(1234),
        ))
        spec = plan.env_specs[0]
        assert spec.robot.definition == "ur5"
        assert len(spec.robot.reset_joint_pos) == 6
        wrist = next(c for c in spec.cameras if c.name == "wrist")
        assert (wrist.width, wrist.height) == (320, 180)
        assert wrist.focal_length == pytest.approx(1.88)
        assert wrist.horizontal_aperture == pytest.approx(2.64895)
        require_droid_plan_execution(plan)

    drawer_plan = build_plan(PlanRequest(
        task_cfg_path="REALM_DROID10_TWIN/open_drawer/default.yaml",
        perturbation="Default",
        robot="RH20T",
        num_envs=1,
        rng=np.random.default_rng(1234),
    ))
    with pytest.raises(NotImplementedError, match="open_drawer"):
        require_droid_plan_execution(drawer_plan)


def test_ur5_six_dof_implicit_pd_drive():
    defn = load_definition("ur5")
    recorded = {}

    class _FakeRobot:
        def set_joint_position_target_index(self, *, target, joint_ids=None):
            recorded["target"] = target
            recorded["joint_ids"] = joint_ids

    class _FakeTorch:
        float32 = np.float32

        @staticmethod
        def as_tensor(x, dtype=None, device=None):
            return np.asarray(x, dtype=dtype)

        @staticmethod
        def tensor(x, dtype=None, device=None):
            return np.asarray(x, dtype=dtype)

    handles = SimpleNamespace(
        definition=defn,
        robot=_FakeRobot(),
        arm_joint_ids=list(range(6)),
        gripper_joint_id=6,
        ee_body_id=7,
        dt=1.0 / 120.0,
        decimation=8,
        device="cpu",
        preset=SimpleNamespace(slews_targets=False),
    )
    robot_spec = SimpleNamespace(control="joint", ee_height_offset=0.0)
    drive = DroidFranka(handles, robot_spec, num_envs=2, timings=None, torch=_FakeTorch)
    assert drive.action_dim == 7
    assert drive._controller is None

    actions = np.zeros((2, 7), dtype=np.float32)
    actions[:, :6] = 0.25
    actions[:, 6] = -1.0  # closed
    targets = drive.action_targets(actions)
    assert targets[0].shape == (2, 6)
    assert np.allclose(targets[1], [[defn.gripper_closed], [defn.gripper_closed]])

    drive.command(targets)
    drive.substep_control(0)
    assert recorded["joint_ids"] == list(range(6))
    assert np.allclose(recorded["target"], 0.25)
    drive.close()

    with pytest.raises(NotImplementedError, match="joint only"):
        DroidFranka(handles, SimpleNamespace(control="ee_absolute", ee_height_offset=0.0),
                    num_envs=1, timings=None, torch=_FakeTorch)
