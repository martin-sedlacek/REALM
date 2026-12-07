"""The robot contracts: `Manipulator`, what the env drives (`DroidFranka`, `JointDrive`), and `SharedSuiteRobot`, the
shared-suite planning members (a subclass registered in `manipulators.ROBOTS`).

Canonical actions: `[arm joints..., gripper opening]` per side (left first, 1 = open), the waist last when `waist`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from realm.config.knobs import BimanualKnobs
from realm.config.engine import EngineSettings, settings_or_env

from realm.robots.cameras import CalibratedCameras
from realm.robots.joints import JointLayout
from realm.sim.scene_constants import TABLE_FRONT_IN_TORSO

IDENTITY_QUAT_XYZW = (0.0, 0.0, 0.0, 1.0)
#: Data members (attributes, dataclass fields or properties) a shared-suite plugin defines.
REQUIRED_MEMBERS = ("key", "name", "family", "model", "sides", "action_dim", "gripper_indices", "control_hz",
                    "physics_hz", "arm_joints", "finger_joints", "finger_open_positions", "finger_closed_positions",
                    "hand_links", "usd_path")
#: Methods a plugin overrides.
REQUIRED_METHODS = ("start_canonical", "planning_hand_positions", "torso_in_base", "table_z_in_torso",
                    "articulation_cfg", "camera_specs")


class Manipulator:
    """What the env drives (A37.1). Each robot defines ``action_targets(actions)`` (this step's targets from the
    driver's (N, A) actions), ``park(targets, ids, q)`` (the parked envs ``ids`` held at the joint positions ``q``),
    ``command(targets)``, ``hold(q)`` (the reset's settle), ``reset(q)`` (a new episode at the joints the reset wrote)
    and ``substep_control(i)``. DROID's Franka is ``realm.robots.droid_franka.DroidFranka``; a shared-suite robot
    (:class:`SharedSuiteRobot`) is driven by ``realm.robots.joint_drive.JointDrive``. The defaults below: no warm-up,
    no faults of its own, nothing to close."""

    #: Control steps between the reset and the episode's start (DROID's warm-up); none by default.
    warmup_steps = 0

    def after_settle(self) -> None:
        "The reset's settle is over."

    def take_faults(self):
        "(N,) envs whose command input was unusable since the last call, or None when none can be."
        return None

    def warmup_actions(self, hold_q) -> list:
        "The warm-up's commands, one (N, A) per control step; none by default."
        return []

    def close(self) -> None:
        "Release what the robot holds (workers, controllers); nothing by default."


@dataclass
class SharedSuiteRobot(CalibratedCameras):
    """A shared-suite robot: the planning members the shared planner reads, checked at construction. The env drives
    it through ``realm.robots.joint_drive.JointDrive`` (its joint layout and command delay)."""

    knobs: Optional[BimanualKnobs] = field(default=None, repr=False)  # None: BimanualKnobs.from_env()
    waist = False
    waist_joint = None
    finger_overdrive = 0.0
    command_delay_frames = 0.0
    floor_z = None  # the floor height (m) in the base frame; None: DEFAULT_TABLE_HEIGHT below the table top
    table_front_in_torso = TABLE_FRONT_IN_TORSO  # how far ahead of the torso the rig stands the shared table's edge
    gripper = None  # a mounted realm.robots.grippers.Gripper; None: the arm's own fingers
    held_joint_positions = {}  # joint -> position held by the controller, outside the canonical action
    camera_streams = {}  # camera key -> {rate_hz, latency} (realm.sim.camera_stream); none: live views
    #: The episode every entry point runs when given none (realm.run_config.robot_episode): control steps, and
    #: actions executed per policy query.
    max_steps = 1200
    horizon = 15

    def __post_init__(self):
        if self.knobs is None:
            self.knobs = BimanualKnobs.from_env()
        cls = type(self)
        missing = [name for name in REQUIRED_MEMBERS
                   if name not in vars(self) and not any(name in vars(base) for base in cls.__mro__)]
        missing += [name for name in REQUIRED_METHODS if getattr(cls, name) is getattr(SharedSuiteRobot, name)]
        if missing:
            raise NotImplementedError(f"robot plugin {cls.__name__} does not define {', '.join(missing)}")

    @property
    def newton_substeps(self):
        "MuJoCo-Warp substeps a mounted gripper needs (its ``parameters``), else None: the engine's default."
        return self.gripper.parameters.get("newton_substeps") if self.gripper else None

    def gripper_physics_hz(self, default, family, settings: EngineSettings | None = None):
        """The physics rate: on PhysX a mounted gripper's `physx_hz` (or REALM_GRIPPER_PHYSX_HZ), on Newton
        REALM_NEWTON_PHYSICS_HZ when set (probe), else ``default``."""
        settings = settings_or_env(settings)
        probe = {"newton": settings.newton_physics_hz}.get(family)
        if probe:
            return int(probe)
        if family != "physx" or not self.gripper or not self.gripper.parameters.get("physx_hz"):
            return default
        override = settings.gripper_physx_hz
        return int(self.gripper.parameters["physx_hz"] if override is None else override)

    @property
    def grasp_fingers(self):
        "Per side, the finger link groups a grasp needs: the first two hand links, one each."
        return {s: [[link] for link in links[:2]] for s, links in self.hand_links.items()}

    def canonical_joint_names(self):
        names = [j for s in self.sides for j in [*self.arm_joints[s], *self.finger_joints[s]]]
        return names + [self.waist_joint] if self.waist else names

    def canonical_to_joint_targets(self, action):
        names = self.canonical_joint_names()
        return dict(zip(names, JointLayout(self, names).targets(np.asarray(action)[None])[0]))

    def joint_state_to_canonical(self, positions):
        names = list(positions)
        return JointLayout(self, names).state(np.asarray([list(positions.values())]))[0]

    def reset_root_pose(self):
        "(position, quat xyzw) of the articulation root at reset: `articulation_cfg`'s init_state, on the host."
        return (0.0, 0.0, 0.0), IDENTITY_QUAT_XYZW

    def configure_articulation(self, stage, robot_paths):
        "Edit the loaded robot prims before `sim.reset()`; nothing by default."

    def start_canonical(self):
        "The canonical action of the start pose."
        raise NotImplementedError

    def planning_hand_positions(self):
        "The hand keep-out points the planner uses, in the torso frame at the start pose."
        raise NotImplementedError

    def torso_in_base(self):
        "4x4 pose of the torso (planning) frame in the articulation root frame."
        raise NotImplementedError

    def table_z_in_torso(self):
        "Table-top height in the torso frame."
        raise NotImplementedError

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        "The Isaac Lab ArticulationCfg of the robot; container only."
        raise NotImplementedError

    def camera_specs(self, width=640, height=480, head_stereo=False):
        "{key: (link, pos, rot_wxyz (ROS axes), fx, fy, cx, cy, near[, fisheye])} at the calibrated poses."
        raise NotImplementedError
