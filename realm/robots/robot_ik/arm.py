"""The Franka Panda as a DM Robotics MoMa robot arm, the model ``robot_ik_solver`` maps Cartesian velocities on.

Implements the abstract members of ``dm_robotics.moma.models.robots.robot_arms.robot_arm.RobotArm`` (a dm_control
``composer.Entity``: ``_build``, ``name``, ``joints``, ``actuators``, ``mjcf_model``, ``wrist_site`` and
``set_joint_angles``) over ``franka/panda.xml``. The model is only posed, never stepped: the solver writes the live
robot's joint state onto it and reads kinematics back.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from dm_control import mjcf
from dm_robotics.moma.models.robots.robot_arms import robot_arm

#: The reference Panda: Franka's kinematics and inertials (see franka/NOTICE).
MODEL_PATH = Path(__file__).resolve().parent / "franka" / "panda.xml"
#: The effector prefixes derive from it (``franka_arm_joint``, ``franka_twist``).
ARM_NAME = "franka"
#: The site the Cartesian commands act on (the Franka Hand's origin, on the flange) and the arm's base.
WRIST_SITE, BASE_SITE = "wrist_site", "base_site"


class FrankaArm(robot_arm.RobotArm):
    """Seven hinge joints with one velocity actuator each, in the model's order (``panda_joint1`` to ``7``)."""

    def _build(self, model_path: Path = MODEL_PATH, name: str = ARM_NAME):
        self._name = name
        self._mjcf_root = mjcf.from_path(str(model_path))
        self._joints = self._mjcf_root.find_all("joint")
        self._actuators = self._mjcf_root.find_all("actuator")
        self._wrist_site = self._mjcf_root.find("site", WRIST_SITE)
        self._base_site = self._mjcf_root.find("site", BASE_SITE)
        if len(self._joints) != 7 or len(self._actuators) != 7 or self._wrist_site is None:
            raise ValueError(f"{model_path}: expected 7 joints, 7 actuators and a {WRIST_SITE!r} site")

    @property
    def name(self) -> str:
        return self._name

    @property
    def mjcf_model(self):
        return self._mjcf_root

    @property
    def joints(self):
        return self._joints

    @property
    def actuators(self):
        return self._actuators

    @property
    def wrist_site(self):
        return self._wrist_site

    @property
    def base_site(self):
        return self._base_site

    def set_joint_angles(self, physics: mjcf.Physics, joint_angles: np.ndarray) -> None:
        physics.bind(self._joints).qpos[:] = joint_angles

    def set_joint_state(self, physics: mjcf.Physics, positions: np.ndarray, velocities: np.ndarray) -> None:
        "Positions and velocities; the velocities matter only to effector limits that read them (acceleration)."
        bound = physics.bind(self._joints)
        bound.qpos[:] = positions
        bound.qvel[:] = velocities
