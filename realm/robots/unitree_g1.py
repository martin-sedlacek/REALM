"""Official Unitree fixed-base G1/Dex1 asset and controller, ported to Isaac Lab 3."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from realm.paths import DATA_ROOT
from realm.config.io import load_yaml
from realm.robots.manipulator import IDENTITY_QUAT_XYZW, SharedSuiteRobot

CONFIG = Path(__file__).parents[1] / "config/robots/unitree_g1"
ASSETS = DATA_ROOT / "assets/robots/unitree"
ARM_JOINT_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                      "wrist_yaw")
#: Rates of the profiles that are not ``_native`` (the shared engine's G1 rates).
CONTROL_HZ, PHYSICS_HZ = 30, 120
#: The profile cameras' focal lengths are in mm on this horizontal aperture (USD camera convention).
HORIZONTAL_APERTURE_MM = 20.0
NEAR_CLIP = 0.1


@lru_cache(maxsize=1)
def config():
    return load_yaml((CONFIG / "profile.yaml").read_text())


@lru_cache(maxsize=1)
def measured():
    return json.loads((CONFIG / "measured.json").read_text())


@dataclass
class UnitreeG1Robot(SharedSuiteRobot):
    key: str = "G1_unitree"
    family = "unitree"
    model = "unitree_g1"
    sides = ("left", "right")
    action_dim = 16
    gripper_indices = (7, 15)
    floor_z = 0.0

    @property
    def name(self):
        return self.key

    @property
    def native(self):
        return self.key.endswith("_native")

    @property
    def control_hz(self):
        return config()["native_control_hz"] if self.native else CONTROL_HZ

    @property
    def physics_hz(self):
        return config()["native_physics_hz"] if self.native else PHYSICS_HZ

    @property
    def usd_path(self):
        return str(ASSETS / config()["asset"])

    @property
    def arm_joints(self):
        return {s: [f"{s}_{j}_joint" for j in ARM_JOINT_SUFFIXES] for s in self.sides}

    @property
    def finger_joints(self):
        return {s: [f"{s}_hand_Joint{i}_1" for i in (1, 2)] for s in self.sides}

    # Dex1 fingers (Joint1_1 frame turned 180 deg about z): +q closes both, so the upper limit (+0.0245 m)
    # is CLOSED and the lower (-0.02 m) OPEN.
    def _finger_limits(self, index):
        return {s: tuple(measured()["finger_limits"][j][index] for j in self.finger_joints[s]) for s in self.sides}

    @property
    def finger_open_positions(self):
        return self._finger_limits(0)

    @property
    def finger_closed_positions(self):
        return self._finger_limits(1)

    @property
    def grasp_fingers(self):
        return {s: [[f"{s}_hand_Link{i}_{part}" for part in (1, 2, 3)] for i in (1, 2)] for s in self.sides}

    @property
    def hand_links(self):
        "The two fingertips first (the pad links), then the hand base and the other finger links."
        return {s: [f"{s}_hand_Link1_3", f"{s}_hand_Link2_3", f"{s}_hand_base_link", f"{s}_hand_Link1_1",
                    f"{s}_hand_Link1_2", f"{s}_hand_Link2_1", f"{s}_hand_Link2_2"]
                for s in self.sides}

    def start_canonical(self):
        arm = config()["start_arm"]
        return np.asarray([*arm["left"], 1, *arm["right"], 1], dtype=float)

    def planning_hand_positions(self):
        return [np.asarray(p) for p in measured()["hands_in_torso"]]

    def torso_in_base(self):
        transform = np.asarray(measured()["torso_pose"], dtype=float).copy()
        transform[:3, 3] += config()["root_position"]
        return transform

    def table_z_in_torso(self):
        return float(config()["table_z_in_torso"])

    def reset_root_pose(self):
        return tuple(config()["root_position"]), IDENTITY_QUAT_XYZW

    @property
    def provenance(self):
        return dict(source=config()["source"], commit=config()["commit"], asset_sha256=measured()["asset_sha256"],
                    config_sha256=hashlib.sha256((CONFIG / "profile.yaml").read_bytes()).hexdigest(),
                    controller="Unitree implicit PD; not identified", physics_hz=self.physics_hz,
                    control_hz=self.control_hz)

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        # Isaac Lab 3.0.0: assets/articulation/articulation_cfg.py:21; actuators/actuator_pd_cfg.py:21.
        # Unitree e30c25b: robots/unitree.py:178-326. VERIFY-IN-CONTAINER: drives and fixed hand links.
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg

        cfg = config()
        arms = {j: i for s in self.sides for i, j in enumerate(self.arm_joints[s])}
        positions = dict.fromkeys(measured()["joints"], 0.0)
        positions.update(self.canonical_to_joint_targets(self.start_canonical()))
        return ArticulationCfg(
            prim_path=prim_path,
            spawn=sim_utils.UsdFileCfg(
                usd_path=self.usd_path,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    retain_accelerations=True,
                    linear_damping=0.0,
                    angular_damping=0.0,
                    max_linear_velocity=1000.0,
                    max_angular_velocity=1000.0,
                    max_depenetration_velocity=1.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    fix_root_link=True,
                    enabled_self_collisions=False,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(cfg["root_position"]),
                joint_pos=positions,
                joint_vel={".*": 0.0},
            ),
            soft_joint_pos_limit_factor=cfg["soft_limits"],
            actuators={
                "legs": ImplicitActuatorCfg(joint_names_expr=[".*_hip_.*_joint", ".*_knee_joint"], stiffness=None,
                                            damping=None),
                "feet": ImplicitActuatorCfg(joint_names_expr=[".*_ankle_.*_joint"], stiffness=None, damping=None),
                "waist": ImplicitActuatorCfg(
                    joint_names_expr=["waist_.*_joint"],
                    stiffness=cfg["waist_kp"],
                    damping=cfg["waist_kd"],
                    joint_effort_limit=cfg["waist_effort"],
                    joint_velocity_limit=cfg["waist_velocity"],
                ),
                "arms": ImplicitActuatorCfg(
                    joint_names_expr=list(arms),
                    stiffness={j: cfg["arm_kp"][i] for j, i in arms.items()},
                    damping={j: cfg["arm_kd"][i] for j, i in arms.items()},
                ),
                "hands": ImplicitActuatorCfg(
                    joint_names_expr=[j for s in self.sides for j in self.finger_joints[s]],
                    stiffness=cfg["hand_kp"],
                    damping=cfg["hand_kd"],
                    joint_velocity_limit=cfg.get("hand_velocity"),
                ),
            },
        )

    def configure_articulation(self, stage, robot_paths):
        # Preserve upstream's legacy PhysX coefficient, rather than interpreting 200 as N.
        # Isaac Lab 3.0.0: isaaclab_physx/assets/articulation/articulation.py:2014. VERIFY-IN-CONTAINER.
        from pxr import Sdf, Usd, UsdPhysics

        hands = {j for side in self.sides for j in self.finger_joints[side]}
        for path in robot_paths:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if prim.IsA(UsdPhysics.Joint) and prim.GetName() in hands:
                    prim.AddAppliedSchema("PhysxJointAPI")
                    prim.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float, custom=False).Set(
                        config()["hand_friction_coefficient"])

    def camera_specs(self, width=640, height=480, head_stereo=False):
        if head_stereo:
            raise ValueError("the official Unitree profile has one front camera")
        out = {}
        for name, camera in config()["cameras"].items():
            quat = np.asarray(camera["quaternion_wxyz"], dtype=float)
            quat /= np.linalg.norm(quat)
            focal = width * camera["focal_length"] / HORIZONTAL_APERTURE_MM
            out[name] = (camera["link"], tuple(camera["position"]), tuple(quat), focal, focal, width / 2, height / 2,
                         NEAR_CLIP)
        return out


ROBOTS = {key: lambda knobs=None, key=key: UnitreeG1Robot(knobs=knobs, key=key)
          for key in ("G1_unitree", "G1_unitree_native")}
