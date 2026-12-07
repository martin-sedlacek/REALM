"""YAM profiles ported from REALM's add-yam branch to Isaac Lab 3.0."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm
from realm.config.io import load_yaml
from realm.robots import pad_materials
from realm.robots.grippers import GRIPPERS, pad_friction
from realm.robots.manipulator import IDENTITY_QUAT_XYZW, SharedSuiteRobot
from realm.sim import launcher

ASSETS = Path(__file__).with_suffix("")
PHYSICS_HZ = 120
#: The image size the profile intrinsics are calibrated at (scaled to each camera's size).
CALIBRATED_SIZE = (640, 480)
HEAD_NEAR_CLIP = 0.01
#: ROS (OpenCV) camera axes from the profile's USD-camera quaternions.
USD_TO_ROS = np.diag([1, -1, -1])
#: The keys a gripper variant takes from its arm's variant: where the rig stands and what the scene cameras see. The
#: arm's own fingers (opening, pads, wrist camera) are the mounted gripper's.
CELL_KEYS = ("mount_position", "table_front_in_torso", "cameras")


@lru_cache(maxsize=1)
def config():
    return load_yaml((ASSETS.parent.parent / "config/robots/yam/profiles.yaml").read_text())


@lru_cache(maxsize=1)
def _planning_hands():
    return json.loads((ASSETS / "planning.json").read_text())


@dataclass
class YamRobot(SharedSuiteRobot):
    key: str = "YAM_crank_bimanual_aligned_pd_control"
    family = "yam"
    control_hz = 30
    physics_hz = PHYSICS_HZ

    @property
    def profile(self):
        return config()["profiles"][self.key]

    @property
    def model(self):
        return self.profile["variant"]

    @property
    def variant(self):
        """The profile's rig. A variant stands in another's cell (``cell: <variant>``, else a gripper variant's
        ``arm: <variant>``): that variant's ``CELL_KEYS`` (mount, table edge, cameras) under this variant's own keys."""
        variants = config()["variants"]
        own = variants[self.model]
        cell = variants.get(own.get("cell", own.get("arm")), {})
        return {**{k: cell[k] for k in CELL_KEYS if k in cell}, **own}

    def setting(self, key):
        "A rig value of profiles.yaml: the variant's own (its mount, its fingers' pads) over the shared one."
        return self.variant.get(key, config().get(key))

    @property
    def cameras(self):
        "The camera calibration: the variant's own keys over the shared ones."
        return {**config()["cameras"], **self.variant.get("cameras", {})}

    @property
    def gripper(self):
        "The mounted gripper module, or None for the arm's own gripper."
        return GRIPPERS.get(self.variant.get("gripper"))

    @property
    def name(self):
        return self.key

    @property
    def sides(self):
        return ("left", "right")[: self.profile["arms"]]

    @property
    def gripper_indices(self):
        return tuple(7 * k + 6 for k in range(len(self.sides)))

    @property
    def action_dim(self):
        return 7 * len(self.sides)

    @property
    def usd_path(self):
        suffix = "_bimanual" if len(self.sides) == 2 else ""
        if self.gripper:
            return self.gripper.usd_path(ASSETS / f"{self.variant['arm']}{suffix}.usd")
        if "usd" in self.variant:  # a rig of its own (a bimanual-only variant)
            return str(ASSETS / self.variant["usd"])
        return str(ASSETS / f"{self.model}{suffix}.usd")

    def link(self, side, name):
        return f"{side}_{name}" if len(self.sides) == 2 else name

    @property
    def arm_joints(self):
        return {s: [self.link(s, f"joint{i}") for i in range(1, 7)] for s in self.sides}

    @property
    def joint_limits(self) -> dict:
        """{arm joint name: (lower, upper) rad} the profile's ``joint_limits`` narrows (the real arm's range, not the
        asset's), for every side."""
        limits = config().get("joint_limits") or {}
        return {self.link(s, j): tuple(float(v) for v in limits[j]) for s in self.sides for j in limits}

    @property
    def finger_joints(self):
        if self.gripper:
            return {s: self.gripper.joints(self.link(s, "")) for s in self.sides}
        return {s: [self.link(s, f"{f}_finger_joint") for f in ("left", "right")] for s in self.sides}

    @property
    def finger_open_positions(self):
        opened = self.gripper.open_positions if self.gripper else tuple(self.variant["finger_open"])
        return {s: opened for s in self.sides}

    @property
    def finger_closed_positions(self):
        closed = self.gripper.closed_positions if self.gripper else (0.0, 0.0)
        return {s: closed for s in self.sides}

    @property
    def hand_links(self):
        if self.gripper:
            return {s: self.gripper.links(self.link(s, "")) for s in self.sides}
        return {s: [self.link(s, f"{f}_finger") for f in ("left", "right")] + [self.link(s, "link_6")]
                for s in self.sides}

    def start_canonical(self):
        return np.tile([*self.variant["home"], 1.0], len(self.sides)).astype(float)

    def planning_hand_positions(self):
        hands = np.asarray(_planning_hands()[self.model]["hands"])
        return [p + [0, (1 if s == "left" else -1) * self.variant["arm_offset"], 0] if len(self.sides) == 2
                else p.copy() for s in self.sides for p in hands]

    def torso_in_base(self):
        transform = np.eye(4)
        transform[:3, 3] = self.setting("mount_position")
        return transform

    def table_z_in_torso(self):
        return self.setting("table_height") - self.setting("mount_position")[2]

    @property
    def table_front_in_torso(self):
        "The variant's rig may stand nearer the shared table's front edge (its ``table_front_in_torso``)."
        return self.variant.get("table_front_in_torso", SharedSuiteRobot.table_front_in_torso)

    def reset_root_pose(self):
        return tuple(self.setting("mount_position")), IDENTITY_QUAT_XYZW

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        # Isaac Lab 3.0.0: assets/articulation/articulation_cfg.py:21; actuators/actuator_pd_cfg.py:21.
        # VERIFY-IN-CONTAINER: mirrored fingers, gains and cross-arm contacts.
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg

        from realm.sim.articulation import fixed_root_spawner

        gains = config()["gains"][self.profile["gains"]]
        arms = {j: i for s in self.sides for i, j in enumerate(self.arm_joints[s])}
        fingers = [j for s in self.sides for j in self.finger_joints[s]]
        return ArticulationCfg(
            prim_path=prim_path,
            spawn=sim_utils.UsdFileCfg(
                func=fixed_root_spawner(self.joint_limits),
                usd_path=self.usd_path,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=len(self.sides) == 2,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(self.setting("mount_position")),
                joint_pos=self.canonical_to_joint_targets(self.start_canonical()),
                joint_vel={".*": 0.0},
            ),
            actuators={
                **self._arm_actuators(ImplicitActuatorCfg, gains, arms),
                "fingers": ImplicitActuatorCfg(
                    joint_names_expr=fingers,
                    stiffness=gains["fingers"][0],
                    damping=gains["fingers"][1],
                    joint_effort_limit=config()["finger_effort"],
                    joint_velocity_limit=config()["finger_velocity"],
                    armature=config()["finger_armature"],
                ),
            },
        )

    @staticmethod
    def _arm_actuators(actuator_cfg, gains, arms) -> dict:
        """The arm actuator groups: ``arms`` (joints with a profile ``arm_velocity``) and ``arms_engine_velocity``
        (joints without one: no velocity limit passed, the asset's / engine's stays). One group with a partial
        ``joint_velocity_limit`` dict would give the missing joints 0 rad/s (Isaac Lab fills them; delivery census
        2026-11-22). ``actuator_cfg``: Isaac Lab's ``ImplicitActuatorCfg``."""
        velocity = config()["arm_velocity"]
        out = {}
        for name, joints in (("arms", {j: i for j, i in arms.items() if velocity[i] is not None}),
                             ("arms_engine_velocity", {j: i for j, i in arms.items() if velocity[i] is None})):
            if not joints:
                continue
            out[name] = actuator_cfg(
                joint_names_expr=list(joints),
                stiffness={j: gains["kp"][i] for j, i in joints.items()},
                damping={j: gains["kd"][i] for j, i in joints.items()},
                joint_effort_limit={j: config()["arm_effort"][i] for j, i in joints.items()},
                **({"joint_velocity_limit": {j: velocity[i] for j, i in joints.items()}} if name == "arms" else {}),
            )
        return out

    def configure_articulation(self, stage, robot_paths):
        """The stock fingers' pads (the variant's ``pad_friction`` / ``friction_combine``, REALM_GRIPPER_PAD_FRICTION /
        _FRICTION_COMBINE over them); within each arm of a bimanual rig no link touches another (the arms collide)."""
        # Isaac Lab 3.0.0: sim/spawners/from_files/from_files_cfg.py:238 loads USD physics APIs.
        # VERIFY-IN-CONTAINER: filter within each arm while retaining cross-arm collisions.
        from realm.sim.articulation_usd import bind_pad_material, filter_within_arms

        friction, combine = pad_friction(self.variant, pad_materials.hand(self))
        if friction:
            counts = [bind_pad_material(stage.GetPrimAtPath(path), friction, combine) for path in robot_paths]
            print(f"{self.key} fingers: pad friction {friction} (combine {combine}) on {counts[0] if counts else 0} colliders",
                  flush=True)
        if len(self.sides) > 1:
            filter_within_arms(stage, robot_paths, self.sides)

    @property
    def camera_streams(self):
        return self.gripper.camera_streams(self.sides) if self.gripper else {}

    @property
    def image_sizes(self):
        cameras = self.cameras
        wrist = list(self.gripper.image_size) if self.gripper else cameras["wrist_size"]
        return {"head_left": cameras["top_size"], **{f"{s}_wrist": wrist for s in self.sides}}

    def camera_specs(self, width=640, height=480, head_stereo=False):
        cameras = self.cameras

        def camera(link, position, quat, intrinsics, size, near):
            rotation = pm.matmul(Rotation.from_quat(quat).as_matrix(), USD_TO_ROS)
            x, y, z, w = Rotation.from_matrix(rotation).as_quat()
            fx, fy, cx, cy = intrinsics
            sx, sy = size[0] / CALIBRATED_SIZE[0], size[1] / CALIBRATED_SIZE[1]
            return link, tuple(position), (w, x, y, z), fx * sx, fy * sy, cx * sx, cy * sy, near

        out = {"head_left": camera("base_link", cameras["top_position"], cameras["top_quat_xyzw"],
                                   cameras["top_intrinsics"], self.image_sizes["head_left"], HEAD_NEAR_CLIP)}
        for side in self.sides:
            if self.gripper:
                out[f"{side}_wrist"] = self.gripper.camera_spec(self.link(side, ""))
                continue
            out[f"{side}_wrist"] = camera(self.link(side, "link_6"), self.variant["wrist_position"][side],
                                          self.variant["wrist_quat_xyzw"], cameras["wrist_intrinsics"],
                                          self.image_sizes[f"{side}_wrist"], self.variant["near"])
        return out


@dataclass
class YamGripperRobot(YamRobot):
    "A YAM profile whose stock gripper is replaced by a module of `realm.robots.grippers`."

    @property
    def provenance(self):
        return dict(controller="YAM implicit PD", gains=self.profile["gains"], **self.gripper.provenance)

    @property
    def prefixes(self):
        return [self.link(side, "") for side in self.sides]

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        cfg = super().articulation_cfg(prim_path)
        del cfg.actuators["fingers"]
        cfg.actuators.update(self.gripper.actuator_cfgs(self.prefixes, launcher.active_backend().family))
        cfg.spawn.articulation_props.enabled_self_collisions = True  # the jaws meet; the rest is filtered
        return cfg

    def configure_articulation(self, stage, robot_paths):
        "Within an arm only the two jaws collide; the two arms of a bimanual rig collide as before."
        def group(name):
            if len(self.sides) == 1:
                return "arm"
            return next((side for side in self.sides if name.startswith(side + "_")), None)

        self.gripper.configure(stage, robot_paths, self.prefixes, group, launcher.active_backend().family)


def _robot(key, knobs=None):
    variant = config()["variants"][config()["profiles"][key]["variant"]]
    return (YamGripperRobot if variant.get("gripper") else YamRobot)(knobs=knobs, key=key)


ROBOTS = {key: lambda knobs=None, key=key: _robot(key, knobs) for key in config()["profiles"]}
