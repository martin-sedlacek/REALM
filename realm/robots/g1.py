"Isaac Lab robot plugin for the stationary Unitree G1-D and G1 (Dex1-1 grippers)."

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from realm import plan_math as pm
from realm.robots import g1_spec as spec
from realm.geometry import matrix_to_quat_wxyz, xyzw_to_wxyz
from realm.robots.grippers import GRIPPERS
from realm.robots.manipulator import IDENTITY_QUAT_XYZW, SharedSuiteRobot
from realm.sim import launcher

#: Profile name -> (asset model, head-camera calibration).
MODELS = {"G1D": ("g1d", "g1d"), "G1": ("g1s", "g1")}
CONTROL_HZ = spec.CONTROL_FREQ_HZ  # 30 Hz, the recordings' rate
PHYSICS_HZ = 120  # 4 physics substeps per action, as in REALM
FINGER_QPOS_AT_GRIPPER_1 = spec.G1_FINGER_QPOS_AT_GRIPPER_1  # 0.0082 m: the recordings' 1.0, both rigs
WAIST_JOINT = "torso_Joint"
WAIST_KP, WAIST_KD = 200.0, 10.0
WAIST_EFFORT_LIMIT, WAIST_VELOCITY_LIMIT = 30.0, 5.0
#: The rig whose table height, finger opening, start pose and wrist cameras are the G1-D sorting setup's.
SORT_RIG = "g1dsort"
#: G1-D sorting rig: its wrist camera in the Dex1 base frame (pinhole, principal point at the image centre).
SORT_RIG_WRIST_CAMERA = dict(position=(0.091, 0.0, 0.037), pitch_down_deg=30.6, yaw_left_deg=1.7, fx=256.0, fy=256.0)
HEAD_NEAR_CLIP, WRIST_NEAR_CLIP = 0.01, 0.02


@dataclass
class G1Robot(SharedSuiteRobot):
    family = "g1"
    control_hz = CONTROL_HZ
    physics_hz = PHYSICS_HZ
    sides = spec.SIDES
    gripper_indices = (7, 15)
    waist_joint = WAIST_JOINT
    name: str = "G1D"
    rig: str = "g1"
    waist: bool = False
    asset_root: Path = spec.ASSETS
    arm_joints: dict = field(default_factory=lambda: {s: spec.arm_joint_names(s) for s in spec.SIDES})
    finger_joints: dict = field(default_factory=lambda: {s: spec.finger_joint_names(s) for s in spec.SIDES})

    @property
    def sort_rig(self):
        return self.rig == SORT_RIG

    @property
    def finger_overdrive(self):
        return self.knobs.finger_overdrive

    @property
    def command_delay_frames(self):
        return spec.fitted_dynamics(self.model, self.knobs.arm_dynamics)["command_delay_frames"]

    @property
    def provenance(self):
        dynamics = spec.fitted_dynamics(self.model, self.knobs.arm_dynamics)
        out = dict(controller="G1 implicit PD", model=self.model,
                   dynamics={key: list(value) if isinstance(value, tuple) else value
                             for key, value in dynamics.items()})
        if self.model == "g1d":
            out.update(asset="g1d_waist.usd", waist_control="policy" if self.waist else "hold",
                       waist_gains=[WAIST_KP, WAIST_KD], waist_hold_position=0.0)
        return out

    @property
    def model(self):
        return MODELS[self.name][0]

    @property
    def action_dim(self):
        return 17 if self.waist else 16

    @property
    def key(self):
        if self.waist:
            return "G1D_waist"
        return "G1D_g1dsort" if self.sort_rig else self.name

    @property
    def usd_path(self):
        # One pinned articulated asset; profiles choose whether policy actions include the waist.
        return str(self.asset_root / ("g1d_waist.usd" if self.model == "g1d" else "g1s.usd"))

    @property
    def held_joint_positions(self):
        return {WAIST_JOINT: 0.0} if self.model == "g1d" and not self.waist else {}

    def torso_in_base(self):
        return np.asarray(spec.torso_pose_in_base(self.model))

    def table_z_in_torso(self):
        return spec.G1D_TABLE_Z_IN_TORSO if self.sort_rig else spec.G1_TABLE_Z_IN_TORSO

    @property
    def finger_open_positions(self):
        return {s: (self.finger_at_1,) * 2 for s in self.sides}

    @property
    def finger_closed_positions(self):
        return {s: (spec.FINGER_CLOSED_QPOS,) * 2 for s in self.sides}

    @property
    def hand_links(self):
        return {s: [f"{s}_dex1_finger_link_1", f"{s}_dex1_finger_link_2", f"{s}_dex1_base_link"] for s in self.sides}

    def planning_hand_positions(self):
        q = self.canonical_to_joint_targets(self.start_canonical())
        kin = spec.kinematics(self.model)
        return [kin.pose_in(link, spec.TORSO_LINK, q)[:3, 3] for links in self.hand_links.values() for link in links]

    def configure_articulation(self, stage, robot_paths):
        self.couple_fingers(stage, robot_paths)

    @property
    def finger_at_1(self):
        return spec.G1D_FINGER_QPOS_AT_GRIPPER_1 if self.sort_rig else FINGER_QPOS_AT_GRIPPER_1

    def start_canonical(self):
        v = np.asarray(spec.G1D_START_POSE if self.sort_rig else spec.UNITREE_START_POSE, dtype=float)
        return np.append(v, 0.0) if self.waist else v

    def root_pose_for_pitch(self, pitch=None):
        "The root pose that pitches the torso by ``pitch`` (default: the knob) about its own origin."
        pitch = self.knobs.torso_pitch if pitch is None else float(pitch)
        if pitch == 0.0:
            return {"pos": (0.0, 0.0, 0.0)}
        p = np.asarray(self.torso_in_base())[:3, 3]
        c, s_ = pm.cos(pitch), pm.sin(pitch)
        R = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])  # +pitch: x tips down (leaning forward)
        pos = p - pm.matmul(R, p)
        return {"pos": tuple(float(v) for v in pos),
                "rot": (0.0, float(pm.sin(pitch / 2)), 0.0, float(pm.cos(pitch / 2)))}

    def reset_root_pose(self):
        pose = self.root_pose_for_pitch()
        return pose["pos"], pose.get("rot", IDENTITY_QUAT_XYZW)

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        # Isaac Lab 3.0.0: assets/articulation/articulation_cfg.py:21; actuators/actuator_pd_cfg.py:21.
        # VERIFY-IN-CONTAINER: gains, mimic coupling and contact labels.
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg

        dyn = spec.fitted_dynamics(self.model, self.knobs.arm_dynamics)
        spawn_overrides = {}
        if "payload" in dyn:
            from realm.sim.g1_dynamics import spawner

            spawn_overrides["func"] = spawner(sim_utils.UsdFileCfg().func)
        arm_kp, arm_kd, arm_arm = {}, {}, {}
        for side in spec.SIDES:
            for j, kp, kd, a in zip(self.arm_joints[side], dyn["arm_kp"], dyn["arm_kd"], dyn["arm_armature"]):
                arm_kp[j], arm_kd[j], arm_arm[j] = kp, kd, a

        def per_arm_joint(values):
            return {joint: values[i] for side in self.sides for i, joint in enumerate(self.arm_joints[side])}

        fingers = [j for s in spec.SIDES for j in self.finger_joints[s]]
        followers = [self.finger_joints[s][1] for s in spec.SIDES] if self.knobs.finger_mimic else []
        fingers = [j for j in fingers if j not in followers]
        extra = ({"finger_followers": ImplicitActuatorCfg(joint_names_expr=followers, stiffness=0.0, damping=0.0)}
                 if followers else {})
        return ArticulationCfg(
            prim_path=prim_path,
            spawn=sim_utils.UsdFileCfg(
                **spawn_overrides,
                usd_path=self.usd_path,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    fix_root_link=True,
                    enabled_self_collisions=self.knobs.self_collide,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                **self.root_pose_for_pitch(),
                joint_pos={**self.canonical_to_joint_targets(self.start_canonical()),
                           **self.held_joint_positions},
                joint_vel={".*": 0.0},
            ),
            actuators={
                "arms": ImplicitActuatorCfg(
                    joint_names_expr=list(arm_kp),
                    stiffness=arm_kp,
                    damping=arm_kd,
                    armature=arm_arm,
                    friction=per_arm_joint(dyn["arm_friction"]),
                    # Isaac Lab 3.0.0 actuators/actuator_base_cfg.py:144/153:
                    # kinetic Coulomb effort (N m), viscous coefficient (N m s/rad).
                    **({"dynamic_friction": per_arm_joint(dyn["arm_friction"]),
                        "viscous_friction": per_arm_joint(dyn["arm_viscous"])} if "arm_viscous" in dyn else {}),
                ),
                "fingers": ImplicitActuatorCfg(
                    joint_names_expr=fingers,
                    stiffness=dyn["finger_kp"],
                    damping=dyn["finger_kd"],
                    joint_effort_limit=self.knobs.finger_effort,
                    joint_velocity_limit=spec.DEX1_FINGER_MAX_VELOCITY,
                ),
                **extra,
                **({"waist": ImplicitActuatorCfg(joint_names_expr=[WAIST_JOINT], stiffness=WAIST_KP, damping=WAIST_KD,
                                                 joint_effort_limit=WAIST_EFFORT_LIMIT,
                                                 joint_velocity_limit=WAIST_VELOCITY_LIMIT)}
                   if self.model == "g1d" else {}),
            },
        )

    def couple_fingers(self, stage, robot_paths):
        "FINGER_MIMIC: author the mimic joints (follower = leader) on every robot copy, before the sim starts."
        if not self.knobs.finger_mimic:
            return 0
        from pxr import Usd, UsdPhysics

        from realm.sim.articulation import author_jaw_mimic

        n = 0
        for root in robot_paths:
            joints = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdPhysics.Joint)}
            for side in spec.SIDES:
                lead, follow = (joints[j] for j in self.finger_joints[side])
                author_jaw_mimic(follow, lead, -1.0)  # q_follow - q_lead = 0; PhysxSchema when Kit is up
                n += 1
        return n

    def camera_specs(self, width=640, height=480, head_stereo=False):
        "{key: (link, pos, rot_wxyz (ROS/OpenCV axes), fx, fy, cx, cy, near)} at the calibrated poses."
        head_robot = MODELS[self.name][1]
        hc = spec.G1D_HEAD_CAMERA if head_robot == "g1d" else spec.G1_HEAD_CAMERA
        pos, quat_xyzw = spec.head_camera_pose_opencv(head_robot)
        kl = dict(fx=hc["fx"], fy=hc["fy"], cx=hc["cx"], cy=hc["cy"])
        if self.knobs.head_k:
            fx, fy, cx, cy = self.knobs.head_k
            kl = dict(fx=fx, fy=fy, cx=cx, cy=cy)
        near = hc.get("near_clip", HEAD_NEAR_CLIP)
        out = {"head_left": (spec.TORSO_LINK, tuple(float(v) for v in pos), xyzw_to_wxyz(quat_xyzw),
                             kl["fx"], kl["fy"], kl["cx"], kl["cy"], near)}
        if head_stereo:
            pos_r, quat_r, k = spec.head_right_camera(head_robot)
            sx, sy = kl["fx"] / hc["fx"], kl["fy"] / hc["fy"]
            out["head_right"] = (spec.TORSO_LINK, tuple(float(v) for v in pos_r), xyzw_to_wxyz(quat_r),
                                 k["fx"] * sx, k["fy"] * sy,
                                 k["cx"] + kl["cx"] - hc["cx"], k["cy"] + kl["cy"] - hc["cy"], near)
        wc = spec.wrist_camera_spec(self.model)
        if self.sort_rig:
            wc = dict(SORT_RIG_WRIST_CAMERA, cx=width / 2, cy=height / 2)
        rot = matrix_to_quat_wxyz(spec.wrist_camera_rotation_opencv(wc["pitch_down_deg"], wc.get("yaw_left_deg", 0.0)))
        for side in spec.SIDES:
            out[f"{side}_wrist"] = (spec.DEX1_BASE_LINK.format(side=side), tuple(wc["position"]), rot,
                                    wc["fx"], wc["fy"], wc["cx"], wc["cy"], WRIST_NEAR_CLIP)
        return out


@dataclass
class G1GripperRobot(G1Robot):
    """A G1 rig with a `realm.robots.grippers` module for the Dex1 (and its wrist cameras).

    UnifoLM and LBM are Dex1-specific and refuse it."""

    gripper_name: str = "specialist"
    finger_overdrive = 0.0  # the Dex1 knob does not apply to these jaws

    def __post_init__(self):
        self.finger_joints = {s: self.gripper.joints(f"{s}_") for s in self.sides}
        super().__post_init__()

    @property
    def gripper(self):
        return GRIPPERS[self.gripper_name]

    @property
    def key(self):
        return f"{self.name}_{self.gripper_name}"

    @property
    def usd_path(self):
        return self.gripper.usd_path(super().usd_path)  # the layer beside the profile's own arm asset

    @property
    def provenance(self):
        return dict(super().provenance, **self.gripper.provenance)

    @property
    def finger_open_positions(self):
        return {s: self.gripper.open_positions for s in self.sides}

    @property
    def finger_closed_positions(self):
        return {s: self.gripper.closed_positions for s in self.sides}

    @property
    def hand_links(self):
        return {s: self.gripper.links(f"{s}_") for s in self.sides}

    def planning_hand_positions(self):
        q = self.canonical_to_joint_targets(self.start_canonical())
        kin = spec.kinematics(self.model)
        points = self.gripper.hand_points()
        out = []
        for side in self.sides:
            flange = pm.matmul(kin.pose_in(f"{side}_wrist_yaw_link", spec.TORSO_LINK, q), self.gripper.mount("g1"))
            out.extend(pm.matmul(points, flange[:3, :3].T) + flange[:3, 3])
        return out

    @property
    def prefixes(self):
        return [f"{side}_" for side in self.sides]

    def configure_articulation(self, stage, robot_paths):
        "The jaws of each gripper collide; other self-collisions follow the `self_collide` knob."
        group = (lambda name: None) if self.knobs.self_collide else (lambda name: "robot")
        self.gripper.configure(stage, robot_paths, self.prefixes, group, launcher.active_backend().family)

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        cfg = super().articulation_cfg(prim_path)
        cfg.actuators.pop("finger_followers", None)
        del cfg.actuators["fingers"]
        cfg.actuators.update(self.gripper.actuator_cfgs(self.prefixes, launcher.active_backend().family))
        cfg.spawn.articulation_props.enabled_self_collisions = True
        return cfg

    @property
    def camera_streams(self):
        return self.gripper.camera_streams(self.sides)

    @property
    def image_sizes(self):
        return {f"{side}_wrist": self.gripper.image_size for side in self.sides}

    def camera_specs(self, width=640, height=480, head_stereo=False):
        out = super().camera_specs(width, height, head_stereo)
        for side in self.sides:
            out[f"{side}_wrist"] = self.gripper.camera_spec(f"{side}_")
        return out


# Dex1 rigs: the set UnifoLM and LBM support.
ROBOTS = {
    "G1D": lambda knobs=None: G1Robot(knobs=knobs, name="G1D"),
    "G1": lambda knobs=None: G1Robot(knobs=knobs, name="G1"),
    "G1D_g1dsort": lambda knobs=None: G1Robot(knobs=knobs, name="G1D", rig=SORT_RIG),
    "G1D_waist": lambda knobs=None: G1Robot(knobs=knobs, name="G1D", rig=SORT_RIG, waist=True),
}

GRIPPER_ROBOTS = {
    f"{name}_{gripper}": lambda knobs=None, name=name, gripper=gripper: G1GripperRobot(knobs=knobs, name=name,
                                                                                       gripper_name=gripper)
    for name in MODELS for gripper in GRIPPERS
}
