"Unitree G1-D / G1 with Dex1-1 grippers: the plain-numbers robot spec (copied from REALM realm/robots/g1.py)."

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from realm import plan_math as pm
from realm.paths import DATA_ROOT
from realm.robots.urdf_kinematics import UrdfKinematics, _axis_angle  # noqa: F401 (realm/robots/arm_ik.py)

ASSETS = DATA_ROOT / "assets" / "robots" / "g1"
URDFS = {name: ASSETS / name / f"{name}.urdf" for name in ("g1d", "g1", "g1s")}

SIDES = ("left", "right")
ARM_JOINT_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                      "wrist_yaw")
LEG_SUFFIXES = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM_DOF = len(ARM_JOINT_SUFFIXES)
FINGER_JOINT_SUFFIXES = ("dex1_finger_joint_1", "dex1_finger_joint_2")
FINGER_CLOSED_QPOS = -0.02
FINGER_OPEN_QPOS = 0.0245

TORSO_LINK = "torso_link"
DEX1_BASE_LINK = "{side}_dex1_base_link"
FINGERTIP_X = 0.1433
TCP_X = 0.0635
EEF_X = 0.11
FINGER_PLATE_CENTRE_Y = 0.0309

LOCKED_JOINTS = {
    "g1d": dict.fromkeys(("Left_Wheel_Joint", "Right_Wheel_Joint", "LZ_mt_Joint", "LZ_it_Joint", "Yaw_Joint",
                          "torso_Joint"), 0.0),
    "g1": {f"{side}_{j}_joint": 0.0 for side in SIDES for j in LEG_SUFFIXES}
    | {"waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0},
}
LOCKED_JOINTS["g1s"] = dict(LOCKED_JOINTS["g1d"])

G1D_FINGER_QPOS_AT_GRIPPER_1 = 0.0146

#: m/s per finger: the Unitree Dex1 recordings close in 0.1-0.2 s (10-90 %), 0.028 m / 0.14 = 0.2 s
DEX1_FINGER_MAX_VELOCITY = 0.14
DEX1_FINGER_MAX_FORCE = 60.0  # N per finger: 120 N for the two
DEX1_TOTAL_MASS = 0.55  # kg; the URDF's base 0.191 + fingers 2 x 0.087 is raised on the base link

G1D_HEAD_CAMERA = {
    "frame": TORSO_LINK,
    "position": (0.0757, 0.0313, 0.4187),  # orientation: head_camera_pose_opencv() (pitched 49.2 deg down)
    "image_size": (640, 480),
    "fx": 266.2,
    "fy": 266.2,
    "cx": 355.8,
    "cy": 250.7,
}
G1D_TABLE_Z_IN_TORSO = -0.10
G1D_GRASP_X_RANGE = (0.19, 0.40)
G1D_GRASP_Y_RANGE = (-0.16, 0.16)

CALIB_DIR = ASSETS / "calib"

ARM_KP = (80.0, 80.0, 80.0, 80.0, 40.0, 40.0, 40.0)
ARM_KD = (3.0, 3.0, 3.0, 3.0, 1.5, 1.5, 1.5)
ARMATURE_5020 = 0.003609725
ARMATURE_4010 = 0.00425
ARM_ARMATURE = (ARMATURE_5020,) * 5 + (ARMATURE_4010,) * 2
CONTROL_FREQ_HZ = 30  # the datasets' frame rate; the policies' 30-step chunks are 1 s
#: Canonical start actions (left arm, gripper, right arm, gripper).
G1D_START_POSE = (0.07, -0.01, -0.01, -0.16, 0.0, -0.28, -0.01, 1.0,
                  -0.02, 0.02, -0.03, -0.22, 0.03, 0.05, -0.03, 1.0)
UNITREE_START_POSE = (-0.03, 0.68, 0.37, -0.07, -0.46, 0.20, -0.87, 1.0,
                      -0.14, -0.71, -0.30, -0.11, 0.45, 0.21, 0.96, 1.0)


def head_camera_pose_opencv(robot="g1d"):
    "(position, quat_xyzw) of the head camera in torso_link, OpenCV axes, from the robot's calibration file."
    calib = json.loads((CALIB_DIR / ("g1d_head_camera.json" if robot == "g1d" else "g1_head_camera.json")).read_text())
    return np.asarray(calib["position"]), np.asarray(calib["quat_xyzw"])


HEAD_STEREO = {
    "source": "G1_Dex1_ArrangePlates/meta/info.json camera_params.head_stereo (21 datasets share it)",
    "R": (
        (0.9999837195496185, -0.0007556355336542322, 0.005655939413581973),
        (0.0007998380525602752, 0.9999691264275505, -0.007817061520242013),
        (-0.005649857945073266, 0.00782145809052576, 0.9999534508658584),
    ),
    "T_mm": (-58.25257484955571, -0.16752755961029217, 0.5786419826206578),
    "right": {
        "fx": 281.8743029385619,
        "fy": 282.3186078668237,
        "cx": 329.9582047791903,
        "cy": 249.51202933889948,
    },
    "left": {
        "fx": 282.3692965850271,
        "fy": 282.7521272366127,
        "cx": 311.5250244120812,
        "cy": 256.6277398029379,
    },
}
HEAD_RIGHT_PRINCIPAL_POINT = {"g1s": (311.6, 249.4), "g1d": (305.7, 245.8)}


def head_right_camera(robot="g1d"):
    "(position, quat_xyzw, intrinsics) of the head pair's RIGHT eye in torso_link, OpenCV axes (left eye + HEAD_STEREO)."
    from scipy.spatial.transform import Rotation

    pos_l, q_l = head_camera_pose_opencv(robot)
    R_tl = Rotation.from_quat(q_l).as_matrix()  # torso <- left eye
    R = np.asarray(HEAD_STEREO["R"])
    T = np.asarray(HEAD_STEREO["T_mm"]) / 1000.0
    R_tr = R_tl @ R.T  # torso <- right eye
    pos_r = np.asarray(pos_l) + R_tl @ (-R.T @ T)
    L, Rr = HEAD_STEREO["left"], HEAD_STEREO["right"]
    hc = G1D_HEAD_CAMERA if robot == "g1d" else G1_HEAD_CAMERA
    cx, cy = HEAD_RIGHT_PRINCIPAL_POINT["g1d" if robot == "g1d" else "g1s"]
    k = {"fx": hc["fx"] * Rr["fx"] / L["fx"], "fy": hc["fy"] * Rr["fy"] / L["fy"], "cx": cx, "cy": cy}
    return pos_r, Rotation.from_matrix(R_tr).as_quat(), k


def wrist_camera_rotation_opencv(pitch_down_deg, yaw_left_deg=0.0):
    p, y = math.radians(pitch_down_deg), math.radians(yaw_left_deg)
    reference = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # columns: camera x, y, z in the base
    yaw = np.array([[math.cos(y), 0.0, -math.sin(y)], [0.0, 1.0, 0.0], [math.sin(y), 0.0, math.cos(y)]])
    pitch = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), math.sin(p)], [0.0, -math.sin(p), math.cos(p)]])
    return pm.matmul(pm.matmul(reference, yaw), pitch)


CV_TO_USD = np.diag([1.0, -1.0, -1.0])


def arm_joint_names(side):
    return [f"{side}_{suffix}_joint" for suffix in ARM_JOINT_SUFFIXES]


def finger_joint_names(side):
    return [f"{side}_{suffix}" for suffix in FINGER_JOINT_SUFFIXES]


@lru_cache(maxsize=3)
def kinematics(robot="g1d"):
    return UrdfKinematics(URDFS[robot])


VISUAL_ONLY_LINKS = {
    "g1d": ("base_link", "Left_Wheel_Link", "RIght_Wheel_Link", "LZ_ot_Link", "LZ_mt_Link", "LZ_it_Link",
            "Pitching_Link", "Yaw_Link"),
    "g1": ("base_link",) + tuple(f"{side}_{link}_link" for side in SIDES for link in LEG_SUFFIXES),
}
VISUAL_ONLY_LINKS["g1s"] = VISUAL_ONLY_LINKS["g1d"]


@lru_cache(maxsize=3)
def _sim_kinematics(robot):
    "URDF kinematics with the root renamed base_link, as in the simulated asset."
    kin = UrdfKinematics(URDFS[robot])
    old = kin.root
    for joint in kin.joints.values():
        joint["parent"] = "base_link" if joint["parent"] == old else joint["parent"]
    kin.links = ["base_link" if link == old else link for link in kin.links]
    kin.root = "base_link"
    return kin


def torso_pose_in_base(robot="g1d"):
    "4x4 pose of torso_link in the robot's base (root) frame with every locked joint at its lock value."
    kin = kinematics(robot)
    return kin.pose_in(TORSO_LINK, kin.root, dict(LOCKED_JOINTS[robot]))


def disabled_collision_pairs(robot="g1d", hops=2):
    kin = _sim_kinematics(robot)
    colliding = [link for link in kin.links if link not in VISUAL_ONLY_LINKS[robot] and not link.endswith("_eef_link")]
    adjacency = {link: set() for link in kin.links}
    for joint in kin.joints.values():
        adjacency[joint["parent"]].add(joint["child"])
        adjacency[joint["child"]].add(joint["parent"])
    pairs = set()
    for start in colliding:
        frontier, seen = {start}, {start}
        for _ in range(hops):
            frontier = {n for f in frontier for n in adjacency[f]} - seen
            seen |= frontier
        for other in seen - {start}:
            if other in colliding:
                pairs.add(tuple(sorted((start, other))))
    return [list(p) for p in sorted(pairs)]


APPEARANCE_MATERIALS = {
    "white": ((0.86, 0.86, 0.86), 0.45),
    "black": ((0.035, 0.035, 0.035), 0.55),
    "silver": ((0.62, 0.63, 0.65), 0.35),
}
WRIST_CAMERA_HOUSING_SIZE = (0.042, 0.023, 0.042)  # (y width, x depth, z height) in the Dex1 base frame


def appearance_by_link(robot="g1d"):
    "{link: material name} for every link whose visual colour is overridden (G1 arms: silver, G1-D: white)."
    shell = "silver" if robot == "g1s" else "white"
    out = {"torso_link": "white"}
    for side in SIDES:
        for suffix in ARM_JOINT_SUFFIXES[:-1]:  # every arm link but the wrist yaw
            out[f"{side}_{suffix}_link"] = shell
        for link in (f"{side}_wrist_yaw_link", DEX1_BASE_LINK.format(side=side), f"{side}_dex1_finger_link_1",
                     f"{side}_dex1_finger_link_2"):
            out[link] = "black"
    return out


G1_FINGER_QPOS_AT_GRIPPER_1 = 0.0082
G1_HEAD_CAMERA = {
    "frame": TORSO_LINK,
    "position": (0.0415, 0.0429, 0.4281),  # orientation: the calibration file (pitched 45.3 deg down)
    "image_size": (640, 480),
    "fx": 282.37,
    "fy": 282.75,
    "cx": 311.5,
    "cy": 256.6,
    "near_clip": 0.07,
}
G1_WRIST_CAMERA = {
    "position": (0.056, 0.008, 0.054),
    "pitch_down_deg": 28.0,
    "yaw_left_deg": 0.0,
    "image_size": (640, 480),
    "fx": 436.4,
    "fy": 435.9,
    "cx": 323.9,
    "cy": 242.9,
}
G1D_WRIST_CAMERA = G1_WRIST_CAMERA
G1_TABLE_Z_IN_TORSO = 0.03
G1_GRASP_X_RANGE = (0.30, 0.48)
G1_GRASP_Y_RANGE = (-0.32, 0.33)


def wrist_camera_spec(robot):
    "The wrist-camera dict (mount in the Dex1 base frame + intrinsics) of an asset: g1d or g1s."
    return G1D_WRIST_CAMERA if robot == "g1d" else G1_WRIST_CAMERA


DEX1_FINGER_KP = 9400.0
DEX1_FINGER_KD = 94.0


# Chiral 554fb5eaf5561278eb3fa559c2949d2ebc051160, biman/robots/g1_spec.py:565-602.
# Lab G1D fit sysid/20261026-174034_fit, enabled only for G1D by maintainer request.
G1D_SYSID_SOURCE = "chiral@554fb5eaf5561278eb3fa559c2949d2ebc051160:G1D_SYSID"
G1D_SYSID = {
    "friction": (0.026381, 0.09202, 0.006678, 0.446967, 0.335505, 0.387704, 0.106298),
    "viscous": (2.874463, 0.040214, 0.892571, 0.003331, 0.175062, 0.004652, 0.007557),
    "armature": (0.002938, 0.025898, 0.004069, 0.00576, 0.054233, 0.010168, 0.004266),
}
# Additional point mass beyond the Dex1 mass already corrected to 0.55 kg in our USD.
# Chiral's 0.687 kg fitted total includes that correction; avoid counting it twice.
DEX1_CAMERA_PAYLOAD = {"mass": 0.5022, "com_left": [-0.07907, -0.00679, -0.04789],
                       "fitted_total": {"mass": 0.687, "com_left": [-0.046, -0.005, -0.035]}}
# The G1 opt-in (BimanualKnobs.arm_dynamics), as chiral evaluated the G1: "g1d_sysid" puts the G1-D fit on the
# joints with the G1-D's motors and links (shoulder pitch / roll / yaw, elbow, wrist roll; chiral's G1S_SYSID_JOINTS),
# "g1d_sysid_all" on every arm joint; no payload (the camera is the G1-D's).
G1S_SYSID_JOINTS = (0, 1, 2, 3, 4)
ARM_DYNAMICS = ("nominal", "g1d_sysid", "g1d_sysid_all")


def fitted_dynamics(model, arm_dynamics="nominal"):
    "Rig defaults with Chiral's G1D arm sys-ID; on the G1, ``arm_dynamics`` opts in to the same fit."
    if arm_dynamics not in ARM_DYNAMICS:
        raise ValueError(f"arm_dynamics {arm_dynamics!r}: one of {ARM_DYNAMICS}")
    path = CALIB_DIR / f"sysid_{model}.json"
    if not path.exists():
        out = dict(
            arm_kp=ARM_KP,
            arm_kd=ARM_KD,
            arm_armature=ARM_ARMATURE,
            arm_friction=(0.0,) * ARM_DOF,
            finger_kp=DEX1_FINGER_KP,
            finger_kd=DEX1_FINGER_KD,
            command_delay_frames=0.0,
            dynamics_fit=None,
        )
    else:
        fit = json.loads(path.read_text())["params"]
        out = dict(
            arm_kp=tuple(fit["kp"]),
            arm_kd=tuple(fit["kd"]),
            arm_armature=tuple(fit["armature"]),
            arm_friction=tuple(fit["friction"]),
            finger_kp=float(fit["finger_kp"]),
            finger_kd=float(fit["finger_kd"]),
            command_delay_frames=float(fit["delay"]),
            dynamics_fit=f"tooling/g1/calib/{path.name}",
        )
    if model == "g1d":
        if out["dynamics_fit"] is not None:
            out["gain_fit"] = out["dynamics_fit"]
        out.update(arm_armature=G1D_SYSID["armature"], arm_friction=G1D_SYSID["friction"],
                   arm_viscous=G1D_SYSID["viscous"], payload=DEX1_CAMERA_PAYLOAD,
                   dynamics_fit=G1D_SYSID_SOURCE,
                   identified_joint_indices=tuple(range(ARM_DOF)))
    elif arm_dynamics != "nominal":
        joints = G1S_SYSID_JOINTS if arm_dynamics == "g1d_sysid" else tuple(range(ARM_DOF))
        out.update(arm_armature=tuple(G1D_SYSID["armature"][i] if i in joints else a
                                      for i, a in enumerate(out["arm_armature"])),
                   arm_friction=tuple(G1D_SYSID["friction"][i] if i in joints else f
                                      for i, f in enumerate(out["arm_friction"])),
                   arm_viscous=tuple(G1D_SYSID["viscous"][i] if i in joints else 0.0 for i in range(ARM_DOF)),
                   dynamics_fit=f"{G1D_SYSID_SOURCE} ({arm_dynamics})",
                   identified_joint_indices=joints)
    return out


BODY_FRONT_IN_BASE = 0.137


def _fit_notes(rig):
    "Point the gain notes at the applied system-ID fit, when there is one (the nominal notes stay as the baseline)."
    if (rig["dynamics_fit"] or "").startswith("chiral@"):
        rig["dynamics_note"] = f"Identified arm friction/armature and payload: {rig['dynamics_fit']}; gains unchanged"
        return rig
    if rig["dynamics_fit"]:
        rig["gain_note"] = (f"Fitted to the recordings ({rig['dynamics_fit']}; held-out winner of a CMA-ES search "
                            f"around: {rig['gain_note']})")
        rig["finger_gain_note"] = f"Fitted ({rig['dynamics_fit']}); nominal: {rig['finger_gain_note']}"
    return rig


def robot_rig(model):
    "Everything that differs between the two simulated rigs: g1d (G1-D) or g1s (G1)."
    finger_gain_note = ("Per-finger PD equivalent of the teleop's motor gains (realm.robots.g1.DEX1_FINGER_KP);"
                        " force / speed capped in the asset (Dex1-1 datasheet).")
    if model == "g1d":
        return _fit_notes(dict(
            head_camera=G1D_HEAD_CAMERA, table_z_in_torso=G1D_TABLE_Z_IN_TORSO, grasp_x_range=G1D_GRASP_X_RANGE,
            grasp_y_range=G1D_GRASP_Y_RANGE, spawn_offset_x=0.20, table_note="tooling/g1/calib/g1d_table.json",
            wrist_note="Intel RealSense colour, the G1 rig's", **fitted_dynamics("g1d"),
            gain_note="Unitree's arm controller gains (realm.robots.g1.ARM_KP / ARM_KD): shoulders + elbow 80/3, "
            "wrist 40/1.5.",
            finger_gain_note=finger_gain_note))
    if model == "g1s":
        return _fit_notes(dict(
            head_camera=G1_HEAD_CAMERA, table_z_in_torso=G1_TABLE_Z_IN_TORSO, grasp_x_range=G1_GRASP_X_RANGE,
            grasp_y_range=G1_GRASP_Y_RANGE, spawn_offset_x=0.11, table_note="tooling/g1/calib/g1_table.json",
            wrist_note="Intel RealSense colour", **fitted_dynamics("g1s"),
            gain_note="Unitree's arm controller gains (xr_teleoperate G1_29_ArmController, which recorded the "
            "G1_Dex1 data): shoulders + elbow 80/3, wrist 40/1.5.",
            finger_gain_note=finger_gain_note))
    raise KeyError(model)
