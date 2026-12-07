"""Franka Panda reference kinematics for the DROID controller tests, independent of the code under test.

Franka's own modified-DH table (Franka Control Interface documentation, "Robot and interface
specifications") and the reference MJCF read with a NumPy body-chain walk (no MuJoCo). NumPy + SciPy
only, so the isolated DM Robotics venv (no PyYAML) can import it too.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PANDA_XML = Path(__file__).resolve().parents[2] / "realm/robots/robot_ik/franka/panda.xml"

#: Franka Panda modified DH (Craig): (a [m], d [m], alpha [rad]) per joint, then the flange d = 0.107 m.
FRANKA_DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
             (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2))
FRANKA_FLANGE_D = 0.107
#: Franka datasheet joint limits (rad), maximum joint speeds (rad/s) and torques (N m).
FRANKA_Q_MIN = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
FRANKA_Q_MAX = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
FRANKA_DQ_MAX = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
FRANKA_TAU_MAX = (87, 87, 87, 87, 12, 12, 12)
#: panda_hand (the EE body in both the MJCF and franka.usd) is the flange turned -45 deg about its z.
HAND_IN_FLANGE = Rotation.from_euler("z", -np.pi / 4)


def _transform(rotation=None, translation=(0, 0, 0)):
    out = np.eye(4)
    out[:3, :3] = np.eye(3) if rotation is None else rotation
    out[:3, 3] = translation
    return out


def franka_flange(q):
    "4x4 flange (panda_link8) pose in panda_link0 from the published DH table."
    pose = np.eye(4)
    for (a, d, alpha), angle in zip(FRANKA_DH, q):
        pose = (pose @ _transform(Rotation.from_euler("x", alpha).as_matrix())
                @ _transform(translation=(a, 0, 0)) @ _transform(Rotation.from_euler("z", angle).as_matrix())
                @ _transform(translation=(0, 0, d)))
    return pose @ _transform(translation=(0, 0, FRANKA_FLANGE_D))


def mjcf_chain():
    "[(body name, 4x4 body frame in its parent, joint name or None)] from panda_link0 to panda_hand."
    root = ET.parse(PANDA_XML).getroot()
    chain, body = [], root.find("worldbody/body")
    while body is not None:
        frame = _transform(translation=[float(v) for v in body.get("pos", "0 0 0").split()])
        if body.get("quat"):
            w, x, y, z = (float(v) for v in body.get("quat").split())
            frame[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        if body.get("euler"):
            frame[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in body.get("euler").split()]).as_matrix()
        joint = body.find("joint")
        if joint is not None:
            assert joint.get("axis") == "0 0 1" and joint.get("pos", "0 0 0") == "0 0 0"
        chain.append((body.get("name"), frame, None if joint is None else joint.get("name")))
        body = body.find("body")
    return chain


def mjcf_pose(q, link="panda_hand"):
    "4x4 pose of ``link`` in panda_link0 by walking the MJCF bodies (independent of MuJoCo)."
    values = iter(q)
    pose = np.eye(4)
    for name, frame, joint in mjcf_chain():
        pose = pose @ frame
        if joint is not None:
            pose = pose @ _transform(Rotation.from_euler("z", next(values)).as_matrix())
        if name == link:
            return pose
    raise KeyError(link)


def random_q(rng, count, margin=0.0):
    return rng.uniform(np.add(FRANKA_Q_MIN, margin), np.subtract(FRANKA_Q_MAX, margin), (count, 7))


def dh_frames(q):
    "Joint origins and axes (7) and the flange pose of Franka's modified DH table, in panda_link0."
    pose, origins, axes = np.eye(4), [], []
    for (a, d, alpha), angle in zip(FRANKA_DH, q):
        pose = pose @ _transform(Rotation.from_euler("x", alpha).as_matrix()) @ _transform(translation=(a, 0, 0))
        origins.append(pose[:3, 3].copy())
        axes.append(pose[:3, 2].copy())
        pose = pose @ _transform(Rotation.from_euler("z", angle).as_matrix()) @ _transform(translation=(0, 0, d))
    flange = pose.copy()
    flange[:3, 3] += pose[:3, 2] * FRANKA_FLANGE_D
    return np.array(origins), np.array(axes), flange


def flange_jacobian(q):
    "(6 x 7 geometric Jacobian of the flange point, linear rows first; the flange pose)."
    origins, axes, flange = dh_frames(q)
    return np.vstack([np.cross(axes, flange[:3, 3] - origins).T, axes.T]), flange


def solve_ik(target_pos, target_rot, q0, iters=60, margin=0.0):
    """Damped least squares on the DH flange (= the DROID EE frame: panda_hand at the flange, ee_offset_rot undone),
    inside the datasheet limits less ``margin`` (rad; the shipped IK keeps 0.3 rad): (q, position error m, angle
    error rad)."""
    import math

    lo, hi = np.asarray(FRANKA_Q_MIN) + margin, np.asarray(FRANKA_Q_MAX) - margin
    q = np.clip(np.array(q0, float), lo, hi)
    for _ in range(iters):
        jac, flange = flange_jacobian(q)
        e_pos = target_pos - flange[:3, 3]
        e_rot = (Rotation.from_matrix(target_rot) * Rotation.from_matrix(flange[:3, :3]).inv()).as_rotvec()
        if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < math.radians(0.3):
            break
        err = np.r_[e_pos, e_rot]
        q = np.clip(q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err), lo, hi)
    _, _, flange = dh_frames(q)
    pos_err = float(np.linalg.norm(target_pos - flange[:3, 3]))
    ang_err = float((Rotation.from_matrix(target_rot) * Rotation.from_matrix(flange[:3, :3]).inv()).magnitude())
    return q, pos_err, ang_err
