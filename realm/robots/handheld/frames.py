"""Frames of a handheld pair: the virtual 6-DoF chain each hand rides on, and the per-dataset frame adapters.

**The chain** (README, *Spawning*). Each hand is the end of a fixed-root chain ``x, y, z`` (prismatic along the
torso axes, zero at the torso origin) then ``yaw, pitch, roll`` (revolute about the torso ``z``, the new ``y``, the
new ``x``), whose three rotation axes meet at the REALM TCP. The chain end frame ``E`` is the TCP turned 90 degrees
about its approach axis, so that ``E_x`` is the jaw's opening axis: the chain's one singularity (``pitch`` = +-90
degrees, ``yaw`` and ``roll`` aligned) is then **the opening axis pointing straight up or down**, a pose handheld
demonstrations do not visit (a top grasp holds the opening axis horizontal). :func:`singularity_margin_deg` measures
it; the device lanes report it over their data. The prismatic joints carry the TCP position directly and the
revolute joints its orientation, so joint targets are the pose itself, no IK.

**Dataset adapters**: a dataset TCP pose ``D`` in the dataset world and the REALM TCP pose ``X`` in the torso frame
are related by ``X = W S_w D S_t A^-1`` (``S`` only on a mirrored side), README *Frames*.

Plan-reachable values (start poses, keep-out points) use :mod:`realm.plan_math`.
"""
from __future__ import annotations

import math

import numpy as np

from realm import plan_math as pm
from realm.geometry import quat_rows_xyzw

SIDES = ("left", "right")
#: The chain's joints per side, in chain order.
CHAIN_JOINTS = ("x", "y", "z", "yaw", "pitch", "roll")
#: The chain end frame ``E`` in the REALM TCP frame: E_x = TCP +y (opening axis), E_y = TCP -x, E_z = TCP +z.
TCP_TO_END = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
#: Below this |cos(pitch)| the chain is treated as singular: yaw keeps its reference, roll takes the whole turn.
SINGULAR_COS = 1e-6


def chain_joint_names(side: str) -> list:
    return [f"{side}_hand_{name}" for name in CHAIN_JOINTS]


def pose_matrix(position, quat_xyzw) -> np.ndarray:
    "4x4 of a position and an xyzw quaternion (normalised)."
    out = np.eye(4)
    out[:3, :3] = quat_rows_xyzw([float(v) for v in quat_xyzw])
    out[:3, 3] = [float(v) for v in position]
    return out


def matrix_quat_xyzw(rotation) -> np.ndarray:
    "Unit xyzw quaternion of a rotation matrix, ``w >= 0`` (one sign for the wire)."
    r = np.asarray(rotation, float)
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0:
        s = (trace + 1.0) ** 0.5 * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax([r[0, 0], r[1, 1], r[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = (1.0 + r[i, i] - r[j, j] - r[k, k]) ** 0.5 * 2
        q = [0.0, 0.0, 0.0, (r[k, j] - r[j, k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
    q = np.asarray(q) / pm.norm(np.asarray(q))
    return -q if q[3] < 0 else q


def matrix_pose(transform) -> tuple:
    "(position (3,), xyzw (4,)) of a 4x4."
    transform = np.asarray(transform, float)
    return transform[:3, 3].copy(), matrix_quat_xyzw(transform[:3, :3])


def invert(transform) -> np.ndarray:
    "Inverse of a rigid 4x4 (rotation transposed)."
    transform = np.asarray(transform, float)
    out = np.eye(4)
    out[:3, :3] = transform[:3, :3].T
    out[:3, 3] = -pm.matmul(transform[:3, :3].T, transform[:3, 3])
    return out


def compose(*transforms) -> np.ndarray:
    out = np.eye(4)
    for transform in transforms:
        out = pm.matmul(out, np.asarray(transform, float))
    return out


def _rz(a):
    c, s = pm.cos(a), pm.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(b):
    c, s = pm.cos(b), pm.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(c_):
    c, s = pm.cos(c_), pm.sin(c_)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def euler_rotation(yaw, pitch, roll) -> np.ndarray:
    "Rz(yaw) Ry(pitch) Rx(roll): the chain's rotation of ``E`` in the torso frame."
    return pm.matmul(pm.matmul(_rz(yaw), _ry(pitch)), _rx(roll))


def _nearest(angle, reference):
    "``angle`` + 2 pi k nearest ``reference``."
    return angle + 2 * math.pi * round((reference - angle) / (2 * math.pi))


def euler_angles(rotation, reference=(0.0, 0.0, 0.0)) -> tuple:
    """(yaw, pitch, roll) of ``rotation`` (= :func:`euler_rotation`), the one of its two branches nearest
    ``reference`` (each angle unwrapped to it), so a continuous motion keeps continuous joint targets."""
    r = np.asarray(rotation, float)
    sp = min(1.0, max(-1.0, -float(r[2, 0])))
    pitch = pm.arcsin(sp)
    cp = math.cos(pitch)
    ry, rp, rr = (float(v) for v in reference)
    if cp < SINGULAR_COS:  # only yaw - roll (pitch +90) or yaw + roll (pitch -90) is defined: keep the reference yaw
        yaw = ry
        turn = pm.arctan2(-float(r[0, 1]), float(r[1, 1]))   # yaw -/+ roll
        roll = _nearest(sp * (yaw - turn) if sp > 0 else turn - yaw, rr)
        return yaw, _nearest(pitch, rp), roll
    yaw, roll = pm.arctan2(float(r[1, 0]), float(r[0, 0])), pm.arctan2(float(r[2, 1]), float(r[2, 2]))
    branches = [(yaw, pitch, roll), (yaw + math.pi, math.pi - pitch, roll + math.pi)]
    best = None
    for a, b, c in branches:
        candidate = (_nearest(a, ry), _nearest(b, rp), _nearest(c, rr))
        cost = sum((x - y) ** 2 for x, y in zip(candidate, (ry, rp, rr)))
        if best is None or cost < best[0] - 1e-12:
            best = (cost, candidate)
    return best[1]


def tcp_joints(tcp_in_torso, reference=None) -> np.ndarray:
    "(6,) chain joint values of a REALM TCP pose (4x4 in the torso frame); ``reference``: the previous values."
    tcp_in_torso = np.asarray(tcp_in_torso, float)
    end = pm.matmul(tcp_in_torso[:3, :3], TCP_TO_END)
    angles = euler_angles(end, (0.0, 0.0, 0.0) if reference is None else np.asarray(reference, float)[3:])
    return np.array([*tcp_in_torso[:3, 3], *angles], dtype=float)


def joints_tcp(joints) -> np.ndarray:
    "The REALM TCP pose (4x4, torso frame) of (6,) chain joint values."
    q = np.asarray(joints, float)
    out = np.eye(4)
    out[:3, :3] = pm.matmul(euler_rotation(q[3], q[4], q[5]), TCP_TO_END.T)
    out[:3, 3] = q[:3]
    return out


def singularity_margin_deg(tcp_in_torso) -> float:
    "The angle [deg] between the jaw's opening axis and the vertical: 0 at the chain's singularity."
    opening_axis = np.asarray(tcp_in_torso, float)[:3, 1]
    return float(math.degrees(math.acos(min(1.0, abs(float(opening_axis[2]))))))


#: Wire values of a pose per rotation encoding: position (3) + quaternion (4) or the first two columns of R (6).
POSE_WIDTH = {"quat": 7, "rot6d": 9}


def wire_pose(transform, quat_order="xyzw", rotation="quat") -> np.ndarray:
    """``[x, y, z]`` then the rotation of a 4x4: a quaternion ``xyzw`` or ``wxyz`` (scalar part nonnegative), or
    ``rot6d`` (the first two columns of R, column by column: ``r1..r3`` = R[:, 0], ``r4..r6`` = R[:, 1])."""
    position, quat = matrix_pose(transform)
    if rotation == "rot6d":
        r = np.asarray(transform, float)[:3, :3]
        return np.concatenate([position, r[:, 0], r[:, 1]])
    return np.concatenate([position, quat if quat_order == "xyzw" else quat[[3, 0, 1, 2]]])


def rot6d_matrix(values) -> np.ndarray:
    "The rotation of two wire columns, Gram-Schmidt (a float32 wire's columns are only nearly orthonormal)."
    a, b = np.asarray(values[:3], float), np.asarray(values[3:6], float)
    x = a / pm.norm(a)
    b = b - float(pm.dot(b, x)) * x
    y = b / pm.norm(b)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def pose_from_wire(values, quat_order="xyzw", rotation="quat") -> np.ndarray:
    "The 4x4 of a pose's wire values (:func:`wire_pose`)."
    values = np.asarray(values, float)
    if rotation == "rot6d":
        out = np.eye(4)
        out[:3, :3] = rot6d_matrix(values[3:9])
        out[:3, 3] = values[:3]
        return out
    return pose_matrix(values[:3], values[3:7] if quat_order == "xyzw" else values[[4, 5, 6, 3]])


# --- dataset adapters ----------------------------------------------------------------------------------------------

def _reflection(axis) -> np.ndarray:
    out = np.eye(4)
    if axis is not None:
        index = "xyz".index(axis)
        out[index, index] = -1.0
    return out


class DatasetFrames:
    """One hand's map between the REALM TCP in the torso frame (``X``) and the dataset's TCP pose (``D``) in its world,
    and between pad separation and the dataset's opening (:class:`realm.robots.handheld.spec.Dataset`). ``start``:
    the hand's REALM TCP at reset (4x4, torso frame), which anchors a ``hand_start`` world; ``jaw_map``: the spec's
    ``jaw.map`` rows, which an ``opening_angle`` opening goes through."""

    def __init__(self, dataset, side, start=None, jaw_map=None):
        self.dataset, self.side, self.jaw_map = dataset, side, jaw_map
        tcp = np.eye(4)
        rotation, offset = dataset.tcp_for(side)   # per side when the hands' dataset TCPs differ (XTac)
        tcp[:3, :3] = np.asarray(rotation, float)
        tcp[:3, 3] = offset
        self.tcp, self.tcp_inv = tcp, invert(tcp)
        mirror = dataset.mirror.get(side)
        self.s_world = _reflection(mirror.world if mirror else None)
        self.s_tcp = _reflection(mirror.tcp if mirror else None)
        if dataset.world_anchor == "hand_start":
            if start is None:
                raise ValueError(f"{dataset.name}: a hand_start world needs the hand's start pose")
            world = anchored_world(compose(start, tcp), dataset.anchor)
        else:
            world = np.eye(4)
            rows, origin = dataset.world_for(side)
            world[:3, :3] = np.asarray(rows, float)
            world[:3, 3] = origin
        self.world, self.world_inv = world, invert(world)

    @property
    def mirrored(self) -> bool:
        return bool(self.dataset.mirror.get(self.side))

    def to_realm(self, dataset_pose) -> np.ndarray:
        "``X = W S_w D S_t A^-1``."
        return compose(self.world, self.s_world, dataset_pose, self.s_tcp, self.tcp_inv)

    def from_realm(self, realm_pose) -> np.ndarray:
        "``D = S_w W^-1 X A S_t`` (the reflections are their own inverses)."
        return compose(self.s_world, self.world_inv, realm_pose, self.tcp, self.s_tcp)

    def from_wire(self, values) -> np.ndarray:
        "A dataset pose 4x4 of its wire values (``dataset.rotation``; a quaternion in ``dataset.quat_order``)."
        return pose_from_wire(values, self.dataset.quat_order, self.dataset.rotation)

    def to_wire(self, dataset_pose) -> np.ndarray:
        "The wire values of a dataset pose (``POSE_WIDTH[dataset.rotation]`` of them)."
        return wire_pose(dataset_pose, self.dataset.quat_order, self.dataset.rotation)

    def _angle(self):
        angle = self.dataset.opening_angle.get(self.side)
        if angle is not None and self.jaw_map is None:
            raise ValueError(f"{self.dataset.name}: an opening_angle opening needs the jaw map")
        return angle

    def _finger(self, angle):
        rows = np.asarray(self.jaw_map, float)
        q = rows[:, 1 if angle.finger == "left" else 2]
        order = np.argsort(q)
        return rows[order, 0], q[order]

    def opening_to_dataset(self, opening_m):
        "The dataset's opening of a pad separation [m]: through the jaw map to the finger angle, else scale and offset."
        angle = self._angle()
        if angle is not None:
            rows = np.asarray(self.jaw_map, float)
            q = np.interp(np.asarray(opening_m, float), rows[:, 0], rows[:, 1 if angle.finger == "left" else 2])
            return (q - angle.offset) / angle.scale
        return self.dataset.opening_scale * np.asarray(opening_m, float) + self.dataset.opening_offset_m

    def opening_from_dataset(self, value):
        "The pad separation [m] of a dataset opening (an angle beyond the map's range clips to it)."
        angle = self._angle()
        if angle is not None:
            openings, q = self._finger(angle)
            return np.interp(angle.offset + angle.scale * np.asarray(value, float), q, openings)
        return (np.asarray(value, float) - self.dataset.opening_offset_m) / self.dataset.opening_scale


def anchored_world(dataset_tcp, anchor) -> np.ndarray:
    """The gravity-aligned world a hand's dataset TCP pose ``dataset_tcp`` (4x4, torso frame) anchors at its start:
    origin at ``anchor.offset`` in that TCP frame, ``+z`` up, the horizontal projection of the TCP's
    ``anchor.heading_axis`` as the world's ``heading_world_axis``."""
    dataset_tcp = np.asarray(dataset_tcp, float)
    heading = dataset_tcp[:3, "xyz".index(anchor.heading_axis)].copy()
    heading[2] = 0.0
    norm = pm.norm(heading)
    if norm < 1e-6:
        raise ValueError("the start heading axis is vertical: no heading to anchor the world")
    heading = heading / norm
    up = np.array([0.0, 0.0, 1.0])
    if anchor.heading_world_axis == "y":
        y, x = heading, np.cross(heading, up)
    else:
        x, y = heading, np.cross(up, heading)
    out = np.eye(4)
    out[:3, :3] = np.stack([x, y, up], axis=1)
    out[:3, 3] = dataset_tcp[:3, 3] + pm.matmul(dataset_tcp[:3, :3], np.asarray(anchor.offset, float))
    return out
