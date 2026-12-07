"""Rotations, the TacVerse 6D layout, binary STL and URDF reading: the small math the XTac tools share.

Conventions (TacVerse card section 5.2, checked by ``checks.py``): ``r1..r6`` are the first two
COLUMNS of the TCP rotation matrix, ``[c1; c2]``, and ``c3 = c1 x c2``. Quaternions here are wxyz,
as the dataset's ``taccap_extrinsics.json`` stores them.
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def rot6d_columns(r6):
    "``(..., 6)`` -> ``(c1, c2)``, each ``(..., 3)``: the stored first and second rotation columns."
    r6 = np.asarray(r6, dtype=np.float64)
    return r6[..., 0:3], r6[..., 3:6]


def rot6d_to_matrix(r6):
    "``(..., 6)`` -> ``(..., 3, 3)`` with columns ``c1, c2, c1 x c2`` (no re-orthonormalisation)."
    c1, c2 = rot6d_columns(r6)
    return np.stack([c1, c2, np.cross(c1, c2)], axis=-1)


def matrix_to_rot6d(matrix):
    "``(..., 3, 3)`` -> ``(..., 6)``: the first two columns, the inverse of :func:`rot6d_to_matrix`."
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def rot6d_residuals(r6):
    "Per row: ``(| |c1| - 1 |, | |c2| - 1 |, |c1 . c2|)``, the three ways a stored 6D can fail to be a rotation."
    c1, c2 = rot6d_columns(r6)
    return (np.abs(np.linalg.norm(c1, axis=-1) - 1.0), np.abs(np.linalg.norm(c2, axis=-1) - 1.0),
            np.abs(np.sum(c1 * c2, axis=-1)))


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_matrix(rpy):
    "URDF ``rpy`` (fixed-axis roll, pitch, yaw) -> rotation matrix ``Rz(y) Ry(p) Rx(r)``."
    roll, pitch, yaw = (float(v) for v in rpy)
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def quat_wxyz_to_matrix(q):
    "Unit quaternion (w, x, y, z) -> rotation matrix; the input is normalised first."
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def transform(xyz, rotation=None):
    "4x4 homogeneous transform from a translation and an optional 3x3 rotation."
    out = np.eye(4)
    if rotation is not None:
        out[:3, :3] = rotation
    out[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return out


def rotation_angle(matrix):
    "``(..., 3, 3)`` -> rotation angle(s) in radians, robust near 0 and pi."
    matrix = np.asarray(matrix, dtype=np.float64)
    cos = (np.trace(matrix, axis1=-2, axis2=-1) - 1.0) / 2.0
    # sin from the skew part keeps precision at small angles where arccos(cos) loses it.
    skew = np.stack([matrix[..., 2, 1] - matrix[..., 1, 2], matrix[..., 0, 2] - matrix[..., 2, 0],
                     matrix[..., 1, 0] - matrix[..., 0, 1]], axis=-1)
    sin = np.linalg.norm(skew, axis=-1) / 2.0
    return np.arctan2(sin, np.clip(cos, -1.0, 1.0))


def log_so3(matrix):
    "``(..., 3, 3)`` -> rotation vectors ``(..., 3)`` (axis x angle). Accurate for angles below ~3 rad."
    matrix = np.asarray(matrix, dtype=np.float64)
    angle = rotation_angle(matrix)
    skew = np.stack([matrix[..., 2, 1] - matrix[..., 1, 2], matrix[..., 0, 2] - matrix[..., 2, 0],
                     matrix[..., 1, 0] - matrix[..., 0, 1]], axis=-1)
    sin = np.sin(angle)
    scale = np.where(np.abs(sin) > 1e-9, angle / (2.0 * np.where(np.abs(sin) > 1e-9, sin, 1.0)), 0.5)
    return skew * scale[..., None]


def read_stl(path):
    "Binary STL -> ``(n_triangles, 3, 3)`` float64 vertices (the master meshes are binary, in metres)."
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError(f"{path}: too short for a binary STL")
    count = struct.unpack("<I", data[80:84])[0]
    if len(data) < 84 + 50 * count:
        raise ValueError(f"{path}: header says {count} triangles, file holds fewer (ASCII STL is not supported)")
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data[84:84 + 50 * count], dtype=record)["v"].astype(np.float64)


def parse_urdf(path):
    """A URDF's tree: ``{"links": {name: [visual mesh, ...]}, "joints": {child: joint}}``.

    A visual is ``{"mesh": relative path, "origin": 4x4}``; a joint is ``{"name", "type", "parent",
    "child", "origin": 4x4, "axis", "lower", "upper", "mimic": (joint, multiplier, offset) | None}``.
    """
    root = ET.parse(path).getroot()

    def origin(element):
        node = element.find("origin")
        if node is None:
            return np.eye(4)
        xyz = [float(v) for v in node.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in node.get("rpy", "0 0 0").split()]
        return transform(xyz, rpy_matrix(rpy))

    links = {}
    for link in root.findall("link"):
        visuals = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is not None:
                visuals.append({"mesh": mesh.get("filename"), "origin": origin(visual), "name": visual.get("name")})
        links[link.get("name")] = {"visuals": visuals, "collisions": len(link.findall("collision")),
                                   "inertial": link.find("inertial") is not None}
    joints = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        mimic = joint.find("mimic")
        axis = joint.find("axis")
        joints[joint.find("child").get("link")] = {
            "name": joint.get("name"), "type": joint.get("type"), "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"), "origin": origin(joint),
            "axis": np.array([float(v) for v in (axis.get("xyz") if axis is not None else "1 0 0").split()]),
            "lower": float(limit.get("lower")) if limit is not None else None,
            "upper": float(limit.get("upper")) if limit is not None else None,
            "mimic": (mimic.get("joint"), float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0)))
            if mimic is not None else None}
    return {"name": root.get("name"), "links": links, "joints": joints}


def link_pose(urdf, link, root=None):
    "4x4 pose of ``link`` in ``root`` (default: the tree root) with every joint at zero."
    pose = np.eye(4)
    while link in urdf["joints"] and link != root:
        joint = urdf["joints"][link]
        pose = joint["origin"] @ pose
        link = joint["parent"]
    if root is not None and link != root:
        raise KeyError(f"{root} is not an ancestor")
    return pose


def axis_rotation(axis, angle):
    "Rotation by ``angle`` about the unit ``axis`` (Rodrigues)."
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
