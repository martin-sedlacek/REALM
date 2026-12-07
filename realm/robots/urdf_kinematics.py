"Forward kinematics of a URDF tree, from the file alone (numpy; no simulator)."

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from realm import plan_math as pm


def _rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _axis_angle(axis, angle):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + pm.matmul((1 - math.cos(angle)) * k, k)


class UrdfKinematics:
    "Forward kinematics of a URDF tree: 4x4 link poses in the root-link frame for given joint positions."

    def __init__(self, urdf_path):
        root = ET.parse(urdf_path).getroot()
        self.joints = {}
        self.parent_joint = {}
        def floats(text):
            return [float(v) for v in text.split()]

        for joint in root.findall("joint"):
            origin = joint.find("origin")
            xyz = floats(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0")
            rpy = floats(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0")
            axis = joint.find("axis")
            limit = joint.find("limit")
            info: dict = {
                "name": joint.get("name"),
                "type": joint.get("type"),
                "parent": joint.find("parent").get("link"),
                "child": joint.find("child").get("link"),
                "origin": self._transform(_rpy_matrix(*rpy), xyz),
                "axis": np.array(floats(axis.get("xyz") if axis is not None else "1 0 0")),
                "limit": ((float(limit.get("lower", "nan")), float(limit.get("upper", "nan")))
                          if limit is not None else None),
            }
            self.joints[info["name"]] = info
            self.parent_joint[info["child"]] = info
        children = set(self.parent_joint)
        self.links = [link.get("name") for link in root.findall("link")]
        roots = [link for link in self.links if link not in children]
        assert len(roots) == 1, f"{urdf_path}: expected one root link, found {roots}"
        self.root = roots[0]

    @staticmethod
    def _transform(rotation, translation):
        out = np.eye(4)
        out[:3, :3] = rotation
        out[:3, 3] = translation
        return out

    def link_pose(self, link, joint_positions=None):
        "4x4 pose of `link` in the root-link frame."
        joint_positions = joint_positions or {}
        chain = []
        while link in self.parent_joint:
            joint = self.parent_joint[link]
            chain.append(joint)
            link = joint["parent"]
        pose = np.eye(4)
        for joint in reversed(chain):
            q = float(joint_positions.get(joint["name"], 0.0))
            motion = np.eye(4)
            if joint["type"] == "prismatic":
                motion[:3, 3] = joint["axis"] * q
            elif joint["type"] in ("revolute", "continuous"):
                motion[:3, :3] = _axis_angle(joint["axis"], q)
            pose = pm.matmul(pm.matmul(pose, joint["origin"]), motion)
        return pose

    def pose_in(self, link, frame, joint_positions=None):
        "4x4 pose of `link` expressed in `frame`."
        return pm.matmul(pm.inv(self.link_pose(frame, joint_positions)), self.link_pose(link, joint_positions))
