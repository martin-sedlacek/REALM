"""The volume a robot occupies at a posture, one box per link (``occupancy/<asset>.json``); numpy / scipy only."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm

DIRECTORY = Path(__file__).resolve().parent / "occupancy"


def shared_occupancy_name(robot) -> str:
    return Path(str(robot.usd_path)).stem


def droid_occupancy_name(definition) -> str:
    stem = Path(str(definition.usd_path)).stem
    return "__".join([stem, *(str(value) for _, value in sorted(dict(definition.variants).items()))])


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    path = DIRECTORY / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no measured occupancy for robot asset {name!r}: run "
                                "python -m tooling.robots.measure_occupancy in the container")
    return json.loads(path.read_text())


def pose_matrix(position=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    out[:3, 3] = position
    return out


def joint_value(positions: dict, name: str) -> float:
    """A joint's position from an Isaac Lab style ``{name or regex: value}`` table (missing: 0)."""
    if name in positions:
        return float(positions[name])
    for pattern, value in positions.items():
        if re.fullmatch(pattern, name):
            return float(value)
    return 0.0


def link_poses(model: dict, joint_positions: dict, root=None, joint_frames: dict | None = None) -> dict:
    "{link: 4x4 pose}; ``joint_frames`` (``RobotDefinition.joint_frame_overrides``, ``rot`` xyzw) override parents."
    root = np.eye(4) if root is None else np.asarray(root, float)
    joints = {joint["child"]: joint for joint in model["joints"]}
    frames = joint_frames or {}
    poses: dict = {}

    def pose(link):
        if link in poses:
            return poses[link]
        joint = joints.get(link)
        if joint is None:
            poses[link] = root
            return root
        override = frames.get(joint["path"])
        parent_frame = (pose_matrix(override["pos"], override["rot"]) if override
                        else pose_matrix(joint["pos0"], joint["rot0"]))
        motion = np.eye(4)
        if joint["type"] != "fixed":
            axis = np.eye(3)["XYZ".index(joint["axis"])]
            value = joint_value(joint_positions, joint["name"])
            if joint["type"] == "revolute":
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            else:
                motion[:3, 3] = axis * value
        poses[link] = pm.matmul(pm.matmul(pm.matmul(pose(joint["parent"]), parent_frame), motion),
                                pm.inv(pose_matrix(joint["pos1"], joint["rot1"])))
        return poses[link]

    for link in model["links"]:
        pose(link)
    return poses


def boxes(model: dict, poses: dict) -> list:
    "Oriented boxes ``dict(name, pose, lower, upper, cells, cell_m)`` per link; ``cells``: surface cubes, link frame."
    size = float(model["cell_m"])
    return [dict(name=name, pose=poses[name], lower=np.asarray(bounds["lower"], float),
                 upper=np.asarray(bounds["upper"], float), cell_m=size,
                 cells=(np.asarray(bounds["cells"], float).reshape(-1, 3) + 0.5) * size)
            for name, bounds in model["links"].items() if bounds is not None]


def rigid_group(model: dict, link: str) -> frozenset:
    """``link`` and every link fixed to it: the assembly a camera mounted on ``link`` belongs to."""
    group, grown = {link}, True
    while grown:
        grown = False
        for joint in model["joints"]:
            if joint["type"] == "fixed" and (joint["parent"] in group) != (joint["child"] in group):
                group |= {joint["parent"], joint["child"]}
                grown = True
    return frozenset(group)


def transformed(box_list, transform) -> list:
    transform = np.asarray(transform, float)
    return [dict(box, pose=pm.matmul(transform, box["pose"])) for box in box_list]


def translated(box_list, offset) -> list:
    shift = np.eye(4)
    shift[:3, 3] = offset
    return transformed(box_list, shift)
