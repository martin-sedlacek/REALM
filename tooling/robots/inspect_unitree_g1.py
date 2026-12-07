"""Measure the official G1 joint layout, limits and reset geometry on the CPU."""

from __future__ import annotations

import hashlib
import json

import numpy as np


def measure():
    from pxr import Usd, UsdPhysics

    from realm.assets.usd_kinematics import link_poses
    from realm.robots.unitree_g1 import ASSETS, ROBOTS, config

    path = ASSETS / config()["asset"]
    stage = Usd.Stage.Open(str(path))
    joints = {
        p.GetName(): p
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.Joint) and not p.IsA(UsdPhysics.FixedJoint)
    }
    fingers = {
        name: [
            UsdPhysics.PrismaticJoint(prim).GetLowerLimitAttr().Get(),
            UsdPhysics.PrismaticJoint(prim).GetUpperLimitAttr().Get(),
        ]
        for name, prim in joints.items()
        if "hand_Joint" in name
    }
    positions = dict.fromkeys(joints, 0.0)
    positions.update({name: limits[1] for name, limits in fingers.items()})
    robot = ROBOTS["G1_unitree"]()
    positions.update(robot.canonical_to_joint_targets(robot.start_canonical()))  # the reset (start) pose
    poses = link_poses(path, positions)
    torso = poses["torso_link"]
    hands = [
        (np.linalg.inv(torso) @ poses[f"{side}_hand_{link}"])[:3, 3].tolist()
        for side in ("left", "right")
        for link in ("Link1_3", "Link2_3", "base_link")
    ]
    return dict(
        asset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        joints=sorted(joints),
        finger_limits=fingers,
        torso_pose=torso.tolist(),
        hands_in_torso=hands,
    )


if __name__ == "__main__":
    from realm.robots.unitree_g1 import CONFIG

    (CONFIG / "measured.json").write_text(json.dumps(measure(), indent=2) + "\n")
