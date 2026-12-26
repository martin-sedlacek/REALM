"""Measure link frames from USD joint definitions without starting a simulator."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _frame(pos, quat):
    "4x4 transform of a USD joint-local position and ``Gf.Quat``."
    transform = np.eye(4)
    transform[:3, 3] = pos
    transform[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    return transform


def _joint_frames(joint):
    "(body0-side frame, inverse of the body1-side frame) of a ``UsdPhysics.Joint``."
    return (_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
            np.linalg.inv(_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())))


def _joint_axis(prim):
    return np.eye(3)["XYZ".index(prim.GetAttribute("physics:axis").Get())]


def _motion(revolute: bool, axis, value):
    "4x4 joint motion: a rotation about ``axis`` (revolute) or a translation along it."
    motion = np.eye(4)
    if revolute:
        motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
    else:
        motion[:3, 3] = axis * value
    return motion


def link_poses(path, positions):
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    joints = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            children = joint.GetBody1Rel().GetTargets()
            if children and joint.GetBody0Rel().GetTargets():
                joints[str(children[0])] = joint

    cache = {}

    def pose(link):
        if link in cache:
            return cache[link]
        if link not in joints:
            return np.eye(4)
        joint = joints[link]
        prim = joint.GetPrim()
        motion = np.eye(4)
        if not prim.IsA(UsdPhysics.FixedJoint):
            motion = _motion(prim.IsA(UsdPhysics.RevoluteJoint), _joint_axis(prim),
                             positions.get(prim.GetName(), 0.0))
        before, after = _joint_frames(joint)
        cache[link] = pose(str(joint.GetBody0Rel().GetTargets()[0])) @ before @ motion @ after
        return cache[link]

    return {prim.GetName(): pose(str(prim.GetPath()))
            for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}

