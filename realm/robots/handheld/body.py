"""The handheld pair's articulation as data: bodies, joints and shapes, one source for the USD the simulator spawns
(``realm.sim.handheld_usd``) and for the occupancy the planner keeps objects out of.

The articulation (README, *Spawning*): one fixed root body ``hands_root`` at the env origin; per side the chain
``<side>_hand_{x, y, z}`` (prismatic along the torso axes, zero at the torso origin), ``<side>_hand_{yaw, pitch,
roll}`` (revolute about z, y', x'', meeting at the TCP; :mod:`realm.robots.handheld.frames`), a fixed mount to the
device's base link and the two finger joints of the spec. Device links and joints are prefixed ``<side>_``.

Host-only; plan-reachable values use :mod:`realm.plan_math`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from realm import plan_math as pm
from realm.robots.handheld.frames import (CHAIN_JOINTS, SIDES, TCP_TO_END, chain_joint_names, compose, invert,
                                          matrix_pose, pose_matrix)
from realm.robots.handheld.jaw import JawModel
from realm.robots.handheld.spec import shape_bounds

ROOT_LINK = "hands_root"
#: Mass [kg] and inertia [kg m^2] of each virtual chain link (MuJoCo and PhysX need positive bodies).
VIRTUAL_LINK_MASS_KG = 0.01
VIRTUAL_LINK_INERTIA = 1e-5
CHAIN_LINKS = len(CHAIN_JOINTS)
#: The occupancy grid's cell [m] (the measured robots' cell).
CELL_M = 0.02
#: The chain joints' axes in their joint frames.
CHAIN_AXES = ("X", "Y", "Z", "Z", "Y", "X")


@dataclass(frozen=True)
class Body:
    name: str
    mass_kg: float
    com: tuple
    inertia: tuple            # (ixx, iyy, izz, ixy, ixz, iyz) about the centre of mass
    collision: tuple = ()
    visual: tuple = ()
    visual_fallback: Optional[str] = None


@dataclass(frozen=True)
class Joint:
    """``pos0`` / ``rot0`` (xyzw): the joint frame in the parent body; ``pos1`` / ``rot1``: in the child body (USD
    ``localPos0/1``, ``localRot0/1``); ``axis`` a joint-frame axis; ``limit`` (lower, upper) or None (unlimited)."""
    name: str
    type: str
    parent: str
    child: str
    axis: str
    pos0: tuple
    rot0: tuple
    pos1: tuple = (0.0, 0.0, 0.0)
    rot1: tuple = (0.0, 0.0, 0.0, 1.0)
    limit: Optional[tuple] = None
    role: str = "chain"       # chain | mount | finger


def link_name(side: str, name: str) -> str:
    return f"{side}_{name}"


def _axis_frame(axis) -> np.ndarray:
    "A rotation whose x axis is ``axis`` (unit): the joint frame of a finger joint."
    x = np.asarray(axis, float)
    helper = np.array([0.0, 0.0, 1.0]) if abs(float(x[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    y = np.cross(helper, x)
    y = y / pm.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _finger_frames(joint):
    "(T_BJ, T_CJ): the finger joint's frame in the base link and in the finger link."
    origin = pose_matrix(joint.origin.position, joint.origin.quat_xyzw)
    frame = np.eye(4)
    frame[:3, :3] = _axis_frame(joint.axis)
    frame[:3, 3] = joint.origin.position
    return frame, compose(invert(origin), frame)


def _motion(kind, value) -> np.ndarray:
    "A joint's motion along / about its frame's x axis."
    out = np.eye(4)
    if kind == "prismatic":
        out[0, 3] = value
    else:
        c, s = pm.cos(value), pm.sin(value)
        out[1:3, 1:3] = [[c, -s], [s, c]]
    return out


def device_link_poses(spec, opening, hand="left") -> dict:
    "{device link: 4x4 in B} of ``hand`` at a jaw ``opening`` [m] (the map's finger values)."
    q = JawModel(spec).joint_targets(opening)
    out = {spec.base_link: np.eye(4)}
    for side, joint in spec.jaw_joints_of(hand).items():
        frame, in_child = _finger_frames(joint)
        out[joint.child] = compose(frame, _motion(spec.jaw.type, float(q[side])), invert(in_child))
    return out


def mount_in_end(spec) -> np.ndarray:
    "The device base link ``B`` in the chain end frame ``E``: ``T_EB = T_TE^-1 T_BT^-1``."
    tcp_to_end = np.eye(4)
    tcp_to_end[:3, :3] = TCP_TO_END
    return compose(invert(tcp_to_end), invert(spec.tcp.matrix()))


def _xyzw(rotation) -> tuple:
    return tuple(float(v) for v in matrix_pose(np.block([[np.asarray(rotation), np.zeros((3, 1))],
                                                         [np.zeros((1, 3)), np.ones((1, 1))]]))[1])


def _virtual(name) -> Body:
    i = VIRTUAL_LINK_INERTIA
    return Body(name, VIRTUAL_LINK_MASS_KG, (0.0, 0.0, 0.0), (i, i, i, 0.0, 0.0, 0.0))


def layout(spec) -> tuple:
    "(bodies, joints) of the pair, root first, then per side the chain, the mount, the device and its fingers."
    bodies, joints = [_virtual(ROOT_LINK)], []
    half = spec.controller.workspace_half_extent_m
    torso = tuple(float(v) for v in spec.embodiment.torso_position)
    mount_pos, mount_rot = matrix_pose(mount_in_end(spec))
    for side in SIDES:
        names = chain_joint_names(side)
        parent = ROOT_LINK
        for k, (joint, axis) in enumerate(zip(names, CHAIN_AXES)):
            child = f"{joint}_link"
            bodies.append(_virtual(child))
            joints.append(Joint(joint, "prismatic" if k < 3 else "revolute", parent, child, axis,
                                torso if k == 0 else (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                                limit=(-half[k], half[k]) if k < 3 else None))
            parent = child
        base = link_name(side, spec.base_link)
        joints.append(Joint(link_name(side, "mount"), "fixed", parent, base, "X", tuple(mount_pos), tuple(mount_rot),
                            role="mount"))
        for name, link in spec.links_of(side).items():
            bodies.append(Body(link_name(side, name), link.mass_kg, link.com, link.inertia, link.collision,
                               link.visual, link.visual_fallback))
        for finger in spec.jaw_joints_of(side).values():
            frame, in_child = _finger_frames(finger)
            p0, r0 = matrix_pose(frame)
            p1, r1 = matrix_pose(in_child)
            joints.append(Joint(link_name(side, finger.name), spec.jaw.type, base, link_name(side, finger.child), "X",
                                tuple(p0), tuple(r0), tuple(p1), tuple(r1), tuple(finger.limit), role="finger"))
    return tuple(bodies), tuple(joints)


# --- occupancy -----------------------------------------------------------------------------------------------------

def _surface_cells(lower, upper, cell) -> list:
    "Indices of the grid cubes on the boundary layer of the box ``lower``..``upper`` (the measured models' cells)."
    lo = np.floor(np.asarray(lower) / cell).astype(int)
    hi = np.ceil(np.asarray(upper) / cell).astype(int) - 1
    hi = np.maximum(hi, lo)
    out = []
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                if i in (lo[0], hi[0]) or j in (lo[1], hi[1]) or k in (lo[2], hi[2]):
                    out.append([i, j, k])
    return out


def occupancy_model(spec) -> dict:
    """The pair in the format of ``realm/robots/occupancy/<asset>.json`` (``realm.robots.occupancy``), from the
    spec's collision shapes: per body its AABB and boundary cells; the joints with their frames."""
    bodies, joints = layout(spec)
    links = {}
    for body in bodies:
        if not body.collision:
            links[body.name] = None
            continue
        bounds = [shape_bounds(s) for s in body.collision]
        lower = np.min([b[0] for b in bounds], axis=0)
        upper = np.max([b[1] for b in bounds], axis=0)
        links[body.name] = dict(lower=[float(v) for v in lower], upper=[float(v) for v in upper],
                                cells=_surface_cells(lower, upper, CELL_M))
    return dict(asset=f"handheld_{spec.device}", variants={}, cell_m=CELL_M, sha256=None, links=links,
                joints=[dict(name=j.name, path=f"joints/{j.name}", type=j.type, axis=j.axis, parent=j.parent,
                             child=j.child, pos0=list(j.pos0), rot0=list(j.rot0), pos1=list(j.pos1),
                             rot1=list(j.rot1)) for j in joints])


def hand_points(spec, hand="left") -> np.ndarray:
    "Planning keep-out points of one hand in its TCP frame: both fingers' centres of mass at the stroke, the TCP."
    poses = device_link_poses(spec, spec.jaw.stroke_m, hand)
    to_tcp = invert(spec.tcp.matrix())
    points = []
    for side in SIDES:
        link = spec.jaw_joints_of(hand)[side].child
        pose = pm.matmul(to_tcp, poses[link])
        points.append(pm.matmul(pose[:3, :3], np.asarray(spec.links_of(hand)[link].com, float)) + pose[:3, 3])
    return np.asarray(points + [np.zeros(3)])

