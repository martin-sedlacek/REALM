"""FROZEN: the shared engine's retired scalar scoring read, the reference for tests/test_packed_scoring.py.

Copied verbatim from main cd6df87 (``TaskEnv.score_snapshot``, ``ObjectPoses.object_aabb`` and
``PhysicsEdits.belt_drive`` with ``--perf vectorized_scoring`` off), when the packed read became the only path.
DO NOT EDIT: a change here changes what "equal to the scalar path" means. Only the module lookups at the top of
each function differ from the original, which resolved those names as module globals of the shared scene package (now realm.sim.shared_*), and
(d2 commit 4, one scorer class) the spec's facts are the scorer's ``facts`` and the extras ``lazy_extras(facts, ...)``;
(d2 commit 5, one env class) it is ``SharedReader.score_snapshot``: the scorer is ``self.scorer``, the step ``self.env.t``.

Not counted by the quality ratchet or coverage: both measure realm/ only.
"""
from __future__ import annotations

import sys

import numpy as np

from realm.geometry import quat_to_matrix_wxyz


def scalar_object_aabb(self, name, pose=None):
    """World-frame axis-aligned boxes (N, 2, 3) from the object's local box and its pose."""
    objects = sys.modules["realm.sim.object_poses"]
    _UNIT_CORNERS, _root_rotation = objects._UNIT_CORNERS, objects._root_rotation
    pos, quat = self.object_pose(name) if pose is None else pose
    info = self.objects[name]
    P = None if info.is_articulation else self.local_points(name)
    if P is not None:
        out = np.zeros((self.num_envs, 2, 3))
        for i in range(self.num_envs):
            W = P @ quat_to_matrix_wxyz(quat[i]).T + pos[i]
            out[i, 0], out[i, 1] = W.min(0), W.max(0)
        return out
    corners = _UNIT_CORNERS * np.asarray(info.half_extents, float)
    R_root = _root_rotation(info)
    off = np.asarray(info.centre_offset, float)
    out = np.zeros((self.num_envs, 2, 3))
    for i in range(self.num_envs):
        R = quat_to_matrix_wxyz(quat[i])
        c = corners @ (R @ R_root.T).T + pos[i] + R @ off
        out[i, 0], out[i, 1] = c.min(0), c.max(0)
    return out


def scalar_score_snapshot(self):
    "What the rubric reads this control step (``Rubric.update``)."
    env = sys.modules["realm.environments.env"]
    N, T, torch, P = env.N, env.T, env.torch, env.P
    CONTACT_FORCE_EPS, SharedSnapshot = env.CONTACT_FORCE_EPS, env.SharedSnapshot
    r = self.scorer.facts
    main_pose = main_box = target_pose = target_box = main_contact = None
    if r.main:
        main_pose = self.object_pose(r.main)
        if r.reads_main_box:
            main_box = self.object_aabb(r.main, main_pose)
    if r.target:
        target_pose = self.object_pose(r.target)
        if r.reads_target_box:
            target_box = self.object_aabb(r.target, target_pose)
    links = [ln for side in self.hand_links.values() for ln in side]
    forces = N(torch.stack([self.contact_forces(f"contact_{ln}") for ln in links]))
    flags = P.contact(np.linalg.norm(forces[:, :, 0], axis=-1), CONTACT_FORCE_EPS)
    if "contact_main" in self.scene.keys():
        f = N(self.contact_forces("contact_main"))
        main_contact = P.contact(np.linalg.norm(f[:, 0], axis=-1), CONTACT_FORCE_EPS)
    fluid_counts = self.fluid.counts() if self.fluid is not None else None
    hinge_q = self.joint_pos(r.artic, r.hinge["joint"]) if r.hinge else None
    toggle_q = self.joint_pos(r.artic, r.toggle["joint"]) if r.toggle else None
    body_pos = N(T(self.art.data.body_pos_w)[:, self.tracked_hand_ids])
    fingers, offset = {}, 0
    for side, side_links in self.hand_links.items():
        fingers[side] = [body_pos[:, offset+k] for k in range(len(side_links[:2]))]
        offset += len(side_links[:2])
    poses, boxes = env.lazy_extras(r, self.object_pose, self.object_aabb, main_pose, target_pose)
    return SharedSnapshot(t=self.env.t, contact={ln: flags[k] for k, ln in enumerate(links)}, fingers=fingers,
                          main_pose=main_pose, main_box=main_box, target_pose=target_pose, target_box=target_box,
                          main_contact=main_contact, fluid_counts=fluid_counts, hinge_q=hinge_q,
                          toggle_q=toggle_q, poses=poses, boxes=boxes)


def scalar_belt_drive(self):
    physics = sys.modules["realm.sim.shared_physics"]
    T, torch, conveyor_mask = physics.T, physics.torch, physics.conveyor_mask
    b = self.belt
    for name, info in self.objects.items():
        if info.is_articulation or info.spec.get("fixed_base"):
            continue
        box = self.poses.object_aabb(name)
        obj = self.scene[info.key]
        ids = np.flatnonzero(conveyor_mask(box, self.origins, b)).tolist()
        if ids:
            vel = T(obj.data.root_vel_w).clone()
            vel[ids, 0], vel[ids, 1] = float(b["v"][0]), float(b["v"][1])
            t = torch.tensor(ids, device=vel.device)
            obj.write_root_velocity_to_sim_index(root_velocity=vel[ids], env_ids=t)
