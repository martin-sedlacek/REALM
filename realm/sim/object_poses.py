"Task-object poses, joint positions and world boxes of a shared-engine scene (``ObjectPoses``)."

from __future__ import annotations

import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics

from realm.sim.arrays import N, T, from_lab, lab_q, snapshot_tensors
from realm.geometry import checked_poses, quat_mul_wxyz, quat_to_matrix_wxyz, transformed_bounds
from realm.sim.shared_backend import current_stage
from realm.sim.scene_constants import DEFAULT_OBJECT_BOX
from realm.sim.step_rules import FLOOR_CLEARANCE, TABLE_CLEARANCE
from realm.sim.shared_twins import prim_pose

#: The wxyz quaternion an unusable object pose is converted with (``checked_poses``); its env ends PHYSICS_NAN.
IDENTITY_WXYZ = (1.0, 0.0, 0.0, 0.0)
#: A cylinder / sphere is sampled on rings of this many points; a mesh on at most MAX_MESH_POINTS vertices.
RING_POINTS, MAX_MESH_POINTS = 24, 400
_UNIT_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def _root_rotation(obj):
    "An articulated object's root-link rotation in its box frame (identity for anything else)."
    return quat_to_matrix_wxyz((obj.articulated or {}).get("root_quat", (1.0, 0.0, 0.0, 0.0)))


def torso_to_env(T_base_torso, p_torso):
    "A torso-frame point -> the env's local frame (robot base at the env origin)."
    return (T_base_torso @ np.r_[np.asarray(p_torso, float), 1.0])[:3]


def geometry_points(stage, root_path):
    """(P, 3) an object's geometry as points in the frame of its prim ``root_path``, the prim's own (spawn) scale
    applied; None without geometry. What both scorers' object boxes are made of (the shared engine's ``object_aabb``,
    DROID's ``ObjectStateReader`` geometry): every gprim under the prim, colliders and render meshes (a mesh's convex
    hull, SDF or decomposition shares its lowest point up to the approximation), but no hidden helper that does not
    collide; a mesh at most MAX_MESH_POINTS of its vertices, a cylinder / capsule / sphere on rings."""
    root = stage.GetPrimAtPath(root_path)
    if not root:
        return None
    # Instanced packages are read through their proxies (mass.py, spawn_normalize.py walk them the same way).
    gprims = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim) and p.IsActive()
              and not (UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide and not (
                  p.HasAPI(UsdPhysics.CollisionAPI)
                  and p.GetAttribute("physics:collisionEnabled").Get() is not False))]
    # (a guide prim that does not collide is hidden helper geometry: the REALM bottle's foot)
    if not gprims:
        return None
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    pts = []
    ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False)])
    for p in gprims:
        if p.IsA(UsdGeom.Mesh):
            v = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
        elif p.IsA(UsdGeom.Cube):
            h = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
            v = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], float)
        elif p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule):
            g = UsdGeom.Cylinder(p) if p.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(p)
            r, hh = g.GetRadiusAttr().Get(), g.GetHeightAttr().Get() / 2
            axis = "XYZ".index(g.GetAxisAttr().Get() or "Z")
            v = np.concatenate([np.insert(ring * r, axis, z, axis=1) for z in (-hh, hh)])
        elif p.IsA(UsdGeom.Sphere):
            r = UsdGeom.Sphere(p).GetRadiusAttr().Get()
            v = np.concatenate([np.insert(ring * r, k, 0.0, axis=1) for k in range(3)])
        else:
            continue
        if not len(v):
            continue
        v = v[np.linspace(0, len(v) - 1, min(len(v), MAX_MESH_POINTS)).astype(int)]
        m, _ = cache.ComputeRelativeTransform(p, root)
        pts.append((np.c_[v, np.ones(len(v))] @ np.array(m))[:, :3])
    if not pts:
        return None
    # the spawn scale sits on the root prim itself (not in the relative transforms)
    M = np.array(UsdGeom.Xformable(root).GetLocalTransformation())
    return np.concatenate(pts) * np.linalg.norm(M[:3, :3], axis=1)


class ObjectPoses:
    """Task-object poses, joint positions and world boxes, cached until the next step or write (:meth:`invalidate`)."""

    def __init__(self, scene, objects, frames):
        """``frames``: the scene's ``num_envs``, ``origins``, torso transforms, table / floor heights and device."""
        self.scene, self.objects = scene, objects
        self.num_envs, self.origins = frames.num_envs, frames.origins
        self.T_base_torso, self.T_torso_base = frames.T_base_torso, frames.T_torso_base
        self.table_z_in_torso, self.floor_z, self.device = frames.table_z_in_torso, frames.floor_z, frames.device
        self._pts_cache = {}  # name -> local geometry points (object_aabb)
        self._pose_cache = None
        self.joint_snapshot = None
        self.pose_faults = np.zeros(self.num_envs, bool)   # envs whose last object pose read was unusable
        self._aabb_cache = {}
        self._nominal_quats = {}  # name -> the spawn orientation (wxyz) a pose write keeps

    def invalidate(self):
        self._pose_cache = None
        self.joint_snapshot = None
        self._aabb_cache.clear()

    def cache_object_poses(self, extra=None):
        # Isaac Lab 3.0.0: base_rigid_object_data.py:679; base_articulation_data.py:1358.
        # VERIFY-IN-CONTAINER: one packed transfer, invalidated before every physics/write step.
        names = list(self.objects)
        self._aabb_cache.clear()
        fields = {name: self.scene[self.objects[name].key].data.root_pose_w for name in names}
        fields.update(extra or {})
        snapshot = snapshot_tensors(fields)
        self._pose_cache, self.pose_faults = {}, np.zeros(self.num_envs, bool)
        for name in names:
            self._pose_cache[name] = self._checked(snapshot[name][:, :3], from_lab(snapshot[name][:, 3:7]))
        for name, obj in self.objects.items():
            if obj.twin is not None:
                self._pose_cache[name] = prim_pose(obj, *self._pose_cache[name])
        return snapshot

    def _checked(self, positions, quats_wxyz):
        "An object's pose as read, through ``checked_poses``; an unusable env joins ``pose_faults``."
        positions, quats_wxyz, faults = checked_poses(positions, quats_wxyz, IDENTITY_WXYZ)
        self.pose_faults |= faults
        return positions, quats_wxyz

    def torso_to_env(self, p_torso):
        return torso_to_env(self.T_base_torso, p_torso)

    def joint_pos(self, name, joint):
        "An articulated object's joint position (N,), in its native unit (deg / m)."
        asset, obj = self.scene[self.objects[name].key], self.objects[name]
        q = N(asset.data.joint_pos)[:, asset.joint_names.index(joint)]
        return np.degrees(q) if obj.articulated["joints"][joint]["type"] == "revolute" else q

    def to_torso(self, p_world, i):
        p = np.asarray(p_world, float) - self.origins[i]
        return (self.T_torso_base @ np.r_[p, 1.0])[:3]

    def object_pose_torso(self, name):
        "(N, 3) box centres in the torso frame."
        lo_hi = self.object_aabb(name)
        return np.stack([self.to_torso(lo_hi[i].mean(0), i) for i in range(self.num_envs)])

    def set_object_pose_torso(self, name, env_i, xy, yaw=None, z_floor=False, z_table=False):
        self.invalidate()
        info = self.objects[name]
        obj = self.scene[info.key]
        envs = list(range(self.num_envs)) if env_i is None else [env_i]
        default = T(obj.data.default_root_pose)
        if name not in self._nominal_quats:
            self._nominal_quats[name] = from_lab(N(default[0, 3:7]))
        q_nom = self._nominal_quats[name]
        st = default.new_empty((len(envs), 7))
        c = np.asarray(info.centre_offset, float)
        b = info.spec.get("bounding_box") or DEFAULT_OBJECT_BOX
        current_z = None if z_floor or z_table else self.object_pose_torso(name)[:, 2]
        positions = []
        q = q_nom if yaw is None else np.array(quat_mul_wxyz(
            np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), q_nom))
        R = quat_to_matrix_wxyz(q)
        for i in envs:
            if z_floor:
                z = self.floor_z - self.T_base_torso[2, 3] + float(b[2]) / 2 + FLOOR_CLEARANCE
            elif z_table:
                z = self.table_z_in_torso + float(b[2]) / 2 + TABLE_CLEARANCE
            else:
                z = current_z[i]
            centre_env = self.torso_to_env([xy[0], xy[1], z])
            positions.append(centre_env - R @ c)
        ids = torch.tensor(envs, device=st.device)
        st[:, :3] = st.new_tensor(np.asarray(positions)) + self.scene.env_origins[ids]
        st[:, 3:7] = st.new_tensor(lab_q(q))
        # Isaac Lab 3.0.0: base_rigid_object.py:185; base_articulation.py:997.
        # VERIFY-IN-CONTAINER: selected-env pose batch and broadcast nominal orientation.
        obj.write_root_pose_to_sim_index(root_pose=st, env_ids=ids)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=st.device), env_ids=ids)
        self.invalidate()

    def object_pose(self, name):
        "(pos (N,3), quat wxyz (N,4)) in the world frame (an articulated object's: its root link's)."
        if self._pose_cache is not None:
            return self._pose_cache[name]
        d = self.scene[self.objects[name].key].data
        pose = self._checked(N(d.root_pos_w), from_lab(N(d.root_quat_w)))
        if self.objects[name].twin is not None:
            return prim_pose(self.objects[name], *pose)
        return pose

    def local_points(self, name):
        """The object's real geometry as points in its root frame, spawn scale applied (cached; :func:`geometry_points`)."""
        if name not in self._pts_cache:
            self._pts_cache[name] = geometry_points(current_stage(), f"/World/envs/env_0/{self.objects[name].key}")
        return self._pts_cache[name]

    def object_aabb(self, name, pose=None):
        """World-frame axis-aligned boxes (N, 2, 3) from the object's local box and its pose."""
        cached = pose is None
        if cached and name in self._aabb_cache:
            return self._aabb_cache[name]
        pos, quat = self.object_pose(name) if pose is None else pose
        info = self.objects[name]
        P = None if info.is_articulation else self.local_points(name)
        if P is None:
            P = self._pts_cache.get(name)
            if P is None:
                corners = _UNIT_CORNERS * np.asarray(info.half_extents, float)
                P = corners @ _root_rotation(info) + np.asarray(info.centre_offset, float)
                self._pts_cache[name] = P
        bounds = transformed_bounds(P, pos, quat)
        if cached:
            self._aabb_cache[name] = bounds
        return bounds
