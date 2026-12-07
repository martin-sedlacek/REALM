"""DROID object frames on numpy (host): plan AABB centre (xyzw) <-> spawned prim origin <-> view body."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def scaled_offset(spec, origin_offset):
    """The spec's native origin offset (or ``origin_offset`` when given), scaled; None without one."""
    offset = spec.native_origin_offset if origin_offset is None else origin_offset
    return None if offset is None else np.asarray(spec.scale, float) * np.asarray(offset, float)


def prim_origin(spec, origin_offset=None) -> np.ndarray:
    """Env-frame prim origin: the AABB centre minus the rotated, scaled native (or ``origin_offset``) offset."""
    centre = np.asarray(spec.position, float)
    offset = scaled_offset(spec, origin_offset)
    if offset is None:
        return centre
    return centre - Rotation.from_quat(spec.orientation).apply(offset)


def aabb_centre(spec, prim_pos, quat_xyzw, origin_offset=None) -> np.ndarray:
    """The inverse of :func:`prim_origin` for a live prim pose."""
    pos = np.asarray(prim_pos, float)
    offset = scaled_offset(spec, origin_offset)
    if offset is None:
        return pos
    return pos + Rotation.from_quat(quat_xyzw).apply(offset)


def aabb_bounds(centre, extent, quat_xyzw) -> tuple:
    """Axis-aligned bounds of an ``extent`` box rotated by ``quat`` about ``centre``."""
    half = np.abs(Rotation.from_quat(quat_xyzw).as_matrix()) @ (0.5 * np.asarray(extent, float))
    centre = np.asarray(centre, float)
    return centre - half, centre + half


def articulation_prim_pose(spec, root_pos, root_quat_xyzw, root_link_offset) -> tuple:
    """Prim-origin pose from the live pose of the view's body: ``prim = body * inv(local)``, local ``root_link_offset``."""
    pos = np.asarray(root_pos, float)
    quat = np.asarray(root_quat_xyzw, float)
    if root_link_offset is None:
        return pos, quat
    t_local, q_local = root_link_offset
    r_prim = Rotation.from_quat(quat) * Rotation.from_quat(q_local).inv()
    offset = np.asarray(spec.scale, float) * np.asarray(t_local, float)
    return pos - r_prim.apply(offset), r_prim.as_quat()


def view_root_pose(spec, origin_offset, body_offset) -> tuple:
    """(position, quat xyzw), env frame, putting the view body where the plan puts the asset: ``body = prim * local``."""
    pos = prim_origin(spec, origin_offset)
    if body_offset is None:
        return pos, spec.orientation
    t_local, q_local = body_offset
    r_prim = Rotation.from_quat(spec.orientation)
    offset = np.asarray(spec.scale, float) * np.asarray(t_local, float)
    return pos + r_prim.apply(offset), (r_prim * Rotation.from_quat(q_local)).as_quat()
