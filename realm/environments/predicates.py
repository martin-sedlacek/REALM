"""Task predicates of both engines, pure numpy over leading axes; quaternions xyzw, DROID positions AABB centres."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm.config.shared import (
    CONTACT_FORCE_EPS,
    CONTAINER_FLOOR_TOL,
    CONTAINER_RIM_MARGIN,
    CONTAINER_WALL_MARGIN,
    FINGER_CLOSURE_EPS,
    FINGER_CLOSURE_FACTOR,
    GRIPPER_CLOSED_QPOS,
    GRIPPER_OPEN_QPOS,
    INSIDE_XY_SHRINK,
    JOINT_MOVE_THRESHOLD,
    JOINT_STAGE_THRESHOLDS,
    MOVE_CLOSE_DISTANCE,
    ON_TOP_Z_TOL,
    REACH_BY_TOUCH_TASK_TYPES,
    REACH_DISTANCE,
    ROTATED_THRESHOLD,
    SUPPORT_TOL_FRACTION,
    SUPPORT_TOL_MAX,
    SUPPORT_TOL_MIN,
    SWITCH_TOGGLE_FRACTION,
    UPRIGHT_MAX_TILT_DEG,
)
from realm.environments.spec import EnvState, ObjectState
from realm.geometry import quat_to_matrix_xyzw


def _out(value):
    """A 0-d result as a Python scalar; arrays unchanged."""
    if np.ndim(value) == 0:
        value = np.asarray(value).item()
    return value


def _f(x):
    return np.asarray(x, float)


def contact(force, eps: float = CONTACT_FORCE_EPS):
    """Contact flags: force magnitude(s) above ``eps``."""
    return _out(_f(force) > eps)


def grasping(finger_contact, touching=True, closure=None,
             closure_factor: float = FINGER_CLOSURE_FACTOR):
    """GRASP: every finger and some link touching, and closed past ``closure_factor`` when ``closure`` is given."""
    held = np.all(np.asarray(finger_contact, bool), axis=-1) & np.asarray(touching, bool)
    if closure is not None:
        held = held & (_f(closure) > closure_factor + FINGER_CLOSURE_EPS)
    return _out(held)


def is_touching(state: EnvState, name: str, eps: float = CONTACT_FORCE_EPS) -> bool:
    """Any robot link's filtered contact force on ``name`` exceeds ``eps``."""
    return contact(state.robot_contact_force.get(name, 0.0), eps)


def finger_contacts(state: EnvState, name: str, eps: float = CONTACT_FORCE_EPS) -> np.ndarray:
    """(2,) bool: which fingers are in contact with ``name``."""
    return contact(state.finger_contact_force.get(name, (0.0, 0.0)), eps)


def finger_closure(q, gripper_open: float = GRIPPER_OPEN_QPOS, gripper_closed: float = GRIPPER_CLOSED_QPOS):
    """Fraction of the way from open to closed the drive finger joint is (vectorises over ``q``)."""
    return (np.asarray(q, float) - gripper_open) / (gripper_closed - gripper_open)


def is_grasping(state: EnvState, name: str, *, gripper_open: float = GRIPPER_OPEN_QPOS,
                gripper_closed: float = GRIPPER_CLOSED_QPOS) -> bool:
    """:func:`grasping` on a DROID snapshot: both fingers, any link, closure from the gripper joint."""
    return grasping(finger_contacts(state, name), is_touching(state, name),
                    float(finger_closure(state.gripper_joint_pos, gripper_open, gripper_closed)))


def within(p, q, distance: float):
    """``|p - q| < distance`` over the last axis (pass ``[..., :2]`` for a table-plane distance)."""
    return _out(np.linalg.norm(_f(p) - _f(q), axis=-1) < distance)


def reach(finger_points, obj_pos, touching, *, touch_only: bool = False,
          distance: float = REACH_DISTANCE):
    """REACH: touching, or (unless ``touch_only``) a finger point (..., K, 3) within ``distance``."""
    touching = np.asarray(touching, bool)
    if touch_only:
        return _out(touching)
    near = np.any(np.linalg.norm(_f(finger_points) - _f(obj_pos)[..., None, :], axis=-1) < distance,
                  axis=-1)
    return _out(near | touching)


def reached(state: EnvState, name: str, task_type: str) -> bool:
    """REACH on a DROID snapshot: drawer tasks need touch; otherwise a finger within REACH_DISTANCE, or touch."""
    return reach(np.asarray(state.finger_positions, float).reshape(-1, 3), state.obj(name).position,
                 is_touching(state, name), touch_only=task_type in REACH_BY_TOUCH_TASK_TYPES)


def lift_and_distance(current_pos, reference_pos, distance_threshold: float,
                      lift_threshold: float):
    """LIFT_*: risen by more than ``lift_threshold`` AND moved further than ``distance_threshold``."""
    delta = _f(current_pos) - _f(reference_pos)
    return _out((delta[..., 2] > lift_threshold)
                & (np.linalg.norm(delta, axis=-1) > distance_threshold))


def move_close(state: EnvState, main: str, target: str,
               threshold: float = MOVE_CLOSE_DISTANCE) -> bool:
    """MOVE_CLOSE on a DROID snapshot: main and target centres within ``threshold``."""
    return within(state.obj(main).position, state.obj(target).position, threshold)


def yaw_delta(initial_quat, final_quat) -> float:
    """Signed z component of the rotation vector taking ``initial_quat`` to ``final_quat`` (xyzw)."""
    r_diff = Rotation.from_quat(final_quat) * Rotation.from_quat(initial_quat).inv()
    return float(r_diff.as_rotvec()[2])


def heading_delta(initial_quat, final_quat):
    """Signed heading change (rad) of the flattest body axis that stays horizontal; 0 on end; xyzw (..., 4)."""
    q0, q1 = _f(initial_quat), _f(final_quat)
    shape = np.broadcast_shapes(q0.shape[:-1], q1.shape[:-1])
    # Copies: scipy's from_quat rejects a read-only broadcast view (ValueError).
    r0 = Rotation.from_quat(np.broadcast_to(q0, shape + (4,)).reshape(-1, 4).copy()).as_matrix()
    r1 = Rotation.from_quat(np.broadcast_to(q1, shape + (4,)).reshape(-1, 4).copy()).as_matrix()
    rows = np.arange(len(r0))
    candidates = np.argsort(np.abs(r0[:, 2, :]), axis=-1)[:, :2]
    flat_now = np.hypot(r1[rows[:, None], 0, candidates], r1[rows[:, None], 1, candidates])
    axis = candidates[rows, np.argmax(flat_now, axis=-1)]           # first maximum, as max() picks
    a, b = r0[rows, :2, axis], r1[rows, :2, axis]
    delta = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    delta[(np.hypot(a[:, 0], a[:, 1]) < 1e-6) | (np.hypot(b[:, 0], b[:, 1]) < 1e-6)] = 0.0
    return _out(delta.reshape(shape))


def rotated(current_quat, reference_quat, threshold: float = ROTATED_THRESHOLD):
    """ROTATED: the heading (:func:`heading_delta`) moved by more than ``threshold``."""
    return _out(np.abs(heading_delta(reference_quat, current_quat)) > threshold)


def kept_upright(reference_quat, current_quat, max_tilt_deg: float = UPRIGHT_MAX_TILT_DEG):
    """Not tipped since the reference: world up, seen in the body frame, moved by at most ``max_tilt_deg``
    (xyzw). A turn about the vertical keeps it; knocking the object over does not."""
    up0 = Rotation.from_quat(_f(reference_quat).reshape(-1, 4)).inv().apply([0.0, 0.0, 1.0])
    up1 = Rotation.from_quat(_f(current_quat).reshape(-1, 4)).inv().apply([0.0, 0.0, 1.0])
    shape = np.broadcast_shapes(_f(reference_quat).shape[:-1], _f(current_quat).shape[:-1])
    return _out((np.sum(up0 * up1, axis=-1) > np.cos(np.radians(max_tilt_deg))).reshape(shape))


def upright(quat, max_tilt_deg: float = UPRIGHT_MAX_TILT_DEG):
    """UPRIGHT: the body z axis within ``max_tilt_deg`` of world up (xyzw, unit quaternions)."""
    q = _f(quat)
    up_z = 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)
    return _out(up_z > np.cos(np.radians(max_tilt_deg)))


def tilted(quat, min_tilt_deg: float):
    """POUR: the body z axis more than ``min_tilt_deg`` from world up (xyzw, unit quaternions)."""
    q = _f(quat)
    up_z = 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)
    return _out(up_z < np.cos(np.radians(min_tilt_deg)))


def in_footprint(point, t_min, t_max, margin=0.0):
    """``point``'s xy inside the target's xy extent shrunk by ``margin`` (m per side)."""
    p, lo, hi = _f(point)[..., :2], _f(t_min)[..., :2], _f(t_max)[..., :2]
    return _out(np.all((p >= lo + margin) & (p <= hi - margin), axis=-1))


def on_top_aabb(mo_min, mo_centre, t_min, t_max, z_tol: float = ON_TOP_Z_TOL, margin=0.0):
    """ON TOP: bottom within ``z_tol`` of the target's top, centre over its footprint shrunk by ``margin``."""
    level = np.abs(_f(mo_min)[..., 2] - _f(t_max)[..., 2]) <= z_tol
    return _out(in_footprint(mo_centre, t_min, t_max, margin) & level)


def inside_aabb(mo_min, mo_centre, t_min, t_max, xy_shrink: float = INSIDE_XY_SHRINK):
    """INSIDE: centre in the footprint shrunk by ``xy_shrink``, bottom below the top, centre above the bottom."""
    t_min, t_max, mo_centre = _f(t_min), _f(t_max), _f(mo_centre)
    size_xy = (t_max - t_min)[..., :2]
    in_xy = in_footprint(mo_centre, t_min, t_max, 0.5 * xy_shrink * size_xy)
    return _out(in_xy & (_f(mo_min)[..., 2] < t_max[..., 2]) & (mo_centre[..., 2] > t_min[..., 2]))


def sunk_into(mo_min, mo_centre, t_min, t_max, *, wall: float = CONTAINER_WALL_MARGIN,
              floor_tol: float = CONTAINER_FLOOR_TOL, rim: float = CONTAINER_RIM_MARGIN):
    """``place_check: inside``: centre ``wall`` inside the walls, bottom on the floor, centre ``rim`` below the top."""
    mo_min, mo_centre, t_min, t_max = _f(mo_min), _f(mo_centre), _f(t_min), _f(t_max)
    return _out(in_footprint(mo_centre, t_min, t_max, wall)
                & (mo_min[..., 2] >= t_min[..., 2] - floor_tol)
                & (mo_centre[..., 2] < t_max[..., 2] - rim))


def seated_in(mo_min, mo_centre, t_min, t_max, *, wall: float = CONTAINER_WALL_MARGIN,
              floor_tol: float = CONTAINER_FLOOR_TOL, rim: float = CONTAINER_RIM_MARGIN):
    """``place_check: seated_strict``: centre ``wall`` inside the walls, bottom between floor and ``rim`` below top."""
    mo_min, t_min, t_max = _f(mo_min), _f(t_min), _f(t_max)
    bottom = mo_min[..., 2]
    return _out(in_footprint(mo_centre, t_min, t_max, wall)
                & (t_min[..., 2] - floor_tol <= bottom) & (bottom < t_max[..., 2] - rim))


def in_frustum(q, axis: int, bottom: float, top: float, radius_bottom: float, radius_top: float,
               above_top: float = 0.0):
    """Points ``q`` (..., 3) inside a frustum along coordinate ``axis``: height in [bottom, top + above_top], distance
    from the axis within the radius interpolated from bottom to top (clamped to the ends). abc_sim's put-bottles bin."""
    q = _f(q)
    height = q[..., axis]
    a, b = (k for k in range(3) if k != axis)
    span = max(top - bottom, 1.0e-9)
    allowed = radius_bottom + np.clip((height - bottom) / span, 0.0, 1.0) * (radius_top - radius_bottom)
    return _out((allowed - np.hypot(q[..., a], q[..., b]) >= 0.0) & (height - bottom >= 0.0)
                & (top + above_top - height >= 0.0))


def in_box(q, lo, hi):
    "Points ``q`` (..., 3) inside the box [lo, hi], boundaries included."
    q = _f(q)
    return _out(np.all((q >= _f(lo)) & (q <= _f(hi)), axis=-1))


def in_vertical_cylinder(p, axis_xy, radius: float, z_lo, z_hi):
    "Points ``p`` (..., 3) within ``radius`` (table plane) of the vertical line through ``axis_xy``, z in [z_lo, z_hi]."
    p = _f(p)
    radial = np.linalg.norm(p[..., :2] - _f(axis_xy)[..., :2], axis=-1)
    return _out((radial <= radius) & (p[..., 2] >= z_lo) & (p[..., 2] <= z_hi))


def up_component(rotation, axis):
    "World-up component of the body axis ``axis`` (body frame) under rotations (..., 3, 3)."
    return _out((_f(rotation) @ _f(axis))[..., 2])


def on_top(mo: ObjectState, target: ObjectState, z_tol: float = ON_TOP_Z_TOL) -> bool:
    """:func:`on_top_aabb` on DROID objects (``position`` is the AABB centre)."""
    return on_top_aabb(mo.aabb_min, mo.position, target.aabb_min, target.aabb_max, z_tol)


def inside(mo: ObjectState, target: ObjectState, xy_shrink: float = INSIDE_XY_SHRINK) -> bool:
    """:func:`inside_aabb` on DROID objects (``position`` is the AABB centre)."""
    return inside_aabb(mo.aabb_min, mo.position, target.aabb_min, target.aabb_max, xy_shrink)


def placed_into(on, inside_, held):
    """PLACE_INTO: on top of or inside the target, and released."""
    return _out((np.asarray(on, bool) | np.asarray(inside_, bool)) & ~np.asarray(held, bool))


def joint_fraction(q, zero, one):
    """``(q - zero) / (one - zero)``: openness with ``zero`` closed and ``one`` open."""
    return _out((_f(q) - zero) / (one - zero))


def joint_openness(obj: ObjectState) -> float:
    """:func:`joint_fraction` over the joint limits; requires joint_pos and joint_limits."""
    if obj.joint_pos is None or obj.joint_limits is None:
        raise ValueError(f"{obj.name}: no joint state recorded")
    lower, upper = obj.joint_limits
    if upper - lower == 0:
        raise ValueError(f"{obj.name}: degenerate joint limits {obj.joint_limits}")
    return float(joint_fraction(float(obj.joint_pos), lower, upper))


def joint_stage(stage: str, openness):
    """OPEN_JOINT_* / CLOSE_JOINT_*: openness past the stage's threshold (JOINT_STAGE_THRESHOLDS)."""
    op, threshold = JOINT_STAGE_THRESHOLDS[stage]
    o = _f(openness)
    return _out(o > threshold if op == ">" else o < threshold)


def touched_and_moved_joint(touching, openness, init_openness, task_type: str,
                            threshold: float = JOINT_MOVE_THRESHOLD):
    """TOUCH_AND_MOVE_JOINT: touching, and the joint moved the task's way by more than ``threshold``: opened
    (``init - openness`` below ``-threshold``) / closed (above ``threshold``). 1.x tested ``init - openness < threshold``
    for open_drawer, which a drawer that has not moved passes: touch alone earned the stage.
    turn_faucet's (either way) is :func:`joint_moved` by ``threshold``, in realm/environments/ladder.py."""
    delta = _f(init_openness) - _f(openness)
    touching = np.asarray(touching, bool)
    if task_type == "open_drawer":
        return _out(touching & (delta < -threshold))
    if task_type == "close_drawer":
        return _out(touching & (delta > threshold))
    raise NotImplementedError(f"TOUCH_AND_MOVE_JOINT is undefined for task_type {task_type!r}")


def joint_moved(openness, init_openness, fraction: float):
    """MOVE_JOINT_*: openness moved from ``init_openness`` by more than ``fraction`` of the range, either way."""
    return _out(np.abs(_f(openness) - _f(init_openness)) > fraction)


def toggled(value, threshold, *, below: bool = False):
    """TOGGLED_ON: the switch state past ``threshold`` (below it with ``below``)."""
    v = _f(value)
    return _out(v < threshold if below else v > threshold)


def toggled_on(obj: ObjectState, fraction: float = SWITCH_TOGGLE_FRACTION) -> bool:
    """:func:`toggled` on a DROID switch: beyond ``fraction`` of its joint range."""
    return toggled(joint_openness(obj), fraction)


# ---------------------------------------------------------------------------------------------------------------
# A placement target's own geometry (P8 S1 / S2 / S4). One leading env axis N; a target's geometry is its
# realm.environments.interior stacked per env: extent (N, 3), heights (N, n, n), measured (N,).
# ---------------------------------------------------------------------------------------------------------------
#: Lattice points per side over the main object's footprint (support's surface-under test).
FOOTPRINT_SAMPLES = 5


def to_frame(points, centre, quat_xyzw):
    "(N, P, 3) or (N, 3) world points in the frame of a body at ``centre`` (N, 3) turned by ``quat_xyzw`` (N, 4)."
    rot = quat_to_matrix_xyzw(_f(quat_xyzw).reshape(-1, 4))
    p = _f(points)
    offset = p - (_f(centre)[:, None, :] if p.ndim == 3 else _f(centre))
    return np.einsum("nji,n...j->n...i", rot, offset)


def _cells(local_xy, extent, n):
    "Footprint cell (i, j) of local xy (N, ..., 2) in a box of ``extent`` (N, 3), and whether it lies on the grid."
    scale = _f(extent)[:, :2].reshape((-1,) + (1,) * (local_xy.ndim - 2) + (2,))
    ij = np.floor((local_xy / scale + 0.5) * n).astype(int)
    on = np.all((ij >= 0) & (ij < n), axis=-1)
    return np.clip(ij[..., 0], 0, n - 1), np.clip(ij[..., 1], 0, n - 1), on


def _top(heights, i, j, on):
    "The map's surface fraction at cells (i, j) per env, 0 off the grid."
    rows = np.arange(len(heights)).reshape((-1,) + (1,) * (i.ndim - 1))
    return np.where(on, _f(heights)[rows, i, j], 0.0)


def in_cavity(point, centre, quat_xyzw, extent, heights, measured, *, max_tilt_deg: float = UPRIGHT_MAX_TILT_DEG,
              xy_shrink: float = INSIDE_XY_SHRINK):
    """PLACE_INTO's containment: the target upright within ``max_tilt_deg`` and ``point`` (N, 3)
    inside its cavity, in the target's frame: over a cell of the plan view whose surface lies below the point and
    the point below the rim (the map's top). Unmeasured targets: inside their own box shrunk by ``xy_shrink``."""
    ext, h = _f(extent), _f(heights)
    local = to_frame(point, centre, quat_xyzw)
    z = local[:, 2] + ext[:, 2] / 2
    i, j, on = _cells(local[:, :2], ext, h.shape[-1])
    top = _top(h, i, j, on)
    cavity = on & (top > 0) & (top * ext[:, 2] < z) & (z < h.max(axis=(1, 2)) * ext[:, 2])
    box = (on & (top > 0) & np.all(np.abs(local[:, :2]) <= ext[:, :2] / 2 * (1 - xy_shrink), axis=-1)
           & (z > 0) & (z < ext[:, 2]))
    return np.where(measured, cavity, box) & upright(quat_xyzw, max_tilt_deg)


def footprint(box):
    "(N, P, 3) a lattice over the bottom face of world boxes (N, 2, 3): what rests on a surface."
    box = _f(box)
    u = np.linspace(0.0, 1.0, FOOTPRINT_SAMPLES)
    gx, gy = (a.ravel() for a in np.meshgrid(u, u, indexing="ij"))
    lo, hi = box[:, 0], box[:, 1]
    x = lo[:, None, 0] + gx * (hi[:, None, 0] - lo[:, None, 0])
    y = lo[:, None, 1] + gy * (hi[:, None, 1] - lo[:, None, 1])
    return np.stack([x, y, np.broadcast_to(lo[:, None, 2], x.shape)], axis=-1)


def covered(points, centre, quat_xyzw, extent, heights):
    "(N,) every point (N, P, 3) lies over the target's plan view (a cell whose surface is above 0), in its own frame."
    h = _f(heights)
    local = to_frame(points, centre, quat_xyzw)
    i, j, on = _cells(local[..., :2], _f(extent), h.shape[-1])
    return _out(np.all(on & (_top(h, i, j, on) > 0), axis=-1))


def surface_under(points, centre, quat_xyzw, extent, heights):
    """((N,) lowest, (N,) highest) world z of the target's surface under ``points`` (N, P, 3): their cells of the plan
    view, the map's surface carried to the world by the target's pose; NaN where no point lies over the target. A
    world-axis footprint of a turned object overreaches its own, so only the range is meaningful, not its top."""
    ext, h = _f(extent), _f(heights)
    rot = quat_to_matrix_xyzw(_f(quat_xyzw).reshape(-1, 4))
    local = to_frame(points, centre, quat_xyzw)
    i, j, on = _cells(local[..., :2], ext, h.shape[-1])
    top = _top(h, i, j, on)
    s = top * ext[:, None, 2] - ext[:, None, 2] / 2
    world = (_f(centre)[:, None, 2] + rot[:, None, 2, 0] * local[..., 0] + rot[:, None, 2, 1] * local[..., 1]
             + rot[:, None, 2, 2] * s)
    over = on & (top > 0)
    any_over = over.any(axis=-1)
    low = np.where(any_over, np.min(np.where(over, world, np.inf), axis=-1), np.nan)
    high = np.where(any_over, np.max(np.where(over, world, -np.inf), axis=-1), np.nan)
    return low, high


def resting_on(bottom, surface, height, *, fraction: float = SUPPORT_TOL_FRACTION, low: float = SUPPORT_TOL_MIN,
               high: float = SUPPORT_TOL_MAX):
    """Support by level: ``bottom`` (the object's lowest point: both scorers' boxes are made of its geometry) within
    ``fraction`` of the object's ``height`` (clipped to [``low``, ``high``]) of the ``surface`` range (lowest, highest)
    under it: no hovering above it, no sinking into it. No surface under it is no support."""
    tol = np.clip(fraction * _f(height), low, high)
    lowest, highest = (_f(v) for v in surface)
    bottom = _f(bottom)
    with np.errstate(invalid="ignore"):
        return np.isfinite(lowest) & (bottom >= lowest - tol) & (bottom <= highest + tol)


def released(touching):
    """Released: no robot link touches the object (``touching``: any link's contact above CONTACT_FORCE_EPS); the hand's
    shape (its closure) does not enter."""
    return _out(~np.asarray(touching, bool))


def lifted_off(bottom, bottom0, position, reference_pos, distance_threshold: float, lift_threshold: float):
    """LIFT_*: the lowest point risen above its reset height by more than ``lift_threshold`` AND the
    object moved further than ``distance_threshold``."""
    moved = np.linalg.norm(_f(position) - _f(reference_pos), axis=-1) > distance_threshold
    return _out(((_f(bottom) - _f(bottom0)) > lift_threshold) & moved)
