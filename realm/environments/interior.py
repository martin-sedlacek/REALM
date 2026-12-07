"""A placement target's geometry in its own frame: what PLACE_INTO and the placements' support test read.

The source is the measured top map of ``config/objects/top_profiles.yaml`` (the one ``realm.environments.resting``
plans with): per cell of the asset's bounding box footprint (rows along its x, entries along its y) the highest
collider / render surface as a fraction of the box height, 0 where the plan view is empty. Under the rim a cell's
surface is the cavity's floor there, so the cavity's horizontal cross-section at height h is every cell whose
surface lies below h; round and square containers and any yaw are one case. A target without a map (or scaled
below the size at which the collider ladder closes it with one hull) is its oriented box: a solid top for support
and an open box for containment, today's AABB rule in the target's own frame; a round one keeps the inscribed
ellipse. The map is a property of the body, read in the frame the body has now; whether the target stands upright
is the rule's, not the map's.

A target the plan lays on its side (a cutting board authored standing, turned a quarter about a horizontal axis to lie
flat) has no top in its body frame: the interior is then read in its rest frame, the body frame with its axes
renamed so that the body axis the plan points up is z (``rest``: that frame in the body frame, a quarter-turn
rotation; :func:`rest_rotation`). Its extent is the box in that frame and its top an unmeasured solid box, since a
measured map is a map of the source's up. A target whose planned up is its body z has the identity, and every read
of it is what it was before rest frames existed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from realm.environments.resting import CONTAINER_SCALE_MARGIN, load_profiles, profile_key, registry_axes, turn_top
from realm.geometry import quat_to_matrix_xyzw

#: Footprint cells per side of an unmeasured target (the measured maps' grid).
GRID = 24
IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Interior:
    """``extent`` (3,) the target's bounding box in its own frame (m); ``heights`` (n, n) surface per footprint cell,
    a fraction of the box height, 0 off the plan view; ``measured``: a top_profiles map, else the oriented box."""

    extent: np.ndarray
    heights: np.ndarray
    measured: bool
    #: The rest frame in the body frame (xyzw): identity unless the plan lays the target on its side.
    rest: tuple = IDENTITY_XYZW


def box_interior(extent, round_=False, n=GRID, rest=IDENTITY_XYZW) -> Interior:
    "An unmeasured target: its box (round: the inscribed ellipse) with a solid top."
    centres = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    u, v = np.meshgrid(centres, centres, indexing="ij")
    heights = np.where(u * u + v * v <= 1.0, 1.0, 0.0) if round_ else np.ones((n, n))
    return Interior(np.asarray(extent, float), heights, False, tuple(float(v) for v in rest))


def rest_rotation(orientation_xyzw):
    """(axes, quat) of a planned orientation's rest frame, or None when its planned up is the body z axis (upright or
    upside down: today's frame). ``axes``: for rest axes x, y, z the body axis each one is; ``quat`` (xyzw): the rest
    frame in the body frame (its z the body axis that points up in the plan, x the lower-numbered other axis)."""
    up = np.abs(quat_to_matrix_xyzw(np.asarray(orientation_xyzw, float))[2])   # world z in body axes
    k = int(np.argmax(up))
    if k == 2:
        return None
    sign = 1.0 if quat_to_matrix_xyzw(np.asarray(orientation_xyzw, float))[2][k] > 0 else -1.0
    a = 0 if k != 0 else 1
    b = 3 - k - a
    columns = np.zeros((3, 3))
    columns[a, 0] = 1.0
    columns[k, 2] = sign
    # y = z x x, the right-handed completion
    columns[:, 1] = (columns[1, 2] * columns[2, 0] - columns[2, 2] * columns[1, 0],
                     columns[2, 2] * columns[0, 0] - columns[0, 2] * columns[2, 0],
                     columns[0, 2] * columns[1, 0] - columns[1, 2] * columns[0, 0])
    assert abs(columns[b, 1]) == 1.0
    return (a, b, k), tuple(float(v) for v in Rotation.from_matrix(columns).as_quat())


def _round(spec, profiles) -> bool:
    if spec.kind == "primitive":
        return (spec.primitive or {}).get("shape") in ("sphere", "cylinder")
    return profile_key(spec) in profiles["round"] and registry_axes(spec)[2] == 2


def interior_of(spec, profiles=None) -> Interior:
    """The interior of a planned object (``spec.ObjectSpec``): its measured map, unless none exists or the collider
    ladder closes it at this scale (``resting.container_top``'s rule, axes included, without its upright test).
    ``measured`` is decided by the table alone: a ``containers`` row of ``config/objects/top_profiles.yaml`` for the
    object's profile key, at a planned scale of at least CONTAINER_SCALE_MARGIN x its ``open_above_scale``; a target
    the plan lays on its side is never measured (its map is of the source's up)."""
    profiles = load_profiles() if profiles is None else profiles
    if spec.extent is None:
        raise ValueError(f"{spec.name}: no extent, no interior")
    laid = rest_rotation(spec.orientation) if getattr(spec, "orientation", None) is not None else None
    if laid is not None:
        axes, quat = laid
        extent = np.asarray(spec.extent, float)
        return box_interior([extent[axes[0]], extent[axes[1]], extent[axes[2]]], rest=quat)
    entry = profiles["containers"].get(profile_key(spec))
    if entry is not None and min(spec.scale) >= entry[1] * CONTAINER_SCALE_MARGIN:
        perm = registry_axes(spec)       # a map measured in source axes, in the object's frame
        heights = entry[0] if tuple(perm) == (0, 1, 2) else turn_top(entry[0], perm)
        if heights is not None:
            return Interior(np.asarray(spec.extent, float), heights, True)
    return box_interior(spec.extent, _round(spec, profiles))


def stack(interiors) -> tuple:
    "((N, 3) extents, (N, n, n) heights, (N,) measured) of one interior per env (one grid size)."
    sizes = {i.heights.shape for i in interiors}
    if len(sizes) != 1:
        raise ValueError(f"interiors of different grids {sorted(sizes)}")
    return (np.stack([i.extent for i in interiors]), np.stack([i.heights for i in interiors]),
            np.array([i.measured for i in interiors], bool))


def rests(interiors) -> np.ndarray:
    "(N, 4) each env's rest frame in its target's body frame (xyzw), identity for an upright target."
    return np.array([i.rest for i in interiors], float)
