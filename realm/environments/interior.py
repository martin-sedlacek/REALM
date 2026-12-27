"""A placement target's geometry in its own frame: what PLACE_INTO and the placements' support test read.

The source is the measured top map of ``config/objects/top_profiles.yaml``: per footprint cell (rows along x,
entries along y) the highest collider / render surface as a fraction of the box height, 0 off the plan view; under a
rim the cell holds the cavity floor. A target without a map, or scaled small enough that the collider ladder closes
it, is its oriented box (round: the inscribed ellipse) with a solid top. A target the plan lays on its side is read
as an unmeasured box in its rest frame (:func:`rest_rotation`). Uprightness is the rule's test, not the map's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from realm.environments.resting import CONTAINER_SCALE_MARGIN, load_profiles, profile_key, registry_axes, turn_top
from realm.common.geometry import quat_to_matrix_xyzw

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
    upside down). ``axes``: for rest axes x, y, z the body axis each one is; ``quat`` (xyzw): the rest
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
    """The interior of a planned ``ObjectSpec``: its ``top_profiles.yaml`` map when it has one and its scale is at least
    CONTAINER_SCALE_MARGIN x ``open_above_scale`` (``resting.container_top`` without the upright test), else its box.
    A target laid on its side is never measured: its map is of the source's up."""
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
