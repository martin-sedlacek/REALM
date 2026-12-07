"""The delivered collider of a planned object on the host, and the planned box's vertical bound (A-R40.1 / A-R41.1).

Rule (:func:`planned_z`): every planned box is the bound of the delivered collider under the planned rotation. Where
the collider's lowest or highest point differs from the rotated extent box's by more than
``COLLIDER_BOUND_TOL_M`` = 1 mm, that side of the planned box is the collider's; within 1 mm the rotated extent box
stays, bit for bit. ``ObjectSpec.height`` / ``bottom`` / ``rest_bottom_at`` read it, so every placement rests the
collider; ``tooling.physics.reset_geometry`` checks the same.

Source: the measured hull in ``realm/config/objects/rest_poses.yaml`` -- the convex hull of the colliders BOTH
engines spawn the asset with (PhysX's shipped package and Newton's wrapper, joined), in its frame about the centre
of its bounding box at scale 1 -- scaled to the planned size. Derived data: the rest-pose generator
(maintainer tool, not shipped) writes it from the USDs, never by hand (``tests/test_collider_bounds.py`` checks the
fields the planner reads). An object
the file does not measure (a generated task's new asset) falls back to the rotated extent box with a counted
warning (:data:`MISSING_HULLS`, :func:`missing_hulls`), never a crash. Primitives are their own shape; spheres
keep the box. No spec import: ``ObjectSpec`` imports this module."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
import yaml

from realm import plan_math as pm
from realm.assets.wrappers import axes_matrix
from realm.config.io import load_yaml
from realm.environments.resting import box_half_z, profile_key, registry_axes
from realm.geometry import quat_rows_xyzw

REST_POSES_PATH = Path(__file__).resolve().parents[1] / "config" / "objects" / "rest_poses.yaml"
#: Hull vertices are stored in units of this (m).
QUANTUM_M = 1e-4
_CYLINDER_SEGMENTS = 64
#: A planned box side takes the delivered collider's bound (``planned_z``) only where the two differ by more than
#: this (m): ten hull quanta, the reset-geometry and rider tolerance. Below it the rotated extent box stays the bound.
COLLIDER_BOUND_TOL_M = 1e-3
#: Movable objects planned without a measured hull, by asset (profile key, else USD path / package): each fell back
#: to its rotated extent box. One counter for the process; :func:`missing_hulls` reports it.
MISSING_HULLS: Counter = Counter()
#: The roles whose spawn height the rule sets (``spec.MOVABLE_ROLES``; this module cannot import spec).
_MOVABLE = ("main", "target", "distractor")


@lru_cache(maxsize=4)
def load_rest_poses(path=None) -> dict:
    """``{key: (extent, hull points, centres of mass)}``, metres, asset frame about the bbox centre at scale 1."""
    path = Path(path or REST_POSES_PATH)
    if not path.exists():
        return {}
    with open(path) as f:
        data = load_yaml(f) or {}
    out = {}
    for key, entry in (data.get("assets") or {}).items():
        hull = np.array([int(v) for v in " ".join(entry["hull"]).split()], float).reshape(-1, 3) * QUANTUM_M
        coms = np.array(list(entry["com"].values()), float).reshape(-1, 3)
        out[key] = (np.asarray(entry["extent"], float), hull, coms)
    return out


def _shape(obj, data):
    """(hull points, centres of mass) of ``obj`` at its planned size, own frame; None when unknown or a sphere."""
    extent = obj.extent
    if extent is None:
        return None
    extent = np.asarray(extent, float)
    if obj.kind == "primitive":
        shape = (obj.primitive or {}).get("shape")
        if shape == "cube":
            unit = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
        elif shape == "cylinder":   # axis the longest side, radius half the mean of the others (sim.scene_builder.cylinder_dims)
            axis = int(np.argmax(extent))
            others = [k for k in range(3) if k != axis]
            radius = float(np.mean(extent[others])) / 2
            t = np.arange(_CYLINDER_SEGMENTS) * 2 * np.pi / _CYLINDER_SEGMENTS
            points = np.zeros((2 * _CYLINDER_SEGMENTS, 3))
            points[:, others[0]] = np.tile(radius * pm.cos(t), 2)
            points[:, others[1]] = np.tile(radius * pm.sin(t), 2)
            points[:, axis] = np.repeat([-extent[axis] / 2, extent[axis] / 2], _CYLINDER_SEGMENTS)
            return points, np.zeros((1, 3))
        else:
            return None
        return unit * extent, np.zeros((1, 3))
    key = profile_key(obj)
    if key is None or key not in data:
        return None
    measured, hull, coms = data[key]
    perm = registry_axes(obj)
    if tuple(perm) != (0, 1, 2):   # an object-list row measured in source axes, its wrapper turned by ``perm``
        rows = np.asarray(axes_matrix(perm))
        measured = pm.matmul(np.abs(rows), measured)
        hull, coms = pm.matmul(hull, rows.T), pm.matmul(coms, rows.T)
    # rounded to 0.1 %: a catalogue extent rounded to 0.1 mm is not a rescale
    scale = np.round(extent / np.where(measured > 0, measured, 1.0), 3)
    return hull * scale, coms * scale


def delivered_hull(obj, data=None):
    """The hull of ``obj``'s delivered collider (the colliders both engines spawn, ``rest_poses.yaml``) at its planned
    size, own frame about its AABB centre (K, 3); None when nothing is measured (or a sphere)."""
    shape = _shape(obj, load_rest_poses() if data is None else data)
    return None if shape is None else shape[0]


def delivered_z(obj, data=None):
    """(lowest, highest) z, relative to the planned AABB centre, of ``obj``'s delivered collider under its planned
    orientation: the measured hull of the colliders both engines spawn (``rest_poses.yaml``) at its planned size,
    rotated. None when no hull is known (or a sphere)."""
    hull = delivered_hull(obj, data)
    if hull is None:
        return None
    z = pm.matmul(hull, np.asarray(quat_rows_xyzw(obj.orientation)[2], float))
    return float(z.min()), float(z.max())


def _planned_z(obj, data):
    half = box_half_z(obj)
    hull = delivered_z(obj, data)
    if hull is None:
        _count_missing(obj)
        return None
    lo = -half if abs(hull[0] + half) <= COLLIDER_BOUND_TOL_M else hull[0]
    hi = half if abs(hull[1] - half) <= COLLIDER_BOUND_TOL_M else hull[1]
    return None if (lo == -half and hi == half) else (lo, hi)


def _count_missing(obj) -> None:
    "Count (and warn once per asset) a movable, non-primitive object the rest-pose data does not measure."
    if obj.kind == "primitive" or obj.role not in _MOVABLE or obj.fixed_base:
        return
    key = profile_key(obj) or obj.usd_path or obj.asset or obj.name
    if not MISSING_HULLS[key]:
        warnings.warn(f"collider_hull: no measured hull for {key} in {REST_POSES_PATH.name}; its planned box is the "
                      "rotated extent box (the maintainer regenerates rest_poses.yaml)", stacklevel=3)
    MISSING_HULLS[key] += 1


def missing_hulls() -> dict:
    "``{asset: count}`` of movable objects planned on the extent-box fallback in this process (:data:`MISSING_HULLS`)."
    return dict(MISSING_HULLS)


_PLANNED_Z: dict = {}


def planned_z(obj, data=None):
    """The vertical bounds of ``obj``'s planned box, relative to its planned AABB centre, where they are not its
    rotated extent box's: the bound of the delivered collider under the planned orientation (:func:`delivered_z`)
    on each side that differs from the box's by more than COLLIDER_BOUND_TOL_M. None: the box is the bound (the
    collider fills it, or nothing is measured). ``ObjectSpec.height`` / ``bottom`` / ``rest_bottom_at`` read it, so
    every placement rests the delivered collider, not the box; ``tooling.physics.reset_geometry`` checks the same."""
    if obj.extent is None:
        return None
    if data is not None:
        return _planned_z(obj, data)
    key = (obj.kind, obj.asset, obj.usd_path, (obj.primitive or {}).get("shape"), tuple(obj.extent),
           tuple(obj.native_extent or ()), tuple(obj.orientation))
    if key not in _PLANNED_Z:
        if len(_PLANNED_Z) > 200_000:
            _PLANNED_Z.clear()
        _PLANNED_Z[key] = _planned_z(obj, None)
    return _PLANNED_Z[key]


#: The generated file's header, verbatim (the rest-pose generator writes it; the host test re-dumps).
REST_POSES_HEADER = ("# Generated by the rest-pose generator (maintainer tool, not shipped) from each asset's colliders as both engines spawn them\n"
                     "# (REALM_COLLIDER_RULES=auto) -- rerun it rather than editing. Per asset, in its own frame about the centre\n"
                     "# of its bounding box at scale 1: `hull` the convex hull of both engines' colliders (vertices in units of\n"
                     "# quantum_m, x y z ...), `com` each engine's centre of mass (m), `hull_gap_m` how far one engine's hull\n"
                     "# strays outside the other's; `upright` and `rests` (the rests an object is turned onto at scale 1, best\n"
                     "# basin first; `down` the face's outward normal) are for review: the planner recomputes them at size.\n"
                     "# skipped: assets that could not be measured; the planner leaves them as planned.\n"
                     "# Used by realm/environments/rest_poses.py: which planned orientations are stable rests.\n")


def dump_rest_poses(data: dict) -> str:
    "The file text the rest-pose generator writes for ``data`` (its header, then YAML)."
    return REST_POSES_HEADER + yaml.safe_dump(data, sort_keys=False, width=200, default_flow_style=None)
