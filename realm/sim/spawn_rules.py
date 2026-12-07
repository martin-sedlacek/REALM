"""The spawn normaliser's decisions on plain values (:mod:`realm.sim.spawn_normalize` applies them)."""
from __future__ import annotations

import math

import numpy as np

#: SimReady physics variant selections per engine (both builders, the collider audit and the probes).
SIMREADY_VARIANTS = {
    "physx": {"PhysX": "Enabled", "Newton": "Disabled", "MuJoCo": "Disabled"},
    "newton": {"Newton": "Enabled", "PhysX": "Disabled", "MuJoCo": "Disabled"},
}

#: Off-diagonal size (relative) of a collider's body-frame ``L L^T`` above which it carries shear.
SHEAR_TOLERANCE = 1e-6

#: Segments around a tessellated round primitive: at 32 the sagitta is 0.5 % of the radius.
ROUND_SEGMENTS = 32

#: The UsdGeom primitive types :func:`mesh_sheared_primitives` converts.
PRIMITIVES = ("Cube", "Sphere", "Capsule", "Cylinder", "Cone")

#: UsdGeom's schema fallbacks for the primitive attributes :func:`primitive_points` reads.
PRIMITIVE_DEFAULTS = {"size": 2.0, "radius": 1.0, "height": 2.0, "axis": "Z"}


def needs_bake(linear) -> bool:
    """Whether a collider's body-frame 3x3 map (row vectors) has shear or a reflection."""
    linear = np.asarray(linear, float)
    gram = linear @ linear.T
    off = gram - np.diag(np.diag(gram))
    return bool(np.abs(off).max() > SHEAR_TOLERANCE * np.abs(np.diag(gram)).max() or np.linalg.det(linear) < 0)


def primitive_points(kind: str, size=None, radius=None, height=None, axis="Z", segments: int = ROUND_SEGMENTS):
    """Surface points of a UsdGeom primitive in its own frame (a convex set whose hull is the primitive)."""
    if kind == "Cube":
        h = 0.5 * float(size)
        return np.array([(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)], float)
    a = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    ring = np.c_[np.cos(a), np.sin(a)]
    if kind == "Sphere":
        rings = [np.c_[np.sin(t) * ring, np.full(segments, np.cos(t))] for t in np.linspace(0, np.pi, segments // 2 + 1)[1:-1]]
        pts = float(radius) * np.vstack([[(0, 0, 1)], *rings, [(0, 0, -1)]])
    else:
        r, h = float(radius), 0.5 * float(height)
        if kind == "Cylinder":
            pts = np.vstack([np.c_[r * ring, np.full(segments, z)] for z in (-h, h)])
        elif kind == "Cone":
            pts = np.vstack([np.c_[r * ring, np.full(segments, -h)], [(0, 0, h)]])
        elif kind == "Capsule":
            cap = []
            for t in np.linspace(0, 0.5 * np.pi, segments // 4 + 1):
                for sign in (-1, 1):
                    cap.append(np.c_[r * np.cos(t) * ring, np.full(segments, sign * (h + r * np.sin(t)))])
            pts = np.unique(np.round(np.vstack(cap), 12), axis=0)
        else:
            raise ValueError(f"not a UsdGeom primitive: {kind}")
    # Round primitives are authored along +Z here; USD's axis attribute names the long axis.
    order = {"X": (2, 0, 1), "Y": (1, 2, 0), "Z": (0, 1, 2)}[str(axis)]
    return pts[:, order]


def carries_simready_variants(variant_set_names, family) -> bool:
    "Whether a prim with these variant sets carries every SimReady physics variant set of ``family``."
    return set(SIMREADY_VARIANTS[family]) <= set(variant_set_names)


def zero_range(lower, upper) -> bool:
    "Whether a joint's authored limits are one finite value (a ``[0, 0]`` hinge): it is then a fixed joint."
    return lower is not None and upper is not None and math.isfinite(lower) and math.isfinite(upper) \
        and lower == upper


def spawn_log_lines(path, log_prefix, changed, locked=None, limited=None, selected=None) -> list:
    """Run-log lines of one ``finish_spawn``: ``log_prefix`` None is DROID's ``colliders:`` line, else the shared engine's."""
    if log_prefix is None:
        return [f"colliders: {path} {changed}"] if changed else []
    if log_prefix == "physx":
        return ([f"physx: {path} colliders: {changed}"] if changed else []) + \
               ([f"physx: {path} zero-range joints fixed: {locked}"] if locked else [])
    return ([f"newton: {path} zero-range joints fixed: {locked}"] if locked else []) + \
           ([f"newton: {path} joint limits at the contact solref: {limited}"] if limited else []) + \
           [f"newton: {path} SimReady variants on {len(selected or [])} prims; colliders: {changed or 'unchanged'}"]
