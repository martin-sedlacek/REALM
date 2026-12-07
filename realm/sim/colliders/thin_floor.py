"""Thin-floor placement receivers on PhysX: the receiver contact-offset rule (A-R43; maintainer, 2026-11-29: "Yes, X = 7 mm").

PhysX resolves an object released into a receiver whose floor or wall is thin against one physics step's travel
plus the contact shell through that floor: the object ends under the floor or is flung, in bands set by the landing
phase within the step. PhysX makes a contact when two shapes are closer than the SUM of their contact offsets, so the
margin sits on the receiver alone and no object's attributes change:

    contact_offset = V_REF_MPS x dt - thickness + MARGIN_M      where thickness < THIN_X_M (never lowered)

The shipped constants, one each (no cap, no per-receiver value):

- ``THIN_X_M`` = 7 mm: receivers measured thinner than this get the rule;
- ``MARGIN_M`` = 2.5 mm;
- ``V_REF_MPS`` = sqrt(2 g 0.15 m) = 1.716 m/s: a 150 mm free fall, the R5.3 reference's release;
- ``dt``: the scene's physics step (1/120 s on DROID: the put_banana box, 1.76 mm, gets 15.04 mm).

Scope: placement targets (role "target") only; PhysX only (``AUTHORS_OFFSET``: Newton measures the same and authors
nothing). ``thickness``: the thinner of the receiver's collider floor (median over its central open area) and walls
(at mid height), measured on the spawned colliders: no names. Pure numpy: the stage side is
``realm.sim.spawn_normalize.apply_thin_floor_rule``. Measurements: wiki/Simulation-Truth.md (thin-floor row),
remainders in wiki/Known-Issues.md.
"""
from __future__ import annotations

import numpy as np

G = 9.81
REF_FALL_M = 0.15
V_REF_MPS = float(np.sqrt(2 * G * REF_FALL_M))
#: A-R45: 2.5 mm keeps the box drop at 0/262 severe and the wall slide at 0/96 (5 mm: 7/16 slides fell through and
#: flung the box; 0 mm: one box flung at 1.0 m/s).
MARGIN_M = 0.0025
#: Receivers measured thinner than this get the rule: every receiver swept up to 6.5 mm failed on PhysX (A-R43).
THIN_X_M = 0.007
#: Which engines author the rule's offset (data, not a branch): PhysX; Newton keeps its own margin and gap.
AUTHORS_OFFSET = {"physx": True, "newton": False}
FLOOR_AREA_FRACTION = 0.5
FLOOR_SAMPLES = 9


def receiver_contact_offset(thickness, dt, v_ref=V_REF_MPS, margin=MARGIN_M, thin_x=THIN_X_M, current=None):
    "The rule's contact offset (m), or None where it does not apply; never below ``current``."
    if thickness is None or not np.isfinite(thickness) or thickness >= thin_x:
        return None
    value = float(v_ref * dt - thickness + margin)
    return max(value, float(current)) if current is not None else value


def vertical_hits(tris: np.ndarray, xy: np.ndarray) -> list:
    """Per point of ``xy`` (P, 2), the z of every triangle of ``tris`` (T, 3, 3) a vertical line through it meets,
    highest first (duplicates within 1e-7 m removed: a shared edge)."""
    tris = np.asarray(tris, float)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1 = (c - a)[:, :2], (b - a)[:, :2]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-18
    out = []
    for p in np.asarray(xy, float):
        v2 = p[None] - a[:, :2]
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            u = (d11 * d20 - d01 * d21) / den
            v = (d00 * d21 - d01 * d20) / den
            hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        z = a[hit, 2] + u[hit] * (c[hit, 2] - a[hit, 2]) + v[hit] * (b[hit, 2] - a[hit, 2])
        z = np.sort(z)[::-1]
        keep = np.r_[True, np.diff(z) < -1e-7] if len(z) else np.zeros(0, bool)
        out.append(z[keep])
    return out


def floor_under(hits, floor_hint=None) -> dict:
    """From :func:`vertical_hits`: per point the top surface (the highest hit, or the highest at or below
    ``floor_hint``: a rib or rim over the point is skipped) and the surface right under it; thickness = their
    difference (0 when only one surface: a single-sided sheet). Max / min / median over the points that hit."""
    tops, thick, single = [], [], 0
    for z in hits:
        if floor_hint is not None:
            z = z[z <= floor_hint + 1e-6]
        if not len(z):
            continue
        tops.append(z[0])
        if len(z) > 1:
            thick.append(z[0] - z[1])
        else:
            single += 1
            thick.append(0.0)
    if not tops:
        return dict(points=0)
    t = np.asarray(thick)
    return dict(points=len(tops), floor_top_max=float(np.max(tops)), floor_top_min=float(np.min(tops)),
                thickness_min=float(t.min()), thickness_median=float(np.median(t)), single_surface_points=single)


def _along(tris, axis):
    "``tris`` with ``axis`` moved to z (a ray along ``axis`` becomes vertical), the other two kept in order."
    order = [k for k in range(3) if k != axis] + [axis]
    return np.asarray(tris, float)[..., order]


def wall_thickness(tris, centre, z) -> float | None:
    """The thinnest wall a horizontal ray from ``centre`` (xy) at height ``z`` meets along +-x and +-y: per direction
    the distance between the first two surfaces beyond the centre (inner and outer face). None: no direction meets
    two surfaces (no wall there: a plate, a board)."""
    centre = np.asarray(centre, float)
    best = []
    for axis in (0, 1):
        other = 1 - axis
        flat = _along(tris, axis)                          # (other, z, axis)
        (hits,) = vertical_hits(flat, np.array([[centre[other], z]]))
        for sign in (1, -1):
            beyond = np.sort(sign * (hits - centre[axis]))
            beyond = beyond[beyond > 1e-6]
            if len(beyond) >= 2:
                best.append(float(beyond[1] - beyond[0]))
    return min(best) if best else None


def floor_wall_thickness(tris) -> dict:
    """The delivered collider's thickness (module docstring) from its triangles (T, 3, 3) in a z-up frame: ``floor``
    the median floor thickness over the central :data:`FLOOR_AREA_FRACTION` of its footprint (a single surface
    counts 0), ``wall`` the thinnest wall at mid height between the floor top and the rim, ``thickness`` the thinner
    of the two (None when neither is measured)."""
    tris = np.asarray(tris, float)
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    half = (hi - lo)[:2] / 2 * FLOOR_AREA_FRACTION
    g = np.linspace(-1, 1, FLOOR_SAMPLES)
    xy = np.stack(np.meshgrid(centre[0] + g * half[0], centre[1] + g * half[1], indexing="ij"), -1).reshape(-1, 2)
    f = floor_under(vertical_hits(tris, xy))
    floor = f.get("thickness_median")
    top = f.get("floor_top_min", lo[2])
    mid = (top + hi[2]) / 2
    wall = wall_thickness(tris, centre[:2], mid) if hi[2] - top > 1e-3 else None
    vals = [v for v in (floor, wall) if v is not None]
    return dict(floor=floor, wall=wall, thickness=min(vals) if vals else None, floor_top=f.get("floor_top_max"),
                rim=float(hi[2]))
