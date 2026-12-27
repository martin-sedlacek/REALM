"""Thin-floor placement receivers on PhysX: the receiver contact-offset rule (pure numpy).

PhysX lets an object released into a receiver with a thin floor or wall travel through it in one step (it ends under
the floor or is flung). PhysX makes a contact when two shapes are closer than the sum of their contact offsets, so the
receiver alone gets a larger offset and no object changes:

    contact_offset = V_REF_MPS x dt - thickness + MARGIN_M      where thickness < THIN_X_M (never lowered)

Applies to placement targets (role "target") on PhysX only (``AUTHORS_OFFSET``). ``thickness`` is the thinner of the
spawned collider's floor and walls (:func:`floor_wall_thickness`); the stage side is
``realm.sim.spawn_normalize.apply_thin_floor_rule``. On DROID (dt 1/120 s) the put_banana box, 1.76 mm thick, gets
15.04 mm.
"""
from __future__ import annotations

import numpy as np

G = 9.81
REF_FALL_M = 0.15                  # the reference release: a 150 mm free fall, 1.716 m/s
V_REF_MPS = float(np.sqrt(2 * G * REF_FALL_M))
#: 2.5 mm: no severe box drop in 262 and no wall slide failure in 96 (5 mm and 0 mm both failed).
MARGIN_M = 0.0025
#: Receivers measured thinner than this get the rule (every receiver up to 6.5 mm failed on PhysX).
THIN_X_M = 0.007
#: Which engines author the rule's offset; Newton keeps its own margin and gap.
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
