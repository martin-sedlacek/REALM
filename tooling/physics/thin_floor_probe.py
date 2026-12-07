"""Probe-only extras around the shipped thin-floor rule (``realm.sim.colliders.thin_floor``): no second rule.

The rule, its constants and the thickness reading are the shipped module's; the drop probe calls them, with the
probe's override flags (``--probe_rule_vref`` / ``_margin`` / ``_x`` / ``_cap``) passed as arguments:

- :func:`rule_offset`: the shipped ``receiver_contact_offset`` with an optional ``cap`` (A-R46.1c, a probe toggle;
  the shipped rule has none), never below the receiver's own offset;
- :func:`probe_reading`: the shipped ``floor_wall_thickness`` plus what only the probe reads: the inner wall faces
  (``--check scoring`` places an object beside one), the central lowest floor top and the centre (``--probe_strip_ribs``);
- :func:`interior_rib_faces`: the A-R45.4 rib mask (probe only);
- :func:`asset_collision_triangles`: the host floor read's reader of an asset FILE (usd-core, no Isaac Lab); inside
  the app the probe reads the stage with the shipped ``realm.sim.spawn_normalize.thin_floor_triangles``.
"""
from __future__ import annotations

import numpy as np

from realm.sim.colliders.thin_floor import (  # noqa: F401 - the shipped rule, re-exported for the probe tools
    FLOOR_AREA_FRACTION,
    FLOOR_SAMPLES,
    MARGIN_M,
    THIN_X_M,
    V_REF_MPS,
    _along,
    floor_under,
    floor_wall_thickness,
    receiver_contact_offset,
    vertical_hits,
)


def rule_offset(thickness, dt: float, v_ref: float = V_REF_MPS, margin: float = MARGIN_M, thin_x: float = THIN_X_M,
                current: float | None = None, cap: float | None = None) -> float | None:
    """The shipped rule's offset (:func:`receiver_contact_offset`, its constants unless overridden), at most ``cap``
    (probe only), never below ``current``; None where the rule does not apply."""
    value = receiver_contact_offset(thickness, dt, v_ref, margin, thin_x)
    if value is None:
        return None
    if cap is not None:
        value = min(value, float(cap))
    return max(value, float(current)) if current is not None else value


def inner_faces(tris, centre, z) -> dict:
    """Distance (m) from ``centre`` (xy) at height ``z`` to the inner face of the outer wall a horizontal ray meets
    along +x, -x, +y and -y (the second-to-last surface beyond the centre; None where nothing is met)."""
    centre = np.asarray(centre, float)
    out = {}
    for axis, name in ((0, "x"), (1, "y")):
        other = 1 - axis
        (hits,) = vertical_hits(_along(tris, axis), np.array([[centre[other], z]]))
        for sign, tag in ((1, "+"), (-1, "-")):
            beyond = np.sort(sign * (hits - centre[axis]))
            beyond = beyond[beyond > 1e-6]
            # the outer wall's inner face: the second-to-last surface (a divider or rib nearer the centre is skipped)
            out[tag + name] = float(beyond[-2]) if len(beyond) >= 2 else (float(beyond[0]) if len(beyond) else None)
    return out


def probe_reading(tris) -> dict:
    """The shipped :func:`floor_wall_thickness` of ``tris`` plus ``centre``, ``floor_top_min`` (the lowest floor top
    over the same central area) and ``inner`` (:func:`inner_faces` at mid height)."""
    tris = np.asarray(tris, float)
    out = dict(floor_wall_thickness(tris))
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    half = (hi - lo)[:2] / 2 * FLOOR_AREA_FRACTION
    g = np.linspace(-1, 1, FLOOR_SAMPLES)
    xy = np.stack(np.meshgrid(centre[0] + g * half[0], centre[1] + g * half[1], indexing="ij"), -1).reshape(-1, 2)
    f = floor_under(vertical_hits(tris, xy))
    top = f.get("floor_top_min", lo[2])
    out.update(centre=centre.tolist(), floor_top_min=f.get("floor_top_min"), lower=lo.tolist(), upper=hi.tolist(),
               inner=inner_faces(tris, centre[:2], (top + hi[2]) / 2) if hi[2] - top > 1e-3 else {})
    return out


def interior_rib_faces(points, faces, fw, floor_margin=0.0015, wall_margin=0.002) -> np.ndarray:
    """A-R45.4 probe-only look at the tray: (F,) bool, the triangles of a receiver's collider that stand inside its
    walls above its floor (ribs, dividers): every vertex inside the inner wall faces drawn in by ``wall_margin``, and
    some vertex more than ``floor_margin`` above the lowest floor top under the central area (the floor's own top and
    underside stay). ``points`` (P, 3) and ``faces`` (F, 3) in the frame ``fw`` (:func:`probe_reading`) was read in."""
    pts = np.asarray(points, float)[np.asarray(faces, int)]                  # (F, 3, 3)
    floor = fw.get("floor_top_min")
    inner, centre = fw.get("inner") or {}, np.asarray(fw.get("centre") or [0, 0, 0], float)
    if floor is None or any(inner.get(k) is None for k in ("+x", "-x", "+y", "-y")):
        return np.zeros(len(faces), bool)
    lo = centre[:2] - np.array([inner["-x"], inner["-y"]]) + wall_margin
    hi = centre[:2] + np.array([inner["+x"], inner["+y"]]) - wall_margin
    above = (pts[..., 2] > floor + floor_margin).any(axis=1)
    inside = ((pts[..., :2] >= lo) & (pts[..., :2] <= hi)).all(axis=(1, 2))
    return above & inside


def asset_collision_triangles(root_prim):
    """Host floor read (usd-core): (T, 3, 3) triangles of every enabled collision mesh under ``root_prim`` of an
    asset file, a hull-approximated one as its hull -- the treatment of the shipped
    ``spawn_normalize.thin_floor_triangles``, which needs Isaac Lab to import and reads the live stage."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.sim.colliders import COARSE_APPROXIMATIONS, hull_mesh
    from tooling.placement.top_profiles import _mesh_triangles

    cache = UsdGeom.XformCache()
    mpu = float(UsdGeom.GetStageMetersPerUnit(root_prim.GetStage()) or 1.0)
    tris = []
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        points, faces = _mesh_triangles(prim, cache, mpu)
        if points is None:
            continue
        attr = prim.GetAttribute("physics:approximation")
        approx = (attr.Get() if attr and attr.HasValue() else None) or "none"
        hull = hull_mesh(points) if approx in COARSE_APPROXIMATIONS else None
        tris.append(hull[0][hull[1]] if hull is not None else points[faces])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))
