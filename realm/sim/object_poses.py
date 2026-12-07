"An object's geometry as points in its prim's frame (:func:`geometry_points`), the boxes DROID's scorer reads."

from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

#: A cylinder / sphere is sampled on rings of this many points; a mesh on at most MAX_MESH_POINTS vertices.
RING_POINTS, MAX_MESH_POINTS = 24, 400


def geometry_points(stage, root_path):
    """(P, 3) an object's geometry as points in the frame of its prim ``root_path``, the prim's own (spawn) scale
    applied; None without geometry. What the scorer's object boxes are made of (DROID's ``ObjectStateReader``
    geometry): every gprim under the prim, colliders and render meshes (a mesh's convex hull, SDF or decomposition shares its lowest point up to the approximation), but no hidden helper that does not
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
