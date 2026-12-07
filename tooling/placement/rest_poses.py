"""Measure every catalogue asset's collision hull and centre of mass: realm/config/objects/rest_poses.yaml.

    uv run --with usd-core python tooling/placement/rest_poses.py               # rewrite the file
    uv run --with usd-core python tooling/placement/rest_poses.py --check       # compare, write nothing
    uv run --with usd-core python tooling/placement/rest_poses.py --check-fields  # the planner's fields only
    uv run --with usd-core python tooling/placement/rest_poses.py --show food_produce_garlic_a01

The planner stands every free object on a stable rest of its collision shape (``realm.environments.rest_poses``):
a face of the convex hull of its colliders on which the vertical through its centre of mass falls inside.
Plan time has no USD, so this tool measures, once per asset a plan can name (the SimReady catalogue, the
bimanual registry's stand-ins and the packages behind them: ``top_profiles.assets``), in the asset's frame
about the centre of its bounding box at scale 1 (the frame ``ObjectSpec.extent`` is in):

  hull    the convex hull of the colliders each engine spawns the asset with, whatever REALM_COLLIDER_RULES=auto
          makes of each mesh collider (``realm.sim.colliders.plan_colliders``: a bounding sphere about the box
          centre on PhysX and about the vertex mean on Newton, a bounding box, one hull, convex pieces, an SDF
          or the raw mesh -- the last four rest on the mesh's hull) and every collision gprim (cube, cylinder,
          sphere, capsule). PhysX spawns a registry stand-in as the SimReady package it wraps, with its shipped
          colliders (``realm.assets.shipped``), turned by the stand-in's own rotation; Newton the stand-in. The
          two engines' hulls are joined (``hull_gap_m`` records how far one strays from the other);
  com     the centre of mass each engine gives the body: an authored one (body MassAPI, else per-collider
          masses and centres), else the volume-weighted centroid of its colliders as that engine builds them
          (a hull's centroid, a closed mesh's for an SDF / raw mesh / convex pieces);
  rests   for review: the stable rests at scale 1 (``rest_poses.rests``), best basin first, and how the asset
          stands as authored (``upright``).

Deterministic: the same assets give the same file byte for byte. Rerun it, never edit the file; bump
``rest_poses.METHOD_VERSION`` when the predicate changes. The file is derived data the planner's rider rule reads
(``realm.environments.collider_hull``): ``tests/test_collider_bounds.py`` checks on the host (make check) that it is
this writer's serialisation under this checkout's rules; ``--check-fields`` reruns the measurement and compares every
field the planner reads, row by row. 2026-11-29 on the host with usd-core: every hull, com, hash and collider count
equal; ``--check`` differs only in a review-only rest order (``dishware_glass_wine_a01``, two near-equal basins).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import math
import os
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.spatial import ConvexHull
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from realm.environments import rest_poses as rp  # noqa: E402
from realm.environments.collider_hull import dump_rest_poses as dump  # noqa: E402
from realm.sim.colliders import (  # noqa: E402
    COLLIDER_RULES_VERSION, COM_OUTSIDE_TOLERANCE_M, asset_geometry_hash, collider_cache_dir, hull_mesh,
    material_density, mesh_topology, mesh_world_geometry, plan_colliders, rigid_body_of, solid_properties, weld)
from tooling.placement.top_profiles import ASSET_ROOT, assets, check_or_write  # noqa: E402

EXTENT_TOL = 0.002      # measured extent vs the catalogue / registry extent (m)
RING_POINTS = 64        # points per circle of a gprim cylinder / capsule
MEASURE_VERSION = 1     # bump when engine_colliders / _variants change what they measure (the disk cache)


def _icosphere(n_sub=3) -> np.ndarray:
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(n_sub):
        cache, new = {}, []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                cache[k] = len(verts) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = new
    return np.array(verts)


UNIT_SPHERE = _icosphere()


def _world(points, matrix) -> np.ndarray:
    "Row-vector points through a Gf 4x4 (USD's row-vector convention)."
    m = np.asarray(matrix, float)
    return np.asarray(points, float) @ m[:3, :3] + m[3, :3]


def _volume_scale(matrix) -> float:
    "How much a Gf 4x4 scales volumes."
    return float(abs(np.linalg.det(np.asarray(matrix, float)[:3, :3])))


def _authored_com(api, matrix):
    "The authored, finite centre of mass of a MassAPI in the world frame, else None."
    c = api.GetCenterOfMassAttr().Get()
    if c is None or not api.GetCenterOfMassAttr().HasAuthoredValue() or not np.isfinite(np.asarray(c, float)).all():
        return None
    return _world(np.asarray(c, float)[None], matrix)[0]


def _ring(radius, z, axis) -> np.ndarray:
    t = np.arange(RING_POINTS) * 2 * np.pi / RING_POINTS
    out = np.zeros((RING_POINTS, 3))
    others = [k for k in range(3) if k != axis]
    out[:, others[0]], out[:, others[1]], out[:, axis] = radius * np.cos(t), radius * np.sin(t), z
    return out


def gprim_shape(prim):
    """(local points, volume, local centroid) of a collision gprim, or None for another prim type."""
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Cube):
        h = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2
        pts = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
        return pts, (2 * h) ** 3, np.zeros(3)
    if prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        return UNIT_SPHERE * r, 4 / 3 * np.pi * r ** 3, np.zeros(3)
    for cls, capsule in ((UsdGeom.Cylinder, False), (UsdGeom.Capsule, True)):
        if prim.IsA(cls):
            g = cls(prim)
            r, h = float(g.GetRadiusAttr().Get() or 1.0), float(g.GetHeightAttr().Get() or 2.0)
            axis = "XYZ".index(str(g.GetAxisAttr().Get() or "Z"))
            if capsule:
                cap = UNIT_SPHERE * r
                pts = np.r_[cap + np.eye(3)[axis] * h / 2, cap - np.eye(3)[axis] * h / 2]
                return pts, np.pi * r * r * h + 4 / 3 * np.pi * r ** 3, np.zeros(3)
            return np.r_[_ring(r, -h / 2, axis), _ring(r, h / 2, axis)], np.pi * r * r * h, np.zeros(3)
    return None


def _solid(points, faces):
    "(volume, centroid) of a closed mesh, else of its hull."
    pts, f = weld(points, faces)
    if len(f) and mesh_topology(pts, f)["watertight"]:
        volume, centroid, _ = solid_properties(pts, f)
        if volume > 0:
            return volume, centroid
    hull = hull_mesh(pts)
    if hull is None:
        return 0.0, pts.mean(0)
    volume, centroid, _ = solid_properties(*hull)
    return volume, centroid


def engine_colliders(usd_path, engine: str):
    """``(points (n, 3), centre of mass (3,), rules {rule: count}, render box (lo, hi))`` of the asset at
    ``usd_path`` as ``engine`` spawns it under REALM_COLLIDER_RULES=auto, in its stage's world frame, metres.
    Raises RuntimeError for what cannot be measured."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.sim.spawn_rules import SIMREADY_VARIANTS

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None or not stage.GetDefaultPrim():
        raise RuntimeError(f"{usd_path}: cannot open / no default prim")
    if float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0) != 1.0:
        raise RuntimeError(f"{usd_path}: metersPerUnit is not 1")
    root = stage.GetDefaultPrim()
    # The engine's physics variant of a SimReady package, as the builders select it (the file's default is
    # PhysX); in the session layer, so the shared in-memory layer of the file is never edited.
    stage.SetEditTarget(stage.GetSessionLayer())
    for name, value in SIMREADY_VARIANTS[engine].items():
        if root.GetVariantSets().HasVariantSet(name):
            root.GetVariantSets().GetVariantSet(name).SetVariantSelection(value)
    cache = UsdGeom.XformCache()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                             useExtentsHint=False).ComputeWorldBound(root).ComputeAlignedRange()
    if bbox.IsEmpty():
        raise RuntimeError(f"{usd_path}: empty render bound")
    box = (np.array(bbox.GetMin(), float), np.array(bbox.GetMax(), float))
    plan = {str(path): (current, new, rule) for path, current, new, rule, _ in
            plan_colliders(root, engine=engine, movable=True, grasped=False)}
    points, parts, rules = [], [], {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        body = rigid_body_of(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        if prim.IsA(UsdGeom.Mesh):
            current, new, rule = plan[str(prim.GetPath())]
            approximation = new or current
            pts, faces = mesh_world_geometry(prim)
            if len(pts) < 4:
                continue
            rules[rule] = rules.get(rule, 0) + 1
            if approximation == "boundingSphere":
                centre = (pts.min(0) + pts.max(0)) / 2 if engine == "physx" else pts.mean(0)
                radius = float(np.linalg.norm(pts - centre, axis=1).max())
                shape, volume, centroid = centre + UNIT_SPHERE * radius, 4 / 3 * np.pi * radius ** 3, centre
            elif approximation == "boundingCube":
                local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                lo, hi = local.min(0), local.max(0)
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                shape = _world(corners, matrix)
                volume, centroid = _volume_scale(matrix) * np.prod(hi - lo), shape.mean(0)
            elif approximation == "convexHull":
                hull = hull_mesh(pts)
                shape = pts
                volume, centroid = solid_properties(*hull)[:2] if hull is not None else (0.0, pts.mean(0))
            else:                   # sdf, raw mesh, convex pieces: the mesh's own volume
                shape = pts
                volume, centroid = _solid(pts, faces)
        else:
            found = gprim_shape(prim)
            if found is None:
                continue
            local, volume, centroid = found
            rules["gprim"] = rules.get("gprim", 0) + 1
            shape = _world(local, matrix)
            volume *= _volume_scale(matrix)
            centroid = _world(centroid[None], matrix)[0]
        mass = None
        if prim.HasAPI(UsdPhysics.MassAPI):
            api = UsdPhysics.MassAPI(prim)
            m = api.GetMassAttr().Get()
            mass = float(m) if m and m > 0 else None
            authored = _authored_com(api, matrix)
            if authored is not None:
                centroid = authored
        weight = mass if mass is not None else (material_density(prim) or 1000.0) * volume
        points.append(np.asarray(shape, float))
        parts.append((str(body.GetPath()) if body else "", weight, np.asarray(centroid, float)))
    if not points:
        raise RuntimeError(f"{usd_path}: no collider")
    points = np.concatenate(points)
    eq = ConvexHull(points).equations
    # One body, or an assembly the builders weld into one (realm.sim.layout.merged_body): per body its
    # authored mass and centre of mass where sound (inside the colliders' hull, colliders.COM_OUTSIDE_TOLERANCE_M),
    # else its colliders'; the assembly's centre is the mass-weighted mean.
    total, moment = 0.0, np.zeros(3)
    for path in sorted({p for p, _, _ in parts}):
        weight = sum(w for p, w, _ in parts if p == path)
        com = sum(w * c for p, w, c in parts if p == path) / weight if weight > 0 else points.mean(0)
        body = stage.GetPrimAtPath(path) if path else None
        if body is not None and body.HasAPI(UsdPhysics.MassAPI):
            api = UsdPhysics.MassAPI(body)
            m = api.GetMassAttr().Get()
            if api.GetMassAttr().HasAuthoredValue() and m and m > 0:
                weight = float(m)
            authored = _authored_com(api, cache.GetLocalToWorldTransform(body))
            if authored is not None and (eq[:, :3] @ authored + eq[:, 3]).max() <= COM_OUTSIDE_TOLERANCE_M:
                com = authored
        total += weight
        moment += weight * com
    com = moment / total if total > 0 else points.mean(0)
    return points, com, rules, box


def _variants(key, usd):
    """{engine: (points, com, rules)} about the box centre, in the frame of the asset ``key`` names, and the
    box (lo, hi) of ``usd``. PhysX: a registry stand-in that wraps a package on disk spawns as that package."""
    import realm.assets.shipped as shipped

    out = {}
    pts, com, rules, (lo, hi) = engine_colliders(usd, "newton")
    centre = (lo + hi) / 2
    out["newton"] = (pts - centre, com - centre, rules)
    from realm.assets.registry import registry
    from realm.assets.wrappers import logical_path
    from tooling.placement.top_profiles import ASSET_ROOT

    row = key.removeprefix("registry/") if key.startswith("registry/") else None
    logical = logical_path(row) if row in registry() else None
    facts = None
    if logical is not None:                              # an object-list row (its wrapper in source axes is ``usd``)
        facts, _ = shipped._package_of(logical, str(ASSET_ROOT))
    if facts is not None:
        pkg_usd, _ = shipped.package_usd(facts["pkg"])
        p_pts, p_com, p_rules, (p_lo, p_hi) = engine_colliders(pkg_usd, "physx")
        p_centre = (p_lo + p_hi) / 2
        rot = facts["rot"]                               # package frame -> stand-in frame (shipped_fields)
        out["physx"] = ((p_pts - p_centre) @ rot.T, rot @ (p_com - p_centre), dict(p_rules, package=1))
    else:
        pts, com, rules, _ = engine_colliders(usd, "physx")
        out["physx"] = (pts - centre, com - centre, rules)
    return out, (lo, hi)


def _cached_variants(key, usd):
    """``_variants`` memoised on disk (``$REALM_COLLIDER_CACHE``/rest_poses) by the composed geometry's collider
    identity (``colliders.asset_geometry_hash``, which carries COLLIDER_RULES_VERSION) and MEASURE_VERSION:
    a rerun after a threshold change only recomputes the faces."""
    root = collider_cache_dir()
    digest = hashlib.sha1((asset_geometry_hash(str(usd)) + key + str(MEASURE_VERSION)).encode()).hexdigest()
    path = Path(root) / "rest_poses" / f"{digest}.pkl" if root else None
    if path is not None and path.is_file():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    found = _variants(key, usd)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(found, fh)
        os.replace(tmp, path)
    return found


def _hull_gap(a, b) -> float:
    "How far (m) the hull of ``a`` reaches outside the hull of ``b``."
    a = a[ConvexHull(a).vertices]            # only the extreme points of a can reach out of b
    eq = ConvexHull(b).equations
    return float(max(0.0, max((chunk @ eq[:, :3].T + eq[:, 3]).max() for chunk in np.array_split(a, max(1, len(a) // 2000)))))


def measure(key, usd, expected=None) -> dict:
    variants, (lo, hi) = _cached_variants(key, usd)
    extent = hi - lo
    if expected is not None and np.abs(extent - np.asarray(expected, float)).max() > EXTENT_TOL:
        raise RuntimeError(f"measured extent {[round(float(v), 4) for v in extent]} is not the recorded "
                           f"{[float(v) for v in expected]}")
    joined = np.concatenate([v[0] for v in variants.values()])
    joined = joined[np.sort(ConvexHull(joined).vertices)]          # the plain hull first: merging is slow
    try:
        hull = ConvexHull(joined, qhull_options=f"Qt C-{rp.MERGE_M}")
    except Exception:  # noqa: BLE001 - thinner than the merge (a card): keep the plain hull, as rest_poses._faces
        hull = ConvexHull(joined)
    vertices = np.round(joined[np.sort(hull.vertices)] / rp.QUANTUM_M).astype(int)
    # A centre of mass outside the colliders' hull (a per-collider MassAPI centre authored in another frame) is
    # not what any engine can hold: the hull's own centroid stands in for it (colliders.COM_OUTSIDE_TOLERANCE_M).
    eq = ConvexHull(joined).equations
    coms, outside = {}, []
    for engine, v in sorted(variants.items()):
        com = np.asarray(v[1], float)
        if (eq[:, :3] @ com + eq[:, 3]).max() > COM_OUTSIDE_TOLERANCE_M:
            outside.append(engine)
            com = solid_properties(*hull_mesh(v[0]))[1]
        coms[engine] = [round(float(c), 5) for c in com]
    gap = max(_hull_gap(variants["physx"][0], variants["newton"][0]), _hull_gap(variants["newton"][0], variants["physx"][0]))
    points = vertices * rp.QUANTUM_M
    centres = np.unique(np.array(list(coms.values())), axis=0)
    faces = rp.rests(points, centres)
    down = np.array([0.0, 0.0, -1.0])
    standing, end, travel, turn = rp.settles(faces, down)
    stable = sorted([r for r in faces if r.target], key=lambda r: (-r.basin, -r.barrier_m, r.down))
    return {
        "extent": [round(float(v), 5) for v in extent],
        "hash": asset_geometry_hash(str(usd)),
        "colliders": {engine: dict(sorted(v[2].items())) for engine, v in sorted(variants.items())},
        "hull_gap_m": round(gap, 5),
        "com": coms,
        **({"com_outside_replaced": outside} if outside else {}),
        "upright": {"stable": rp.holds(faces, down),
                    "travel_mm": round(travel * 1e3, 1) if math.isfinite(travel) else None,
                    "ends_turned_deg": round(turn, 1)},
        "rests": [{"down": [round(v, 3) for v in r.down], "tip_deg": round(r.tip_deg, 1),
                   "barrier_mm": round(r.barrier_m * 1e3, 2), "basin": round(r.basin, 3)} for r in stable],
        "hull": _rows(vertices),
    }


def _rows(vertices) -> list:
    flat = [str(int(v)) for v in vertices.reshape(-1)]
    return [" ".join(flat[i:i + 30]) for i in range(0, len(flat), 30)]


def _measure_one(item):
    key, usd, expected = item
    if not Path(usd).exists():
        return key, None, f"missing {usd}"
    try:
        return key, measure(key, usd, expected), None
    except Exception as exc:  # noqa: BLE001 - recorded in `skipped`, the planner then leaves the asset as planned
        return key, None, str(exc).replace(str(ASSET_ROOT) + "/", "")


def build(jobs: int = 8, verbose=True) -> dict:
    os.environ.setdefault("REALM_ASSET_ROOT", str(ASSET_ROOT))
    items = [(key, str(usd), expected) for key, (usd, expected) in assets().items()]
    measured, skipped = {}, []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_measure_one, item) for item in items]
        for future in as_completed(futures):
            key, m, why = future.result()
            if m is None:
                skipped.append(f"{key}: {why}")
                if verbose:
                    print(f"SKIPPED {key}: {why}", flush=True)
                continue
            measured[key] = m
            if verbose:
                first = m["rests"][0] if m["rests"] else None
                print(f"{key:44s} upright {'stable' if m['upright']['stable'] else 'UNSTABLE':8s} "
                      f"travels {m['upright']['travel_mm']} mm, ends turned {m['upright']['ends_turned_deg']:5.1f} deg  "
                      f"rests {len(m['rests']):2d}  first {first['down'] if first else '-'}  "
                      f"hull_gap {m['hull_gap_m'] * 1e3:.1f} mm  {m['colliders']}", flush=True)
    return {"method_version": rp.METHOD_VERSION, "collider_rules_version": COLLIDER_RULES_VERSION,
            "collider_rules": "auto", "merge_m": rp.MERGE_M, "min_tip_deg": rp.MIN_TIP_DEG,
            "min_barrier_m": rp.MIN_BARRIER_M, "lower_rest_m": rp.LOWER_REST_M,
            "max_travel_m": rp.MAX_TRAVEL_M, "min_target_basin": rp.MIN_TARGET_BASIN, "min_target_tip_deg": rp.MIN_TARGET_TIP_DEG,
            "min_target_basin_wide": rp.MIN_TARGET_BASIN_WIDE, "quantum_m": rp.QUANTUM_M,
            "assets": dict(sorted(measured.items())), "skipped": sorted(skipped)}


#: The fields of an asset row the planner reads (``realm.environments.collider_hull.load_rest_poses``: hull, com,
#: extent) and the identity of what they were measured on; ``rests`` / ``upright`` are review-only.
PLANNER_FIELDS = ("extent", "hash", "colliders", "hull_gap_m", "com", "hull")


def check_fields(built: dict) -> int:
    "Print and count the committed rows whose planner-read fields differ from ``built``; 0 when none."
    committed = yaml.safe_load(rp.REST_POSES_PATH.read_text())
    fresh = yaml.safe_load(dump(built))           # the file's own float formatting
    bad = sorted(set(committed["assets"]) ^ set(fresh["assets"]))
    bad += [f"skipped: {committed['skipped']} vs {fresh['skipped']}"] if committed["skipped"] != fresh["skipped"] else []
    for key in sorted(set(committed["assets"]) & set(fresh["assets"])):
        bad += [f"{key}.{f}" for f in PLANNER_FIELDS if committed["assets"][key].get(f) != fresh["assets"][key].get(f)]
    print(f"REST_POSES planner fields: {len(fresh['assets'])} rows, " + (f"{len(bad)} DIFFER: {bad[:20]}" if bad
                                                                         else "all equal"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the committed file, write nothing")
    ap.add_argument("--check-fields", action="store_true",
                    help="compare only the fields the planner reads (PLANNER_FIELDS), row by row; write nothing")
    ap.add_argument("--show", help="print one asset's measurement (its key) and exit")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.check_fields:
        raise SystemExit(check_fields(build(a.jobs, verbose=False)))
    if a.show:
        os.environ.setdefault("REALM_ASSET_ROOT", str(ASSET_ROOT))
        usd, expected = assets()[a.show]
        m = measure(a.show, usd, expected)
        print(yaml.safe_dump({k: v for k, v in m.items() if k != "hull"}, sort_keys=False, width=200))
        return
    check_or_write(rp.REST_POSES_PATH, dump(build(a.jobs)), a.check, "REST_POSES")


if __name__ == "__main__":
    main()
