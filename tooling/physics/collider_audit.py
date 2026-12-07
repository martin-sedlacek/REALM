"""Collider quality audit of every catalogue and registry asset, and what the spawn rules do to it. Host.

    REALM_ASSET_ROOT=$REALM_DATA_PATH/realm_assets python tooling/physics/collider_audit.py \
        --out tmp/collider_audit/audit [--coacd] [--jobs 32] [--only lime,can]

Needs ``usd-core``, numpy and scipy (``--coacd``: the ``coacd`` wheel); no simulator. Every asset is
referenced into an in-memory stage at ``/World/obj`` with its spawn scale and the engine's SimReady
variants selected, as the spawners do, and measured per rigid body and per enabled collider:

- approximation, vertex / triangle counts, watertightness (open and non-manifold edges after
  welding UV seams), connected components;
- convex hull overfill (``concavity_depth``, 99th percentile, m), mesh / hull volume (``solidity``),
  wall thickness (2 x volume / area), the tightest axis-aligned cylinder's and box's overfill;
- explicit collision geometry (gprims, guide meshes) against the drawn meshes: AABB mismatch and the
  99.5th-percentile distance of the collider surface from the drawn surface (a lip that is not drawn);
- mass, centre of mass and inertia as authored, the density they imply over the collider's closed
  volume, and the physically impossible cases (:func:`realm.sim.colliders.inertia_problems`);
- with ``--coacd``, the convex pieces Newton's CoACD call makes of every collider that ends up as
  a ``convexDecomposition`` (legacy: unbounded; auto: merged to 32 per component) and their slivers.

Each (asset, engine) row carries the decision of :func:`realm.sim.colliders.choose_collider` for the
asset as a movable prop and as static scenery (the spawn rules run exactly this), the mass fixes
(:func:`realm.sim.colliders.plan_mass_fixes`), the review flags the rules do not fix, and a verdict:
``ok`` (already at its rung), ``changed`` (the rules change it), ``review`` (a flag needs a human) or
``articulated`` (keeps the legacy rules). Writes ``<out>.json``
(one row per asset and engine, with per-collider detail) and ``<out>.csv``, and prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))   # run as a script path

from tooling.common import write_json  # noqa: E402

ENGINES = ("physx", "newton")
#: Review flags (not fixed by the rules). Density over the collider's closed volume outside this range
#: (kg/m^3) is lighter than foam or heavier than solid aluminium for a whole household object.
DENSITY_RANGE = (30.0, 3000.0)
#: Explicit collision geometry further than this from the drawn surface (m): about a foam ball's
#: clearance in the pour tasks; the pour bottle's undrawn lip stood 3.4 mm into the neck.
VISUAL_GAP_M = 0.002
#: Collider and drawn AABBs differ by more than this on any side (m).
AABB_MISMATCH_M = 0.005
#: Where the audited asset is referenced on its in-memory stage.
OBJ = "/World/obj"
#: Authored hull / decomposition limits recorded per collider (by their last name component).
HULL_LIMIT_ATTRIBUTES = ("physxConvexDecompositionCollision:maxConvexHulls", "physxConvexHullCollision:hullVertexLimit",
                         "newton:maxHullVertices")


def _sources(args):
    """[(source, key, usd path, scale, extra)] for the catalogue and the registry."""

    from realm.assets.catalog import Catalog
    from realm.robots.definition import expand_asset_path

    out = []
    catalog = Catalog.load()
    for package in sorted(catalog._packages):
        entry = catalog.get(package)
        out.append(("catalogue", package, catalog.resolve_usd(package), (1.0, 1.0, 1.0),
                    dict(catalogue_density=entry.density, catalogue_mass=entry.mass_kg, tags=entry.tags)))
    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built
    from realm.sim.wrapper_usd import wrapper_file

    for key, r in sorted(registry().items()):     # built wrappers need the sources under REALM_BIMANUAL_ROOT
        usd = wrapper_file(key, r) if is_built(r) else expand_asset_path(r["usd"])   # in source axes, scale 1
        out.append(("registry", key, usd, (1.0, 1.0, 1.0), dict(articulated=bool(r.get("articulated")),
                                                               category=r["category"])))
    for spec in args.extra or []:
        path, _, like = spec.partition("::")     # FILE::REGISTRY_KEY takes that entry's spawn scale
        scale = next((row[3] for row in out if like and row[1] == like), (1.0, 1.0, 1.0))
        out.append(("extra", Path(path).stem, path, scale, {}))
    if args.only:
        words = args.only.split(",")
        out = [row for row in out if any(w in row[1] for w in words)]
    return out


def _stage(usd, scale, engine):
    "An in-memory stage with the asset at /World/obj as the spawners place it."
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    obj = UsdGeom.Xform.Define(stage, OBJ)
    obj.GetPrim().GetReferences().AddReference(usd)
    if any(abs(s - 1.0) > 1e-9 for s in scale):
        obj.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*scale))
    from realm.sim.spawn_normalize import select_simready_variants

    select_simready_variants(obj.GetPrim(), engine)    # root sets (DROID) and nested ones (registry wrappers)
    return stage, obj.GetPrim()


def _one_body(prim):
    """DROID spawns a multi-part catalogue prop as one body at its prim (scene_builder
    ``spawn_usd_as_one_body``): joints off, the parts' body schemas moved to the root."""
    from pxr import Usd, UsdPhysics

    from realm.sim import colliders as C

    paths = [p.GetPath() for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
             if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)]
    if sum(prim.GetStage().GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI) for p in paths) < 2:
        return
    C._editable(prim, paths)
    for path in paths:
        p = prim.GetStage().GetPrimAtPath(path)
        if p.IsA(UsdPhysics.Joint):
            p.SetActive(False)
        else:
            p.RemoveAppliedSchema("PhysicsRigidBodyAPI")
    UsdPhysics.RigidBodyAPI.Apply(prim)


def _gprim_mesh(prim):
    "World-frame triangle surface of a collision gprim (Cube, Sphere, Cylinder, Capsule), or None."
    import numpy as np
    from pxr import UsdGeom

    m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    n = 24
    if prim.IsA(UsdGeom.Cube):
        h = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        pts = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    elif prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        u, v = np.meshgrid(np.linspace(0, np.pi, n // 2 + 1), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
        pts = r * np.c_[(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()]
        faces = _grid_faces(n // 2 + 1, n)
    elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
        g = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(prim)
        r, h = float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get())
        axis = "XYZ".index(g.GetAxisAttr().Get() or "Z")
        if prim.IsA(UsdGeom.Capsule):
            h += 2 * r          # the capsule's hemispheres as a slightly larger cylinder
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.c_[r * np.cos(a), r * np.sin(a)]
        local = np.r_[np.c_[ring, np.full(n, -h / 2)], np.c_[ring, np.full(n, h / 2)], [[0, 0, -h / 2], [0, 0, h / 2]]]
        order = [k for k in range(3) if k != axis] + [axis]
        pts = np.empty_like(local)
        pts[:, order] = local
        faces = [t for i in range(n) for t in ((i, (i + 1) % n, n + i), ((i + 1) % n, n + (i + 1) % n, n + i))]
        faces += [(2 * n, (i + 1) % n, i) for i in range(n)] + [(2 * n + 1, n + i, n + (i + 1) % n) for i in range(n)]
        faces = np.asarray(faces)
    else:
        return None
    return pts @ m[:3, :3] + m[3, :3], faces


def _grid_faces(rows, cols):
    import numpy as np

    f = []
    for i in range(rows - 1):
        for j in range(cols):
            a, b = i * cols + j, i * cols + (j + 1) % cols
            f += [(a, b, a + cols), (b, b + cols, a + cols)]
    return np.asarray(f)


def _drawn(prim):
    "A mesh that is rendered: default / render purpose and not invisible."
    from pxr import UsdGeom

    img = UsdGeom.Imageable(prim)
    return img.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render) and \
        img.ComputeVisibility() != UsdGeom.Tokens.invisible


def _material_density(prim):
    "Density of the physics material bound to ``prim`` (or an ancestor), or None."
    from pxr import UsdPhysics, UsdShade

    for purpose in ("physics", ""):
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose) if purpose else \
            UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            d = UsdPhysics.MaterialAPI(mat.GetPrim()).GetDensityAttr().Get()
            if d:
                return float(d)
    return None


def _coacd_pieces(points, faces, auto):
    "Pieces of Newton's CoACD call (per connected component) and how many are below 1 mm^3 / 1 mm thin."
    import coacd
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from realm.sim.colliders import MAX_DECOMPOSITION_PIECES, weld

    coacd.set_log_level("error")
    pts, f = weld(points, faces)
    edges = np.r_[f[:, [0, 1]], f[:, [1, 2]]]
    _, labels = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                                                shape=(len(pts), len(pts))), directed=False)
    pieces = []
    for comp in np.unique(labels[f[:, 0]]):
        cf = f[labels[f[:, 0]] == comp]
        used = np.unique(cf)
        remap = np.full(len(pts), -1)
        remap[used] = np.arange(len(used))
        kwargs = dict(threshold=0.05, mcts_nodes=20, mcts_iterations=5, mcts_max_depth=1, merge=False,
                      max_convex_hull=64)
        if auto:
            kwargs.update(merge=True, max_convex_hull=MAX_DECOMPOSITION_PIECES)
        try:
            pieces += coacd.run_coacd(coacd.Mesh(pts[used], remap[cf]), **kwargs)
        except Exception:  # noqa: BLE001 - CoACD rejects degenerate components; Newton then falls back
            continue
    vols, thin = [], 0
    for v, pf in pieces:
        v, pf = np.asarray(v, float), np.asarray(pf, int).reshape(-1, 3)
        vol = abs(float(np.einsum("ij,ij->i", v[pf[:, 0]], np.cross(v[pf[:, 1]], v[pf[:, 2]])).sum())) / 6.0
        vols.append(vol)
        thin += bool(np.ptp(v, axis=0).min() < 1e-3)
    kept = [x for x in vols if x >= 1e-9]
    return dict(pieces=len(kept), dropped=len(vols) - len(kept), thin=thin)


def _classify(prim):
    """(collider meshes, collider gprims, drawn meshes) under ``prim``."""
    from pxr import Usd, UsdGeom, UsdPhysics

    parts, gprims, drawn = [], [], []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        collider = p.HasAPI(UsdPhysics.CollisionAPI) and \
            UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
        if p.IsA(UsdGeom.Mesh):
            if collider:
                parts.append(p)
            if _drawn(p):
                drawn.append(p)
        elif collider and p.IsA(UsdGeom.Gprim):
            gprims.append(p)
    return parts, gprims, drawn


def _collider_row(p, engine, movable_plan, scenery_plan, coacd_pieces):
    "Metrics and spawn-rule decisions of one mesh collider."
    from realm.sim import colliders as C

    path = str(p.GetPath())
    attr = p.GetAttribute("physics:approximation")
    approx = (attr.Get() if attr and attr.HasValue() else None) or "none"
    col = dict(path=path[len(OBJ):], approximation=approx, movable=C.is_movable(C.rigid_body_of(p)),
               newton_sdf_api="NewtonSDFCollisionAPI" in p.GetAppliedSchemas(),
               drawn=_drawn(p), **{k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v)
                                   for k, v in C.part_metrics(p).items()})
    for attr_name in HULL_LIMIT_ATTRIBUTES:
        a = p.GetAttribute(attr_name)
        if a and a.HasAuthoredValue():
            col[attr_name.split(":")[-1]] = a.Get()
    if path in movable_plan:
        col["new"], col["rung"] = movable_plan[path][2], movable_plan[path][3]
        col["scenery_new"], col["scenery_rung"] = scenery_plan[path][2], scenery_plan[path][3]
    final = col.get("new") or approx
    col["collider"] = final
    if coacd_pieces and col["movable"] and engine == "newton":
        pts, faces = C.mesh_world_geometry(p)
        if approx == "convexDecomposition" or col.get("new") == "convexDecomposition":
            col["coacd_legacy"] = _coacd_pieces(pts, faces, auto=False) if approx == "convexDecomposition" else None
        if final == "convexDecomposition":
            col["coacd_auto"] = _coacd_pieces(pts, faces, auto=True)
    return col


def _merged(meshes):
    "One (points, faces) of several, or None without any."
    import numpy as np

    points, faces, n = [], [], 0
    for pts, f in meshes:
        points.append(pts)
        faces.append(f + n)
        n += len(pts)
    return (np.concatenate(points), np.concatenate(faces)) if points else None


def _visual_gap(row, flags, explicit, gprims, drawn):
    "Explicit collision geometry (non-drawn meshes, gprims) against the drawn meshes."
    import numpy as np

    from realm.sim import colliders as C

    collision = _merged([C.mesh_world_geometry(p) for p in explicit]
                        + [mesh for mesh in map(_gprim_mesh, gprims) if mesh is not None])
    if collision is None:
        return
    cp, cf = collision
    vp, vf = _merged([C.mesh_world_geometry(p) for p in drawn])
    row["visual_gap"] = round(C.surface_gap(cp, cf, vp, vf), 5)
    row["aabb_mismatch"] = round(float(np.abs(np.r_[cp.min(0) - vp.min(0), cp.max(0) - vp.max(0)]).max()), 5)
    if row["visual_gap"] > VISUAL_GAP_M:
        flags.add("collider_not_drawn")
    if row["aabb_mismatch"] > AABB_MISMATCH_M:
        flags.add("aabb_mismatch")


def _mass_and_volume(stage, bodies, cols):
    """(authored total mass, closed collider volume, whether every part's mass is known): a body's own
    mass, else its colliders' masses or density x volume (the bound physics material's density)."""
    from pxr import UsdPhysics

    from realm.sim import colliders as C

    total_mass, closed_volume, mass_known = 0.0, 0.0, True
    for b in bodies:
        bm = UsdPhysics.MassAPI(b).GetMassAttr().Get() if b.HasAPI(UsdPhysics.MassAPI) else None
        part_mass = 0.0
        for c in cols:
            p = stage.GetPrimAtPath(OBJ + c["path"])
            if C.rigid_body_of(p) != b:
                continue
            vol = c["volume"] if isinstance(c["volume"], float) and math.isfinite(c["volume"]) else c["hull_volume"]
            closed_volume += vol or 0.0
            if p.HasAPI(UsdPhysics.MassAPI) and (UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0) > 0:
                part_mass += UsdPhysics.MassAPI(p).GetMassAttr().Get()
            else:
                d = (UsdPhysics.MassAPI(p).GetDensityAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else 0) \
                    or _material_density(p)
                if d:
                    part_mass += d * (vol or 0.0)
                else:
                    mass_known = False
        total_mass += bm if bm else part_mass
    return total_mass, closed_volume, mass_known


def audit_asset(item, coacd_pieces=False):
    """One row per engine for one (source, key, usd, scale, extra)."""
    from pxr import Usd, UsdPhysics

    from realm.sim import colliders as C

    source, key, usd, scale, extra = item
    rows = []
    if not os.path.isfile(usd):
        return [dict(source=source, asset=key, engine=e, usd=usd, verdict="missing") for e in ENGINES]
    registry = source.startswith("registry")
    for engine in ENGINES:
        t0 = time.time()
        row = dict(source=source, asset=key, engine=engine, usd=usd, scale=[round(s, 5) for s in scale], **extra)
        try:
            stage, prim = _stage(usd, scale, engine)
            if source == "catalogue":
                _one_body(prim)
            errors = [str(e) for e in stage.GetCompositionErrors()]
            if errors:
                row.update(verdict="unresolved", error=errors[0][:300])
                rows.append(row)
                continue
            bodies = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            row["bodies"] = len(bodies)
            parts, gprims, drawn = _classify(prim)
            # DROID spawns a multi-part catalogue prop as one body (joints off); registry entries say so
            row["articulated"] = bool(extra.get("articulated")) if registry else False
            movable_plan = {str(r[0]): r for r in C.plan_colliders(prim, engine=engine, movable=True)}
            scenery_plan = {str(r[0]): r for r in C.plan_colliders(prim, engine=engine, movable=False)}
            cols = [_collider_row(p, engine, movable_plan, scenery_plan, coacd_pieces) for p in parts]
            flags = {"decomposition_slivers"} if any((c.get("coacd_auto") or {}).get("thin") for c in cols) else set()
            row["colliders"] = cols
            row["gprims"] = len(gprims)
            row["approximations"] = sorted({c["approximation"] for c in cols}) + (["gprim"] if gprims else [])
            explicit = [p for p in parts if not _drawn(p)]
            if (explicit or gprims) and drawn:
                _visual_gap(row, flags, explicit, gprims, drawn)
            masses = C.plan_mass_fixes(prim)
            row["mass_fixes"] = [[str(p)[len(OBJ):], probs] for p, probs in masses]
            # REALM's mass rule (realm.assets.mass_rule) with the asset's key as the semantic hint
            row["mass_rule"] = [[str(b.GetPath())[len(OBJ):], d["authored_kg"] and round(d["authored_kg"], 5),
                                 round(d["estimate_kg"], 5), d["decision"],
                                 "+".join(sorted({g["class"] for g in d["groups"]}))]
                                for b, d, _ in C.plan_mass_rule(
                                    prim, ((extra.get("category") or key.split("__")[0]).replace("_", " "),), movable=True)]
            total_mass, closed_volume, mass_known = _mass_and_volume(stage, bodies, cols)
            row["mass"] = round(total_mass, 5) if mass_known else None
            row["closed_volume"] = closed_volume
            if mass_known and closed_volume > 0 and total_mass > 0:
                row["density"] = round(total_mass / closed_volume, 1)
                if not DENSITY_RANGE[0] <= row["density"] <= DENSITY_RANGE[1]:
                    flags.add("density_out_of_range")
            row["flags"] = sorted(flags)
            rules = sorted({c["rung"] for c in cols if c.get("new")} | {p for _, probs in masses for p in probs})
            row["rules"] = rules
            row["rungs"] = sorted({c["rung"] for c in cols if c.get("rung")})
            row["colliders_after"] = sorted({c["collider"] for c in cols})
            row["scenery_rules"] = sorted({c["scenery_rung"] for c in cols if c.get("scenery_new")})
            row["verdict"] = ("articulated" if row["articulated"] else "review" if flags
                              else "changed" if rules else "ok")
        except Exception as exc:  # noqa: BLE001 - one broken asset must not stop the audit
            row.update(verdict="error", error=f"{type(exc).__name__}: {exc}")
        row["seconds"] = round(time.time() - t0, 2)
        rows.append(row)
    return rows


def _flat(row):
    cols = row.get("colliders") or []
    worst = max((c.get("concavity_depth") or 0 for c in cols), default=0)
    first = lambda k: ";".join(str(c.get(k)) for c in cols)  # noqa: E731
    return dict(
        source=row["source"], asset=row["asset"], engine=row["engine"], verdict=row["verdict"],
        rules="|".join(row.get("rules") or []), rungs="|".join(row.get("rungs") or []),
        colliders_after="|".join(row.get("colliders_after") or []),
        scenery_rules="|".join(row.get("scenery_rules") or []),
        flags="|".join(row.get("flags") or []), bodies=row.get("bodies"), colliders=len(cols), gprims=row.get("gprims"),
        approximations="|".join(row.get("approximations") or []), vertices=sum(c.get("vertices", 0) for c in cols),
        watertight=first("watertight"), concavity_mm=round(1000 * worst, 1),
        thickness_mm=first("thickness"), cylinder_overfill_mm=first("cylinder_overfill"),
        coacd_legacy=first("coacd_legacy"), coacd_auto=first("coacd_auto"),
        visual_gap_mm=round(1000 * row["visual_gap"], 2) if row.get("visual_gap") is not None else "",
        aabb_mismatch_mm=round(1000 * row["aabb_mismatch"], 2) if row.get("aabb_mismatch") is not None else "",
        mass=row.get("mass"), density=row.get("density"), mass_fixes=json.dumps(row.get("mass_fixes") or []),
        mass_rule=json.dumps(row.get("mass_rule") or []),
        error=row.get("error", ""), usd=row["usd"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="tmp/collider_audit/audit")
    parser.add_argument("--jobs", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--coacd", action="store_true", help="run Newton's CoACD on decomposed colliders")
    parser.add_argument("--only", help="comma-separated substrings of asset keys")
    parser.add_argument("--extra", nargs="*", help="further USD files to audit (an old asset revision); FILE::KEY uses registry KEY's scale")
    args = parser.parse_args()

    items = _sources(args)
    print(f"auditing {len(items)} assets x {len(ENGINES)} engines on {args.jobs} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for k, result in enumerate(pool.map(audit_asset, items, [args.coacd] * len(items), chunksize=1)):
            rows += result
            for r in result:
                if r["verdict"] != "ok":
                    print(f"[{k + 1}/{len(items)}] {r['source']} {r['asset']} {r['engine']}: {r['verdict']} "
                          f"{r.get('rules') or ''} {r.get('flags') or ''} {r.get('error', '')}", flush=True)
    out = Path(args.out)
    write_json(out.with_suffix(".json"), rows, indent=1, default=str)
    flat = [_flat(r) for r in rows if r["verdict"] != "missing"]
    with out.with_suffix(".csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    summary = {}
    for r in rows:
        s = summary.setdefault(f"{r['source']}/{r['engine']}", {"assets": 0})
        s["assets"] += 1
        s[r["verdict"]] = s.get(r["verdict"], 0) + 1
        for rule in r.get("rules") or []:
            s["rule:" + rule] = s.get("rule:" + rule, 0) + 1
        for flag in r.get("flags") or []:
            s["flag:" + flag] = s.get("flag:" + flag, 0) + 1
    print("AUDIT_SUMMARY " + json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
