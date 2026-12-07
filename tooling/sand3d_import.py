"""Turn a sand3d OpenUSD export into a REALM rigid prop: one body, convex colliders, mass, material.

    python -I tooling/sand3d_import.py SRC.usda OUT_DIR [--category apple] [--density 900]
    python -I tooling/sand3d_import.py --manifest assets.yaml           # many at once

Needs ``pxr`` (usd-core), numpy, scipy and, for concave parts, ``coacd``: the container's
/opt/isaaclab-venv/bin/python has all four, so does the sand3d venv described in
tooling/sand3d_import.md. Never import ``bpy`` in the same process as coacd (both bundle native
libraries; the pair segfaults). sand3d itself is not needed: it only writes SRC.usda.

sand3d writes ``metersPerUnit = 1``, Z-up stages whose default prim holds a ``Geometry`` scope of
link Xforms (``PhysicsRigidBodyAPI``, one per moving part) and ``Looks`` with UsdPreviewSurface
materials. There are no colliders, no mass and no physics material. ``OUT_DIR/model.usda`` is a
self-contained stage::

    /obj                 RigidBodyAPI + MassAPI (mass, centre of mass, principal inertia)
      /visual            the flattened source, scaled and moved so the AABB bottom centre is the origin
      /collision         guide-purpose convex meshes: one hull per part, CoACD pieces for concave
                         parts of receivers and moderately concave solids (``auto_mode``)
      /PhysicsMaterial   static 1.0 / dynamic 0.8 / restitution 0 (the bimanual wrappers' values)

Every collider is an explicit convex mesh, so PhysX and Newton collide on the same shapes and
neither engine decomposes at load time (Newton's in-sim CoACD makes sub-mm^3 slivers MuJoCo
refuses to compile). The pieces are authored ``physics:approximation = none`` with
``newton:contactGap = 0`` like SimReady's Newton variant: authored ``convexHull`` they rested
36.5 mm inside the SimReady desk on Newton (``--newton-collider hull`` keeps that form, with
``newton:maxHullVertices`` so Newton does not clip hulls to 64 vertices). Pieces below ``MIN_PIECE_VOLUME`` or thinner than
``MIN_PIECE_THICKNESS`` are dropped. Mass is ``density * volume`` of the closed visual meshes
unless ``--mass`` is given; inertia is integrated over the same meshes. Articulated sources
(joints) are refused: this importer makes single rigid bodies only.

``OUT_DIR/SOURCE.json`` records provenance and the measured facts; the last line printed is a
ready-to-paste REALM task ``objects:`` entry (``kind: usd``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

IMPORTER_VERSION = 1
MIN_PIECE_VOLUME = 1e-9        # m^3 (1 mm^3), as Newton's own decomposition filter
MIN_PIECE_THICKNESS = 5e-4     # m; thinner hulls are degenerate for MuJoCo
CONVEX_RATIO = 1.15            # hull volume / mesh volume below this: one hull is the part
CONCAVE_RATIO = 1.5            # non-receivers decompose only between this ...
SHELL_RATIO = 3.0              # ... and this (above: a thin shell, collided as its hull)
# Open containers that must keep their cavity (realm.assets.catalog.RECEIVER_TAG_CATEGORIES).
RECEIVER_TAG_CATEGORIES = ("bowl", "box", "tray", "plate", "cup", "mug", "glass", "wineglass", "jug", "basket", "bin")
MAX_HULL_VERTICES = 64         # CoACD per-piece cap; also Newton's default hull limit
SINGLE_HULL_VERTICES = 128     # cap for a part collided as one hull (farthest-point sampled)
FRICTION = (1.0, 0.8)          # static, dynamic
SANE_MASS = (0.005, 3.0)       # kg; outside this the density or scale is probably wrong

# Densities (kg/m^3) for sand3d material kinds (``s3d.material`` names its Material "<kind>__<rgb>").
DENSITY_BY_KIND = {
    "oak": 750, "walnut": 650, "pine": 500, "birch": 670, "steel": 7850, "brushed_steel": 7850,
    "chrome": 7850, "aluminium": 2700, "brass": 8500, "copper": 8900, "painted_metal": 7850,
    "plastic": 950, "glossy_plastic": 950, "rubber": 1100, "glass": 2500, "ceramic": 2400,
    "fabric": 300, "velvet": 300, "leather": 900, "marble": 2700, "concrete": 2400,
}
DEFAULT_DENSITY = 600.0


def auto_mode(ratio, receiver):
    """``hull`` or ``decompose`` for one part from its hull/volume ratio.

    Receivers (open containers: the REALM receiver categories) keep their cavity: any concave part
    is decomposed. Other props decompose only moderately concave solids (a banana); a ratio
    above ``SHELL_RATIO`` is a thin shell (a hollow glass bottle, a can lid, a wire bail) whose
    CoACD pieces are wall-thin slabs a closing gripper tunnels through, so it collides as its
    hull, i.e. as the sealed product.
    """
    if ratio < CONVEX_RATIO:
        return "hull"
    if receiver:
        return "decompose"
    return "decompose" if CONCAVE_RATIO <= ratio < SHELL_RATIO else "hull"


def triangulate(counts, indices):
    """Fan-triangulate a face-vertex list; returns (F, 3) int."""
    tris, k = [], 0
    for n in counts:
        face = indices[k:k + n]
        tris.extend((face[0], face[i], face[i + 1]) for i in range(1, n - 1))
        k += n
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def mass_properties(v, f):
    """Volume, centroid and inertia (about the centroid, unit density) of a closed mesh.

    Signed tetrahedra from the origin (Tonon 2004 / Eberly); an inward-wound mesh is flipped.
    """
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    d = np.einsum("ij,ij->i", a, np.cross(b, c))        # 6 x tet volume
    vol = d.sum() / 6.0
    if vol < 0:
        d, vol = -d, -vol
    if vol <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = ((a + b + c) * d[:, None]).sum(0) / 24.0 / vol
    # second moments  integral x_i x_j dV over each tet with a vertex at the origin
    s = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            s[i, j] = (d * (2 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j])
                            + a[:, i] * b[:, j] + a[:, j] * b[:, i] + a[:, i] * c[:, j]
                            + a[:, j] * c[:, i] + b[:, i] * c[:, j] + b[:, j] * c[:, i])).sum() / 120.0
    s -= vol * np.outer(com, com)                         # about the centroid
    inertia = np.trace(s) * np.eye(3) - s
    return float(vol), com, inertia


def closed(f):
    """True when every edge is shared by exactly two triangles (watertight, manifold)."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(n == 2))


def hull(points):
    """(vertices, triangles, volume) of the convex hull, or None if it is degenerate."""
    from scipy.spatial import ConvexHull, QhullError

    pts = np.unique(np.round(points, 7), axis=0)
    if len(pts) < 4:
        return None
    try:
        h = ConvexHull(pts)
    except QhullError:
        return None
    used = np.unique(h.simplices)
    tris = np.searchsorted(used, h.simplices)
    verts = pts[used]
    # orient outward
    centre = verts.mean(0)
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = np.einsum("ij,ij->i", n, verts[tris[:, 0]] - centre) < 0
    tris[flip] = tris[flip][:, ::-1]
    return verts, tris, float(h.volume)


def simplify_hull(h, cap):
    """Hull of at most ``cap`` of h's vertices (farthest-point sampled) and its max inset (m).

    MuJoCo's convex collision cost grows with hull size and PhysX caps hulls at 255 vertices;
    the sampled hull lies inside the full one by the returned distance.
    """
    verts = h[0]
    if len(verts) <= cap:
        return h, 0.0
    chosen = [int(np.argmax(np.linalg.norm(verts - verts.mean(0), axis=1)))]
    dist = np.linalg.norm(verts - verts[chosen[0]], axis=1)
    while len(chosen) < cap:
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(verts - verts[k], axis=1))
    small = hull(verts[chosen])
    if small is None:
        return h, 0.0
    sv, st, _ = small
    normals = np.cross(sv[st[:, 1]] - sv[st[:, 0]], sv[st[:, 2]] - sv[st[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-18
    offsets = np.einsum("ij,ij->i", normals, sv[st[:, 0]])
    inset = float(np.max(verts @ normals.T - offsets, axis=1).max())   # max over dropped vertices
    return small, max(inset, 0.0)


def thickness(verts):
    """Smallest extent of the points along their principal axes."""
    c = verts - verts.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    proj = c @ vt.T
    return float((proj.max(0) - proj.min(0)).min())


def decompose(v, f, threshold, seed=0):
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(v, f), threshold=threshold, max_convex_hull=-1,
                            preprocess_mode="auto", decimate=True, max_ch_vertex=MAX_HULL_VERTICES, seed=seed)
    return [np.asarray(p[0], float) for p in parts]


def read_meshes(stage):
    """Visual meshes of the default prim in stage (metres, Z-up) coordinates."""
    from pxr import Usd, UsdGeom

    up = UsdGeom.GetStageUpAxis(stage)
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    fix = np.eye(4)
    if up == "Y":                                        # Y-up -> Z-up: +90 deg about X
        fix = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    cache = UsdGeom.XformCache()
    meshes = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        if len(pts) == 0:
            continue
        m = np.asarray(cache.GetLocalToWorldTransform(prim), float)   # row-vector convention
        world = np.c_[pts, np.ones(len(pts))] @ m @ fix.T
        tris = triangulate(mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get())
        meshes.append(dict(path=str(prim.GetPath()), v=world[:, :3] * mpu, f=tris))
    return meshes, up, mpu, fix


def material_kinds(stage):
    from pxr import UsdShade

    kinds = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Material):
            kinds.add(prim.GetName().split("__")[0])
    return sorted(kinds)


def joints_in(stage):
    from pxr import UsdPhysics

    return [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]


def author(out_path, src_path, xf, pieces, mass, com, inertia, meta, newton_collider="mesh"):
    """Write the wrapper stage. xf: 4x4 column-vector transform source(stage) -> object frame."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    src = Usd.Stage.Open(src_path)
    flat = src.Flatten()
    src_root = (src.GetDefaultPrim() or src.GetPseudoRoot()).GetPath()

    layer = Sdf.Layer.CreateNew(out_path)
    st = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    obj = UsdGeom.Xform.Define(st, "/obj")
    st.SetDefaultPrim(obj.GetPrim())
    visual = UsdGeom.Xform.Define(st, "/obj/visual")
    visual.AddTransformOp().Set(Gf.Matrix4d(*xf.T.flatten().tolist()))   # USD rows = column-vector transpose
    Sdf.CopySpec(flat, src_root, layer, Sdf.Path("/obj/visual/src"))
    if not st.GetPrimAtPath("/obj/visual/src").GetTypeName():
        st.GetPrimAtPath("/obj/visual/src").SetTypeName("Xform")
    # the source's per-link bodies collapse into /obj
    for prim in Usd.PrimRange(st.GetPrimAtPath("/obj/visual")):
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI, UsdPhysics.ArticulationRootAPI):
            if prim.HasAPI(api):
                prim.RemoveAPI(api)

    UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
    mapi = UsdPhysics.MassAPI.Apply(obj.GetPrim())
    mapi.CreateMassAttr(float(mass))
    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*[float(c) for c in com]))
    w, vecs = np.linalg.eigh(inertia * mass)
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] *= -1
    q = Gf.Matrix3d(*vecs.T.flatten().tolist()).ExtractRotation().GetQuat()   # rows = principal axes
    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(max(x, 1e-9)) for x in w]))
    mapi.CreatePrincipalAxesAttr(Gf.Quatf(float(q.GetReal()), *[float(x) for x in q.GetImaginary()]))

    pmat = UsdShade.Material.Define(st, "/obj/PhysicsMaterial")
    pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
    pm.CreateStaticFrictionAttr(FRICTION[0])
    pm.CreateDynamicFrictionAttr(FRICTION[1])
    pm.CreateRestitutionAttr(0.0)

    coll = UsdGeom.Scope.Define(st, "/obj/collision")
    UsdGeom.Imageable(coll).CreatePurposeAttr(UsdGeom.Tokens.guide)
    for k, (verts, tris) in enumerate(pieces):
        mesh = UsdGeom.Mesh.Define(st, f"/obj/collision/piece_{k:03d}")
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in verts])
        mesh.CreateFaceVertexCountsAttr([3] * len(tris))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in tris.flatten()])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        lo, hi = verts.min(0), verts.max(0)
        mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        if newton_collider == "hull":
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
            prim.AddAppliedSchema("NewtonMeshCollisionAPI")
            prim.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int, custom=False).Set(
                max(len(verts), MAX_HULL_VERTICES))
        else:
            # Each piece already is a convex hull. Authored as `none` (as SimReady's Newton variant
            # authors its meshes) Newton keeps it a triangle mesh; `convexHull` pieces rested
            # 36.5 mm inside the SimReady desk on Newton + MuJoCo-Warp. PhysX cooks a
            # dynamic `none` mesh as its convex hull, which is the same shape.
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
        prim.CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")
    obj.GetPrim().SetCustomDataByKey("realm:source", meta)
    layer.Save()


def import_asset(src, out_dir, name=None, category=None, density=None, mass=None, scale=None,
                 target_max_dim=None, collision="auto", threshold=0.1, source_meta=None, newton_collider="mesh"):
    from pxr import Usd

    src = os.path.abspath(src)
    stage = Usd.Stage.Open(src)
    if stage is None:
        raise RuntimeError(f"cannot open {src}")
    joints = joints_in(stage)
    if joints:
        raise ValueError(f"{src}: {len(joints)} joint(s); this importer makes single rigid bodies only")
    meshes, up, mpu, fix = read_meshes(stage)
    if not meshes:
        raise ValueError(f"{src}: no visual meshes")
    allv = np.concatenate([m["v"] for m in meshes])
    lo, hi = allv.min(0), allv.max(0)
    native = hi - lo
    s = float(scale) if scale else (float(target_max_dim) / float(native.max()) if target_max_dim else 1.0)
    t = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    # object frame: p_obj = s * (mpu * F p_src + t), F the up-axis fix; column-vector 4x4
    xf = np.eye(4)
    xf[:3, :3] = s * mpu * fix[:3, :3]
    xf[:3, 3] = s * t
    warnings = []

    receiver = category in RECEIVER_TAG_CATEGORIES
    vol_total, com_acc, parts_inertia, pieces, report = 0.0, np.zeros(3), [], [], []
    for m in meshes:
        v = s * (m["v"] + t)
        f = m["f"]
        is_closed = closed(f)
        vol, com, inertia = mass_properties(v, f)
        h = hull(v)
        entry = dict(mesh=m["path"].rsplit("/", 1)[-1], closed=is_closed, volume=vol,
                     hull_volume=h[2] if h else 0.0)
        if h is None or h[2] < MIN_PIECE_VOLUME or thickness(h[0]) < MIN_PIECE_THICKNESS:
            entry["collision"] = "dropped (degenerate)"
            report.append(entry)
            warnings.append(f"{entry['mesh']}: degenerate (flat or tiny), no collider")
            continue
        if not is_closed or vol <= 0:
            warnings.append(f"{entry['mesh']}: not watertight; mass uses its hull")
            vol, com, inertia = mass_properties(h[0], h[1])
        ratio = h[2] / vol if vol > 0 else float("inf")
        mode = collision if collision != "auto" else auto_mode(ratio, receiver)
        if mode == "hull":
            small, inset = simplify_hull(h, SINGLE_HULL_VERTICES)
            got = [small]
            entry["hull_inset_mm"] = round(1000 * inset, 2)
        else:
            # CoACD's own vertex cap is loose (1,600-vertex pieces seen); MuJoCo-Warp rested
            # props on such pieces 8-17 mm inside the desk, so every piece is resampled.
            got = [simplify_hull(g, MAX_HULL_VERTICES)[0] if g else None
                   for g in (hull(p) for p in decompose(v, f, threshold))]
        kept = [(g[0], g[1]) for g in got
                if g is not None and g[2] >= MIN_PIECE_VOLUME and thickness(g[0]) >= MIN_PIECE_THICKNESS]
        entry.update(collision=mode, hull_ratio=round(ratio, 3), pieces=len(kept), dropped=len(got) - len(kept))
        report.append(entry)
        pieces.extend(kept)
        vol_total += vol
        com_acc += vol * com
        parts_inertia.append((vol, com, inertia))
    if not pieces:
        raise ValueError(f"{src}: no usable collision geometry")
    com = com_acc / vol_total
    inertia = np.zeros((3, 3))
    for vol, c, ii in parts_inertia:                      # parallel-axis to the common centroid
        r = c - com
        inertia += ii + vol * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    inertia /= vol_total                                  # per unit mass

    kinds = material_kinds(stage)
    if density is None:
        known = [DENSITY_BY_KIND[k] for k in kinds if k in DENSITY_BY_KIND]
        density = float(np.mean(known)) if known else DEFAULT_DENSITY
    m_kg = float(mass) if mass else density * vol_total
    if not (SANE_MASS[0] <= m_kg <= SANE_MASS[1]):
        warnings.append(f"mass {m_kg:.4f} kg outside {SANE_MASS}; check --density/--scale")
    extent = native * s
    if extent.max() > 1.0 or extent.max() < 0.01:
        warnings.append(f"extent {np.round(extent, 4).tolist()} m looks mis-scaled; use --target-max-dim")

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "model.usda")
    if os.path.exists(out):
        os.remove(out)
    with open(src, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    name = name or os.path.basename(os.path.normpath(out_dir))
    meta = dict(importer="tooling/sand3d_import.py", importer_version=IMPORTER_VERSION,
                source_usda=src, source_sha256=sha, **(source_meta or {}))
    author(out, src, xf, pieces, m_kg, com, inertia, {k: str(v) for k, v in meta.items()}, newton_collider)
    facts = dict(name=name, category=category, model=out, extent=[round(float(x), 5) for x in extent],
                 origin_offset=[0.0, 0.0, round(float(extent[2]) / 2, 5)], scale=s, up_axis_in=up,
                 meters_per_unit_in=mpu, mass_kg=round(m_kg, 5), density=density, volume_m3=vol_total,
                 center_of_mass=[round(float(c), 5) for c in com], material_kinds=kinds,
                 collision_pieces=len(pieces), meshes=report, warnings=warnings, **meta)
    with open(os.path.join(out_dir, "SOURCE.json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    return facts


def task_entry(facts, path_expr):
    """A REALM DROID task ``objects:`` entry for the imported prop (authored at native size)."""
    e = facts["extent"]
    return {"name": facts["name"], "role": "distractor", "kind": "usd", "usd_path": path_expr,
            "bounding_box": e, "native_extent": e, "native_origin_offset": facts["origin_offset"],
            "semantic_class": (facts["category"] or facts["name"]).replace("_", " "),
            "relative_bbox_position": [0.2, 0.3, 0.0]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", help="sand3d .usda export")
    ap.add_argument("out_dir", nargs="?", help="output directory (model.usda + SOURCE.json)")
    ap.add_argument("--manifest", help="YAML list of {src, out_dir, ...same keys as the flags}")
    ap.add_argument("--name")
    ap.add_argument("--category")
    ap.add_argument("--density", type=float, help="kg/m^3 (default: from sand3d material kinds)")
    ap.add_argument("--mass", type=float, help="kg; overrides density")
    ap.add_argument("--scale", type=float, help="uniform scale applied to the source")
    ap.add_argument("--target-max-dim", type=float, help="uniform scale so the largest extent is this (m)")
    ap.add_argument("--collision", default="auto", choices=("auto", "hull", "decompose"))
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="CoACD concavity threshold (0.05 doubles the pieces; two such receivers "
                         "overflowed MJWarp's 400-contact DROID buffer)")
    ap.add_argument("--newton-collider", default="mesh", choices=("mesh", "hull"),
                    help="author pieces as `none` meshes (default) or `convexHull` (sinks on Newton)")
    ap.add_argument("--asset-root", default=os.environ.get("REALM_ASSET_ROOT_HOST"),
                    help="host path of /data/realm_assets, to print ${REALM_ASSET_ROOT} paths")
    args = ap.parse_args(argv)
    jobs = []
    if args.manifest:
        import yaml

        with open(args.manifest) as fh:
            jobs = yaml.safe_load(fh)
    elif args.src and args.out_dir:
        jobs = [dict(src=args.src, out_dir=args.out_dir, name=args.name, category=args.category,
                     density=args.density, mass=args.mass, scale=args.scale,
                     target_max_dim=args.target_max_dim, collision=args.collision, threshold=args.threshold)]
    else:
        ap.error("give SRC OUT_DIR or --manifest")
    for job in jobs:
        job.setdefault("newton_collider", args.newton_collider)
    failures = 0
    for job in jobs:
        job = {k: v for k, v in job.items() if v is not None}
        meta_file = os.path.join(os.path.dirname(os.path.abspath(job["src"])), "row.json")
        if os.path.exists(meta_file) and "source_meta" not in job:
            with open(meta_file) as fh:
                row = json.load(fh)
            job["source_meta"] = {k: row.get(k) for k in ("id", "repo", "asset_id", "attribution", "license",
                                                         "source_license", "f_score", "sand3d_version")
                                  if row.get(k) is not None}
        try:
            facts = import_asset(**job)
        except Exception as exc:                          # report and continue with the next asset
            failures += 1
            print(f"FAILED {job['src']}: {type(exc).__name__}: {exc}")
            continue
        out = os.path.abspath(facts["model"])
        root = os.path.abspath(args.asset_root) if args.asset_root else None
        expr = out.replace(root, "${REALM_ASSET_ROOT}", 1) if root and out.startswith(root) else out
        print(f"OK {facts['name']}: extent {facts['extent']} m, mass {facts['mass_kg']} kg, "
              f"{facts['collision_pieces']} collider(s), kinds {facts['material_kinds']}")
        for w in facts["warnings"]:
            print(f"   warning: {w}")
        print("   entry: " + json.dumps(task_entry(facts, expr)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
