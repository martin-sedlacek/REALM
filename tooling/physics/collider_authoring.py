"""A-R9 carcass check (host, pxr, read only): where an asset authors its colliders, and what the USD physics parser
makes of them.

    uv run --with usd-core==26.11 python -m tooling.physics.collider_authoring usd custom_assets/impact_drawer/usd/cabinet.usd
    uv run --with usd-core==26.11 python -m tooling.physics.collider_authoring scan --out tmp/r15/collider_authoring

``usd``: one row per prim carrying ``UsdPhysics.CollisionAPI`` / ``MeshCollisionAPI`` or a rigid body: its type,
whether it is a gprim, the approximation, ``collisionEnabled``, the purpose, the rigid body it belongs to and the
gprims under it (how many carry a collision API). Then the shapes OpenUSD's physics parser
(``UsdPhysics.LoadUsdPhysicsFromRange`` / ``UsdPhysicsLoadStageFromPrimRange``) reports per body: Newton's importer
builds from exactly that list (newton 1.9 ``_src/usd/utils.py:1465`` ``load_physics_from_range``), and omni.physx 110.4
in the release image loads through the same parser (``UsdPhysics:loadFromRange``, ``reportObjectDesc:shape`` in
``libomni.physx.plugin.so``).

``scan``: every USD the ten twins load (each object of every plan, all settings, seeds 1234 and 2026: the declared
file, and for a registry stand-in the source it wraps and the SimReady package PhysX spawns instead), searched for the
pattern of the cabinet's carcass: a collision API on a prim that is not a gprim (an Xform or a Scope), whose gprims
carry none. The parser warns "CollisionAPI applied to an unknown UsdGeomGPrim type" and reports no shape for such a
prim, so the gprims under it collide on neither engine. Nothing is built, written or cached under the asset root
(a wrapper is scanned only if its cached build already exists).

Module scope: stdlib + numpy; pxr is imported where it is used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEEDS = (1234, 2026)
COLLISION_APIS = ("PhysicsCollisionAPI", "PhysicsMeshCollisionAPI")


# ------------------------------------------------------------------------------------------------
# host-testable rule (plain rows)
# ------------------------------------------------------------------------------------------------
def orphan_collision_prims(rows) -> list:
    """The prims of ``rows`` (:func:`prim_rows`) carrying a collision API without being a gprim whose gprims carry
    none: the parser reports no shape for them, so their geometry collides on neither engine."""
    return [r for r in rows if r["collision_api"] and not r["gprim"] and r["gprims_under"]
            and not r["gprims_under_with_api"]]


def body_summary(rows, shapes) -> dict:
    """Per rigid body: the authored collision prims (by kind) and the parser's shapes, enabled and disabled."""
    out = defaultdict(lambda: dict(collision_prims=0, orphan_prims=0, shapes=0, enabled_shapes=0))
    for r in rows:
        if r["collision_api"]:
            out[r["body"]]["collision_prims"] += 1
    for r in orphan_collision_prims(rows):
        out[r["body"]]["orphan_prims"] += 1
    for s in shapes:
        out[s["body"]]["shapes"] += 1
        out[s["body"]]["enabled_shapes"] += int(bool(s["enabled"]))
    return dict(out)


# ------------------------------------------------------------------------------------------------
# pxr
# ------------------------------------------------------------------------------------------------
def _expand(path: str) -> str:
    from realm.assets.catalog import expand_path

    return expand_path(str(path))


def _body_of(prim) -> str:
    from pxr import UsdPhysics

    p = prim
    while p and p.GetPath().pathString != "/":
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return p.GetPath().pathString
        p = p.GetParent()
    return "static"


def prim_rows(stage) -> list:
    "One row per prim with a collision API or a rigid body (see the module doc)."
    from pxr import Usd, UsdGeom, UsdPhysics

    rows = []
    for prim in stage.Traverse():
        apis = [a for a in prim.GetAppliedSchemas() if a in COLLISION_APIS]
        body = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        if not apis and not body:
            continue
        gprims = [p for p in Usd.PrimRange(prim) if p != prim and p.IsA(UsdGeom.Gprim)]
        enabled = prim.GetAttribute("physics:collisionEnabled")
        approx = prim.GetAttribute("physics:approximation")
        rows.append(dict(
            path=prim.GetPath().pathString, type=prim.GetTypeName() or "(typeless)", gprim=prim.IsA(UsdGeom.Gprim),
            collision_api=bool(apis), apis=apis, rigid_body=body,
            approximation=approx.Get() if approx and approx.HasAuthoredValue() else None,
            collision_enabled=None if not apis else bool(enabled.Get()) if enabled else True,
            purpose=UsdGeom.Imageable(prim).GetPurposeAttr().Get() if prim.IsA(UsdGeom.Imageable) else None,
            body=_body_of(prim), gprims_under=len(gprims),
            gprims_under_with_api=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in gprims),
            points=_points(prim)))
    return rows


def _points(prim):
    from pxr import UsdGeom

    if not prim.IsA(UsdGeom.Mesh):
        return None
    pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
    return len(pts) if pts is not None else 0


def parser_shapes(stage) -> list:
    "The shapes OpenUSD's physics parser reports (every shape kind), each with its body and ``collisionEnabled``."
    from pxr import Sdf, UsdPhysics

    load = getattr(UsdPhysics, "UsdPhysicsLoadStageFromPrimRange", None) or UsdPhysics.LoadUsdPhysicsFromRange
    out = []
    for key, (paths, descs) in load(stage, [Sdf.Path("/")]).items():
        kind = str(key).split(".")[-1]
        if not kind.endswith("Shape"):
            continue
        for path, desc in zip(paths, descs):
            body = desc.rigidBody.pathString if desc.rigidBody and not desc.rigidBody.isEmpty else "static"
            out.append(dict(path=path.pathString, kind=kind, body=body, enabled=bool(desc.collisionEnabled)))
    return out


def inspect_usd(path: str) -> dict:
    "Rows, parser shapes, orphans and the per-body summary of one USD file."
    from pxr import Usd

    stage = Usd.Stage.Open(_expand(path))
    if stage is None:
        raise FileNotFoundError(path)
    rows = prim_rows(stage)
    shapes = parser_shapes(stage)
    return dict(usd=str(path), rows=rows, shapes=shapes, orphans=orphan_collision_prims(rows),
                bodies=body_summary(rows, shapes))


def newton_shapes(path: str, prim: str = "/World/envs/env_0/object", resolve: bool = False) -> dict:
    """{body: [shape rows]} of Newton's importer (``ModelBuilder.add_usd``, finalised on the Warp CPU device) for the
    asset referenced at ``prim`` of a Z-up stage, with the schema resolvers Isaac Lab passes (isaaclab_newton
    ``physics/newton_builder.py:95``). REALM's articulated spawn edits (fixed root joint, materials, the Newton
    joint-limit solref: ``realm.sim.objects.usd_spawner``) author no collider, so the shape list is the spawn's.
    ``resolve``: REALM's build-time collision-API rule first (``realm.sim.mass.resolve_collision_api_prims``) and
    Newton's CoACD calls on REALM's route (``realm.sim.newton_coacd_import``, needs ``coacd``), as the spawn does.
    Every colliding shape also carries its points in the stage (env) frame at the reset pose (``points``).
    Needs newton + warp (the release image's, on ``PYTHONPATH``); module scope never imports them."""
    import newton
    import warp as wp
    from newton import GeoType, ShapeFlags
    from newton.usd import SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx
    from pxr import Usd, UsdGeom, UsdPhysics

    src = Usd.Stage.Open(_expand(path))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    root = stage.DefinePrim(prim, "Xform")
    root.GetReferences().AddReference(_expand(path), src.GetDefaultPrim().GetPath())
    resolved = []
    if resolve:
        from realm.sim.mass import resolve_collision_api_prims
        from realm.sim.newton_coacd_import import install

        install()
        resolved = resolve_collision_api_prims(root, "newton")
    builder = newton.ModelBuilder()
    builder.add_usd(stage, root_path="/World", load_visual_shapes=True, hide_collision_shapes=True,
                    schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx(), SchemaResolverMjc()])
    model = builder.finalize(device="cpu")
    bodies, labels = list(model.body_label), list(model.shape_label)
    body_of, flags, types = model.shape_body.numpy(), model.shape_flags.numpy(), model.shape_type.numpy()
    xform, scale, body_q = model.shape_transform.numpy(), model.shape_scale.numpy(), model.body_q.numpy()
    out = defaultdict(list)
    for i, label in enumerate(labels):
        mesh = builder.shape_source[i]
        collides = bool(flags[i] & int(ShapeFlags.COLLIDE_SHAPES))
        row = dict(shape=label, kind=GeoType(int(types[i])).name, collides=collides,
                   vertices=len(mesh.vertices) if mesh is not None and hasattr(mesh, "vertices") else None)
        if collides and mesh is not None and hasattr(mesh, "vertices"):
            pts = _apply(xform[i], np.asarray(mesh.vertices, float) * scale[i])
            row["points"] = (_apply(body_q[body_of[i]], pts) if body_of[i] >= 0 else pts).round(6).tolist()
        out[bodies[body_of[i]] if body_of[i] >= 0 else "static"].append(row)
    return dict(usd=str(path), warp=wp.__version__, device="cpu", resolved=resolved, bodies=dict(out))


def _apply(transform, points):
    "A Warp transform (px, py, pz, qx, qy, qz, qw) applied to points."
    from scipy.spatial.transform import Rotation

    t = np.asarray(transform, float)
    return Rotation.from_quat(t[3:7]).apply(points) + t[:3]


# ------------------------------------------------------------------------------------------------
# the drawer bays (A-R10): carcass pieces against each drawer's stroke and the handle approach volume
# ------------------------------------------------------------------------------------------------
#: The handle approach volume: the bar collider's span widened by this along the cabinet front, above / below it,
#: and from the drawer's front face out to this beyond the bar (m): where the fingers go for a pinch or a push.
APPROACH_SIDE_M, APPROACH_UPDOWN_M, APPROACH_OUT_M = 0.05, 0.06, 0.12


def convex_intersection(a, b) -> tuple:
    """(volume m^3, inscribed radius m) of the intersection of the convex hulls of point sets ``a`` and ``b``
    (halfspace intersection about the Chebyshev centre; 0, 0 when they do not overlap)."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    hs = np.vstack([ConvexHull(a).equations, ConvexHull(b).equations])
    norm = np.linalg.norm(hs[:, :3], axis=1)
    lp = linprog([0, 0, 0, -1], A_ub=np.c_[hs[:, :3], norm], b_ub=-hs[:, 3], bounds=[(None, None)] * 3 + [(0, None)])
    if not lp.success or lp.x[3] < 1e-6:
        return 0.0, 0.0
    return float(ConvexHull(HalfspaceIntersection(hs, lp.x[:3]).intersections).volume), float(lp.x[3])


def approach_box(drawer_boxes) -> np.ndarray:
    """The 8 corners of the handle approach volume of one drawer (its colliders' points, file frame: x across the
    front, y up, z out): the bar collider (the thin box widest along x), the front plate (the box thinnest along z)."""
    bar = max(drawer_boxes, key=lambda b: np.ptp(b[:, 0]) if max(np.ptp(b[:, 1]), np.ptp(b[:, 2])) < 0.03 else 0.0)
    plate = min(drawer_boxes, key=lambda b: np.ptp(b[:, 2]) / max(np.ptp(b[:, 0]) * np.ptp(b[:, 1]), 1e-9))
    lo, hi = bar.min(0), bar.max(0)
    xs = (lo[0] - APPROACH_SIDE_M, hi[0] + APPROACH_SIDE_M)
    ys = (lo[1] - APPROACH_UPDOWN_M, hi[1] + APPROACH_UPDOWN_M)
    zs = (plate[:, 2].max(), hi[2] + APPROACH_OUT_M)
    return np.array([(x, y, z) for x in xs for y in ys for z in zs])


def bay_check(result: dict, axis=(0.0, 0.0, 1.0), stroke_m: float = 0.3, carcass: str = "base_link") -> dict:
    """Per drawer of a :func:`newton_shapes` result (``resolve``): the intersection of the carcass pieces with the
    drawer's colliders swept over its stroke along ``axis`` (file frame) and with its handle approach volume."""
    bodies = result["bodies"]
    key = next(k for k in bodies if k.endswith("/" + carcass))
    pieces = [np.asarray(s["points"]) for s in bodies[key] if s.get("points")]
    shift = np.asarray(axis, float) * stroke_m
    out = dict(pieces=len(pieces), drawers={})
    for name in sorted(k for k in bodies if k != key and any(s.get("points") for s in bodies[k])):
        boxes = [np.asarray(s["points"]) for s in bodies[name] if s.get("points")]
        swept = [(convex_intersection(p, np.vstack([b, b + shift])), i) for p in pieces for i, b in enumerate(boxes)]
        approach = approach_box(boxes)
        hits = [convex_intersection(p, approach) for p in pieces]
        out["drawers"][name.rsplit("/", 1)[-1]] = dict(
            swept_m3=sum(v for (v, _), _ in swept), swept_depth_m=max(r for (_, r), _ in swept),
            swept_pairs=sum(v > 0 for (v, _), _ in swept), approach_m3=sum(v for v, _ in hits),
            approach_depth_m=max(r for _, r in hits), approach=[approach.min(0).tolist(), approach.max(0).tolist()])
    return out


def bay_picture(result: dict, check: dict, png, drawers=("drawer_blender_cut_00", "drawer_blender_cut_02"),
                axis=(0.0, 0.0, 1.0), stroke_m: float = 0.3, carcass: str = "base_link",
                label: str = "Newton, REALM CoACD") -> None:
    "Sections through each drawer's bar (file y): carcass pieces, the drawer closed and open, its approach volume."
    import itertools

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull

    def section(pts, c):
        v = pts[ConvexHull(pts).vertices]
        cut = [a + (c - a[1]) / (b[1] - a[1]) * (b - a) for a, b in itertools.combinations(v, 2)
               if (a[1] - c) * (b[1] - c) < 0]
        if len(cut) < 3:
            return None
        q = np.array(cut)[:, [0, 2]]
        try:
            return q[ConvexHull(q).vertices]
        except Exception:  # noqa: BLE001 - a degenerate section is not drawn
            return None

    bodies = result["bodies"]
    key = next(k for k in bodies if k.endswith("/" + carcass))
    pieces = [np.asarray(s["points"]) for s in bodies[key] if s.get("points")]
    fig, axes = plt.subplots(1, len(drawers), figsize=(6.5 * len(drawers), 6))
    for ax, name in zip(np.atleast_1d(axes), drawers):
        body = next(k for k in bodies if k.endswith("/" + name))
        boxes = [np.asarray(s["points"]) for s in bodies[body] if s.get("points")]
        lo, hi = (np.asarray(v) for v in check["drawers"][name]["approach"])
        c = 0.5 * (lo[1] + hi[1])
        for p in pieces:
            poly = section(p, c)
            if poly is not None:
                ax.fill(poly[:, 0], poly[:, 1], color="0.55", alpha=0.6, lw=0.5, ec="k")
        for off, col in ((0.0, "tab:blue"), (stroke_m, "tab:orange")):
            for b in boxes:
                poly = section(b + np.asarray(axis) * off, c)
                if poly is not None:
                    ax.fill(poly[:, 0], poly[:, 1], fc="none", ec=col, lw=1.2)
        ax.add_patch(plt.Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fc="none", ec="tab:green", ls="--"))
        ax.set_aspect("equal")
        ax.set_xlabel("x across the cabinet front (m)")
        ax.set_ylabel("z out of the front (m)")
        ax.set_title(f"{name}: section at y = {c:.3f} m through its bar\ngrey: carcass pieces ({label}); "
                     "blue: drawer closed; orange: open 0.3 m; green: approach", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=130)


def newton_markdown(result: dict) -> str:
    lines = [f"# Newton shapes per body: `{result['usd']}` (warp {result['warp']}, {result['device']})", "",
             "| body | shapes | colliding | colliding shapes (kind, vertices) |", "|---|---|---|---|"]
    for body, shapes in result["bodies"].items():
        hit = [s for s in shapes if s["collides"]]
        lines.append(f"| `{body}` | {len(shapes)} | {len(hit)} | "
                     + (", ".join(f"{s['shape'].rsplit('/', 1)[-1]} ({s['kind']}, {s['vertices']})" for s in hit)
                        or "none") + " |")
    return "\n".join(lines) + "\n"


#: PhysX's convexDecomposition parameters (PhysxSchema generatedSchema.usda in the release image, omni.usd.schema.physx
#: 110.4.4: physxConvexDecompositionCollision defaults; the cabinet authors none).
PHYSX_DECOMPOSITION = dict(maxConvexHulls=32, maxNumVerticesPerCH=64, resolution=500000,
                           minimumVolumePercentErrorAllowed=10.0, shrinkWrap=False)


def physx_approximation(result: dict, usd: str, mesh_path: str, carcass: str = "base_link") -> dict:
    """``result`` (:func:`newton_shapes`) with the carcass pieces replaced by V-HACD 4 (``vhacdx``, the library PhysX
    cooks a ``convexDecomposition`` with) at PhysX's parameters on the mesh at ``mesh_path``: a host approximation of
    PhysX's pieces (same algorithm and settings, not PhysX's build; the GPU dump decides)."""
    import vhacdx
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(_expand(usd))         # held: a prim of a released stage is invalid
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path))
    m = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    pts = np.array([m.Transform(Gf.Vec3d(*map(float, p))) for p in mesh.GetPointsAttr().Get()])
    counts, idx = mesh.GetFaceVertexCountsAttr().Get(), np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    tris, k = [], 0
    for c in counts:
        f = idx[k:k + c]
        tris += [[f[0], f[i], f[i + 1]] for i in range(1, c - 1)]
        k += c
    parts = vhacdx.compute_vhacd(pts, np.asarray(tris, np.uint32), asyncACD=False, **PHYSX_DECOMPOSITION)
    key = next(b for b in result["bodies"] if b.endswith("/" + carcass))
    out = dict(result, decomposition=f"V-HACD 4 (vhacdx) {PHYSX_DECOMPOSITION}",
               bodies=dict(result["bodies"], **{key: [dict(shape=f"vhacd_{i}", kind="CONVEX_MESH", collides=True,
                                                           vertices=len(v), points=np.asarray(v).round(6).tolist())
                                                      for i, (v, _) in enumerate(parts)]}))
    return out


# ------------------------------------------------------------------------------------------------
# the twins' files
# ------------------------------------------------------------------------------------------------
def _registry_files(usd_path: str, size) -> list:
    """(role, path) of the files behind a registry stand-in, read only: its source, the SimReady package PhysX
    spawns, and its wrapper if a build of it is already cached (never built here)."""
    from realm.assets.catalog import asset_root
    from realm.assets.registry import registry
    from realm.assets.shipped import package_usd
    from realm.assets.wrappers import build_inputs, cache_path, is_built, key_of, source_usd

    reg = registry()
    key = key_of(usd_path, reg)
    if key is None:
        return []
    row = reg[key]
    root = Path(asset_root()) / "bimanual"      # where the asset fetch puts the sources and the wrapper cache
    out = []
    if row.get("source"):
        src = source_usd(row["source"], root)
        if src is not None:
            out.append(("source", str(src)))
    if row.get("package"):
        pkg, _token = package_usd(row["package"])
        if pkg is not None:
            out.append(("physx package", str(pkg)))
    if is_built(row):
        cached = cache_path(key, build_inputs(row, size), root)
        if cached.exists():
            out.append(("wrapper (cached)", str(cached)))
    return out


def twin_files(seeds=SEEDS) -> dict:
    """{file: {"tasks", "objects", "roles"}} of every USD the ten twins load over every setting and ``seeds``."""
    import numpy as np

    from tooling.common import TWIN_TASKS
    from tooling.gallery.cells import kinds
    from tooling.physics.layout_diversity import plan_one

    files = defaultdict(lambda: dict(tasks=set(), objects=set(), roles=set()))
    for task in TWIN_TASKS:
        for kind in kinds():
            for seed in seeds:
                try:
                    plan = plan_one("DROID", task, kind, np.random.default_rng(seed), 0, seed)
                except NotImplementedError:      # a declared (setting, task type) refusal loads nothing
                    break
                for obj in plan["env_specs"][0]["objects"]:
                    if not obj.get("usd_path"):
                        continue
                    size = obj.get("native_extent") or obj.get("bounding_box")
                    # a registry stand-in's declared path is logical: the spawn opens its wrapper (built from the
                    # source), PhysX the package; anything else is opened as declared
                    entries = (_registry_files(obj["usd_path"], tuple(size) if size else None)
                               or [("declared", _expand(obj["usd_path"]))])
                    for role, path in entries:
                        f = files[os.path.normpath(path)]
                        f["tasks"].add(task)
                        f["objects"].add(obj["name"])
                        f["roles"].add(role)
    return {k: {kk: sorted(vv) for kk, vv in v.items()} for k, v in sorted(files.items())}


def scan(seeds=SEEDS) -> dict:
    "Every twin file (:func:`twin_files`) with its orphan collision prims; a file that does not open is listed."
    out = []
    for path, meta in twin_files(seeds).items():
        row = dict(usd=path, **meta)
        if not Path(path).is_file():
            out.append(dict(row, status="missing"))
            continue
        try:
            facts = inspect_usd(path)
        except Exception as exc:  # noqa: BLE001 - a file that fails to open is a row, not a crash
            out.append(dict(row, status=f"error: {type(exc).__name__}: {exc}"[:200]))
            continue
        out.append(dict(row, status="ok", orphans=[dict(path=o["path"], type=o["type"], body=o["body"],
                                                        approximation=o["approximation"], gprims=o["gprims_under"])
                                                   for o in facts["orphans"]],
                        bodies=len([b for b in facts["bodies"] if b != "static"]), shapes=len(facts["shapes"])))
    return dict(seeds=list(seeds), files=out)


def weighed_body_rows(stage) -> list:
    """Per rigid body: whether it authors a mass (``physics:mass`` > 0 or ``physics:density`` > 0 on the body or any
    collider under it), and the colliders PhysX weighs that Newton does not: collision-disabled gprims (PhysX keeps
    them as shapes and gives them mass at the default density) and gprims under a collision-API non-gprim
    (:func:`collision_api_prims`, which omni.physx applies to them). ``extra_kg``: their convex-hull volume at
    1000 kg/m^3, what PhysX adds to a body with no authored mass."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    from realm.sim.mass import collision_api_prims

    xc = UsdGeom.XformCache()
    orphan = {g.GetPath() for _, gs in collision_api_prims(stage.GetPseudoRoot()) for g in gs}

    def mass_of(p):
        for name in ("physics:mass", "physics:density"):
            a = p.GetAttribute(name)
            if a and a.HasAuthoredValue() and (a.Get() or 0) > 0:
                return True
        return False

    def hull(g):
        if not g.IsA(UsdGeom.Mesh):
            return 0.0
        pts = UsdGeom.Mesh(g).GetPointsAttr().Get()
        if pts is None or len(pts) < 4:
            return 0.0
        m = np.asarray(xc.GetLocalToWorldTransform(g), float)
        world = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ m
        try:
            return float(ConvexHull(world[:, :3]).volume)
        except Exception:  # noqa: BLE001 - a flat mesh weighs nothing
            return 0.0

    rows = []
    for body in stage.Traverse():
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        parts = [g for g in Usd.PrimRange(body, Usd.TraverseInstanceProxies()) if g.IsA(UsdGeom.Gprim)
                 and rigid_body(g) == body]
        authored = mass_of(body) or any(mass_of(g) for g in parts)
        disabled = [g for g in parts if g.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(g).GetCollisionEnabledAttr().Get() is False]
        under = [g for g in parts if g.GetPath() in orphan]
        extra = disabled + under
        rows.append(dict(body=body.GetPath().pathString, authored_mass=authored,
                         kinematic=bool(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()),
                         disabled_colliders=[g.GetPath().pathString for g in disabled],
                         under_collision_api=[g.GetPath().pathString for g in under],
                         extra_kg=round(sum(hull(g) for g in extra) * 1000.0, 4)))
    return rows


def rigid_body(prim):
    "The nearest ancestor of ``prim`` (or itself) with a rigid body API, or None."
    from pxr import UsdPhysics

    p = prim
    while p and p.GetPath().pathString != "/":
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return p
        p = p.GetParent()
    return None


def mass_scan(seeds=SEEDS) -> list:
    """Every rigid body of every file the ten twins load (:func:`twin_files`) that authors no mass and carries
    colliders PhysX weighs and Newton does not (:func:`weighed_body_rows`)."""
    from pxr import Usd

    out = []
    for path, meta in twin_files(seeds).items():
        if not Path(path).is_file():
            continue
        stage = Usd.Stage.Open(path)
        for r in weighed_body_rows(stage):
            if not r["authored_mass"] and (r["disabled_colliders"] or r["under_collision_api"]):
                out.append(dict(r, usd=path, **meta))
    return out


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def usd_markdown(facts: dict) -> str:
    lines = [f"# Collider authoring: `{facts['usd']}`", "",
             "| prim | type | gprim | collision API | approximation | collisionEnabled | purpose | body "
             "| gprims under (with API) | points |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in facts["rows"]:
        lines.append(f"| `{r['path']}` | {r['type']} | {'yes' if r['gprim'] else 'no'} | "
                     f"{', '.join(r['apis']) or '-'} | {r['approximation'] or '-'} | "
                     f"{'-' if r['collision_enabled'] is None else r['collision_enabled']} | {r['purpose'] or '-'} | "
                     f"`{r['body']}` | {r['gprims_under']} ({r['gprims_under_with_api']}) | "
                     f"{'-' if r['points'] is None else r['points']} |")
    lines += ["", "Parser shapes per body (OpenUSD UsdPhysics parser):", "",
              "| body | collision prims | orphan prims | parser shapes | enabled shapes |", "|---|---|---|---|---|"]
    for body, b in sorted(facts["bodies"].items()):
        lines.append(f"| `{body}` | {b['collision_prims']} | {b['orphan_prims']} | {b['shapes']} | "
                     f"{b['enabled_shapes']} |")
    return "\n".join(lines) + "\n"


def scan_markdown(result: dict) -> str:
    files = result["files"]
    hits = [f for f in files if f.get("orphans")]
    lines = ["# Collider authoring scan of the ten twins", "",
             f"{len(files)} files (seeds {result['seeds']}, every ready setting); "
             f"{sum(f['status'] == 'ok' for f in files)} opened, {sum(f['status'] == 'missing' for f in files)} "
             f"missing; {len(hits)} with a collision API on a non-gprim whose gprims carry none.", "",
             "| file | roles | tasks | orphan collision prims |", "|---|---|---|---|"]
    for f in files:
        if f["status"] != "ok" or f.get("orphans"):
            what = "; ".join(f"`{o['path']}` ({o['type']}, {o['approximation']}, {o['gprims']} gprims)"
                             for o in f.get("orphans", [])) or f["status"]
            lines.append(f"| `{f['usd']}` | {', '.join(f['roles'])} | {', '.join(f['tasks'])} | {what} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("usd", help="the table of one USD file")
    one.add_argument("usd")
    one.add_argument("--json", type=Path, default=None)
    nwt = sub.add_parser("newton", help="Newton's shapes per body on the Warp CPU device (newton + warp needed)")
    nwt.add_argument("usd")
    nwt.add_argument("--json", type=Path, default=None)
    nwt.add_argument("--resolve", action="store_true", help="apply REALM's collision-API rule and its CoACD route")
    bays = sub.add_parser("bays", help="carcass pieces vs each drawer's stroke and approach (a newton --resolve JSON)")
    bays.add_argument("json", type=Path)
    bays.add_argument("--png", type=Path, default=None)
    bays.add_argument("--physx-approx", dest="physx_approx", default=None, metavar="USD:MESH",
                      help="replace the carcass pieces by V-HACD at PhysX's parameters on this mesh (needs vhacdx)")
    ms = sub.add_parser("masses", help="bodies without an authored mass that PhysX weighs with extra colliders")
    ms.add_argument("--json", type=Path, default=None)
    many = sub.add_parser("scan", help="every USD the ten twins load")
    many.add_argument("--out", type=Path, required=True, help="output stem: <out>.json, <out>.md")
    many.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args(argv)
    if args.cmd == "usd":
        facts = inspect_usd(args.usd)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(facts, indent=1) + "\n")
        print(usd_markdown(facts))
        return 1 if facts["orphans"] else 0
    if args.cmd == "newton":
        result = newton_shapes(args.usd, resolve=args.resolve)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, indent=1) + "\n")
        print(newton_markdown(result))
        return 0
    if args.cmd == "masses":
        rows = mass_scan()
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(rows, indent=1) + "\n")
        for r in sorted(rows, key=lambda r: -r["extra_kg"]):
            print(f"{r['extra_kg']:9.4f} kg  {r['body']}  ({len(r['disabled_colliders'])} disabled, "
                  f"{len(r['under_collision_api'])} under a collision-API prim)  {r['usd']}  {r['roles']}  {r['tasks']}")
        return 0
    if args.cmd == "bays":
        result = json.loads(args.json.read_text())
        label = "Newton, REALM CoACD"
        if args.physx_approx:
            usd, mesh = args.physx_approx.rsplit(":", 1)
            result, label = physx_approximation(result, usd, mesh), "PhysX's V-HACD settings, host approximation"
        check = bay_check(result)
        if args.png:
            args.png.parent.mkdir(parents=True, exist_ok=True)
            bay_picture(result, check, args.png, label=label)
        print(json.dumps(check, indent=1))
        return 0
    result = scan(args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    text = scan_markdown(result)
    args.out.with_suffix(".md").write_text(text)
    print(text)
    return 1 if any(f.get("orphans") for f in result["files"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
