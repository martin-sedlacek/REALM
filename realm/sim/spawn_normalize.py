"""One spawn-time normaliser: author PhysX's reading of ambiguous physics USD so Newton reads it the same way."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
from isaaclab.sim.utils import clone
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from realm.sim.articulation_usd import newton_limit_solref
from realm.sim.colliders import (COARSE_APPROXIMATIONS, _editable, apply_collider_rules, hull_mesh, is_static_spawn,
                                 local_geometry, mesh_colliders, mesh_world_geometry, support_frame, support_hash,
                                 support_hulls,
                                 newton_full_hulls, newton_hull_vertex_limit,
                                 rigid_body_of)
from realm.sim.colliders.coacd_run import run_coacd
from realm.sim.colliders.thin_floor import AUTHORS_OFFSET, floor_wall_thickness, receiver_contact_offset
from realm.sim.mass import resolve_collision_api_prims
from realm.sim.materials import bind_material
from realm.sim.spawn_rules import (PRIMITIVE_DEFAULTS, PRIMITIVES, SIMREADY_VARIANTS, carries_simready_variants, needs_bake,
                                   primitive_points, spawn_log_lines, zero_range)


def body_relative(part, body, xc=None):
    """``(rel, rigid, parent)`` of ``part`` relative to its body (scale and shear included); numpy 4x4, row vectors."""
    xc = xc or UsdGeom.XformCache()
    m_part = np.asarray(xc.GetLocalToWorldTransform(part), float)   # row vectors: p_world = p m
    m_body = np.asarray(xc.GetLocalToWorldTransform(body), float)
    rot = m_body[:3, :3] / np.linalg.norm(m_body[:3, :3], axis=1, keepdims=True)
    rigid = np.eye(4)
    rigid[:3, :3], rigid[3, :3] = rot, m_body[3, :3]
    return m_part @ np.linalg.inv(rigid), rigid, np.asarray(xc.GetParentToWorldTransform(part), float)


def _colliders(prim, types):
    "(collider of a type in ``types``, its rigid body) below ``prim``; colliders without a body are skipped."
    for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if part.GetTypeName() in types and part.HasAPI(UsdPhysics.CollisionAPI):
            body = rigid_body_of(part)
            if body is not None:
                yield part, body


def disabled_bodies_kinematic(prim) -> int:
    """Author ``kinematicEnabled`` on disabled bodies below ``prim`` outside articulations (Newton frees them); count."""
    todo = []
    for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if part.HasAPI(UsdPhysics.ArticulationRootAPI):
            continue
        if not part.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        api = UsdPhysics.RigidBodyAPI(part)
        if api.GetRigidBodyEnabledAttr().Get() is False and not api.GetKinematicEnabledAttr().Get() \
                and not _in_articulation(part):
            todo.append(part.GetPath())
    _editable(prim, todo)
    stage = prim.GetStage()
    for path in todo:
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path)).CreateKinematicEnabledAttr(True)
    return len(todo)


def _in_articulation(part) -> bool:
    p = part
    while p and p.IsValid() and not p.IsPseudoRoot():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            return True
        p = p.GetParent()
    return False


def author_convex_mesh(mesh, vertices, triangles) -> None:
    "Author ``vertices`` / ``triangles`` on ``mesh`` (``UsdGeom.Mesh``) as a ``convexHull`` collider mesh, with its extent."
    vertices = np.asarray(vertices, float)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in vertices]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(triangles)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in np.asarray(triangles).ravel()]))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, vertices.min(0))), Gf.Vec3f(*map(float, vertices.max(0)))]))
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


def mesh_sheared_primitives(prim) -> int:
    """Newton only: primitive colliders needing a bake become convex meshes of their surface, same path; their count."""
    xc = UsdGeom.XformCache()
    todo = [part.GetPath() for part, body in _colliders(prim, PRIMITIVES)
            if needs_bake(body_relative(part, body, xc)[0][:3, :3])]
    _editable(prim, todo)
    stage = prim.GetStage()
    for path in todo:
        part = stage.GetPrimAtPath(path)
        attrs = {name: (part.GetAttribute(name).Get() if part.GetAttribute(name) else None) or default
                 for name, default in PRIMITIVE_DEFAULTS.items()}
        points = primitive_points(part.GetTypeName(), **attrs)
        part.SetTypeName("Mesh")
        author_convex_mesh(UsdGeom.Mesh(part), *hull_mesh(points))
    return len(todo)


def bake_sheared_colliders(prim) -> int:
    """Newton only: bake a collider's sheared / mirrored body-frame map into its points (Newton's import drops shear)."""
    xc = UsdGeom.XformCache()
    todo = [part.GetPath() for part, body in _colliders(prim, ("Mesh",))
            if needs_bake(body_relative(part, body, xc)[0][:3, :3])]
    _editable(prim, todo)
    stage = prim.GetStage()
    count = 0
    xc = UsdGeom.XformCache()    # _editable may have recomposed the instances
    for path in todo:
        part = stage.GetPrimAtPath(path)
        mesh = UsdGeom.Mesh(part)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
        if not len(points):
            continue
        rel, rigid, parent = body_relative(part, rigid_body_of(part), xc)
        linear = rel[:3, :3]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points @ linear + rel[3, :3]]))
        normals = mesh.GetNormalsAttr()
        if normals and normals.Get():
            n = np.asarray(normals.Get(), float).reshape(-1, 3) @ np.linalg.inv(linear).T
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            normals.Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in n]))
        if np.linalg.det(linear) < 0:
            counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
            indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
            flipped, at = [], 0
            for c in counts:
                flipped += indices[at:at + c][::-1]
                at += c
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(flipped))
        xformable = UsdGeom.Xformable(part)
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(Gf.Matrix4d(*(rigid @ np.linalg.inv(parent)).flatten().tolist()))
        count += 1
    return count


def normalize_spawned(prim, *, engine: str) -> dict:
    """Every rule above on the object spawned at ``prim`` for ``engine`` (``"physx"`` / ``"newton"``);
    {rule: count} of what it authored (zero counts dropped)."""
    if engine not in ("physx", "newton"):
        raise ValueError(f"unknown engine {engine!r}")
    counts = {"disabled bodies made kinematic": disabled_bodies_kinematic(prim)}
    if engine == "newton":
        meshed = mesh_sheared_primitives(prim)
        counts["sheared primitives meshed"] = meshed
        counts["sheared colliders baked"] = bake_sheared_colliders(prim)
        if meshed:     # the new hulls get the full-hull limit every other convexHull collider has
            newton_full_hulls(prim, newton_hull_vertex_limit())
    return {rule: n for rule, n in counts.items() if n}


def select_simready_variants(prim, family) -> list:
    "Select the SimReady physics variants of ``family`` on every prim below ``prim``; their paths."
    wanted = SIMREADY_VARIANTS[family]
    found = [p for p in Usd.PrimRange(prim) if carries_simready_variants(p.GetVariantSets().GetNames(), family)]
    for p in found:
        sets = p.GetVariantSets()
        for name, choice in wanted.items():
            sets.GetVariantSet(name).SetVariantSelection(choice)
    return [str(p.GetPath()) for p in found]


def newton_lock_zero_range_joints(prim) -> list:
    """Author zero-range revolute / prismatic joints below ``prim`` as fixed (PhysX goes NaN, MuJoCo refuses); names."""
    locked = []
    for part in Usd.PrimRange(prim):
        if not (part.IsA(UsdPhysics.RevoluteJoint) or part.IsA(UsdPhysics.PrismaticJoint)):
            continue
        if not zero_range(*(part.GetAttribute(f"physics:{k}Limit").Get() for k in ("lower", "upper"))):
            continue
        part.SetTypeName("PhysicsFixedJoint")
        locked.append(part.GetName())
    return locked


def reduce_support_hulls(prim, rule: dict) -> int:
    """A robot's static support, one rule for both engines: each enabled mesh collider becomes the fitted pieces of
    :func:`support_hulls` (``rule``: the robot definition's ``support``; the shipped derived file when its key matches,
    else the collider cache, else built by single-threaded CoACD in a child process), authored
    as ``convexHull`` meshes beside it (hull limit = the piece's own vertex count for each engine; material bindings
    copied), and the original collider is disabled. Build-time only: the composed stage, never the asset."""
    started = time.perf_counter()
    paths = [part.GetPath() for part in mesh_colliders(prim)]
    _editable(prim, paths)
    stage = prim.GetStage()
    authored, sources = [], []
    for path in paths:
        part = stage.GetPrimAtPath(path)
        points, faces = local_geometry(part)
        if len(points) < 4 or not len(faces):
            continue
        points, scale = support_frame(UsdGeom.Mesh(part).GetPointsAttr().Get(), np.linalg.norm(
            np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(part))[:3, :3], axis=1))
        local = UsdGeom.Xformable(part).GetLocalTransformation()
        bindings = [(r.GetName(), r.GetTargets()) for r in part.GetRelationships()
                    if r.GetName().startswith("material:binding")]
        mesh = SimpleNamespace(vertices=points, indices=np.asarray(faces, int).reshape(-1))
        pieces, source = support_hulls(run_coacd, mesh, rule, frame_scale=scale)
        sources.append(source)
        for i, (v, f) in enumerate(pieces):
            mesh = UsdGeom.Mesh.Define(stage, part.GetParent().GetPath().AppendChild(f"{part.GetName()}_hull_{i}"))
            author_convex_mesh(mesh, np.asarray(v, float) / scale, f)
            mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdGeom.Xformable(mesh).AddTransformOp().Set(local)
            piece = mesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(piece)
            # Each engine reads its own limit: PhysX the schema attribute, Newton newton:maxHullVertices.
            piece.AddAppliedSchema("PhysxConvexHullCollisionAPI")
            piece.CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(len(v))
            piece.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int, custom=False).Set(len(v))
            if bindings:
                UsdShade.MaterialBindingAPI.Apply(piece)
            for name, targets in bindings:
                piece.CreateRelationship(name).SetTargets(targets)
            authored.append((v, f))
        UsdPhysics.CollisionAPI(part).CreateCollisionEnabledAttr(False)
    print(f"support hulls: {prim.GetPath()} {len(authored)} pieces within {rule['hull_tolerance_m'] * 1e3:g} mm, "
          f"<= {rule['max_hull_vertices']} vertices, <= {rule['max_hull_faces']} faces and extent ratio < "
          f"{rule['max_hull_extent_ratio']:g} each, from {len(paths)} "
          f"colliders ({', '.join(sources)}) in {time.perf_counter() - started:.1f} s, vertices hash "
          f"{support_hash(authored)}", flush=True)
    return len(authored)


def _report(prim, normalized) -> None:
    if normalized:
        print(f"normalized: {prim.GetPath()} " + ", ".join(f"{r} {n}" for r, n in normalized.items()), flush=True)


def report_normalized(prim, engine: str) -> dict:
    "Normalise the object spawned at ``prim`` (:func:`normalize_spawned`) and print one run-log line."
    normalized = normalize_spawned(prim, engine=engine)
    _report(prim, normalized)
    return normalized


def newton_decomposition_filter() -> None:
    "Newton's importer on REALM's CoACD route (:mod:`realm.sim.newton_coacd_import`); Newton processes only."
    from realm.sim.newton_coacd_import import install

    install()


def thin_floor_triangles(prim) -> np.ndarray:
    """(T, 3, 3) world-frame triangles of every enabled collision mesh under ``prim`` as PhysX steps it: a mesh
    collider as the mesh (SDF, none), a hull-approximated one as its hull."""
    tris = []
    for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not (part.IsA(UsdGeom.Mesh) and part.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        if UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is False:
            continue
        points, faces = mesh_world_geometry(part)
        if not len(points) or not len(faces):
            continue
        attr = part.GetAttribute("physics:approximation")
        approx = (attr.Get() if attr and attr.HasValue() else None) or "none"
        hull = hull_mesh(points) if approx in COARSE_APPROXIMATIONS else None
        tris.append(hull[0][hull[1]] if hull is not None else points[faces])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def apply_thin_floor_rule(prim, *, engine: str, dt: float) -> dict | None:
    """Measure ``prim``'s colliders; on PhysX author the rule's ``physxCollision:contactOffset`` on each collider
    where it applies. Returns {thickness, offset, colliders} where the rule applies (both engines), else None."""
    fw = floor_wall_thickness(thin_floor_triangles(prim))
    colliders = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsInstanceProxy()]
    authored = [p.GetAttribute("physxCollision:contactOffset").Get() for p in colliders
                if p.GetAttribute("physxCollision:contactOffset").HasAuthoredValue()]
    offset = receiver_contact_offset(fw["thickness"], dt, current=max(authored) if authored else None)
    if offset is None:
        return None
    writes = colliders if AUTHORS_OFFSET.get(engine, False) else []
    for p in writes:
        # PhysxSchema's PhysxCollisionAPI, authored without importing it (Kit only: absent on kitless Newton), as
        # realm.sim.articulation_usd.bind_pad_material authors PhysxMaterialAPI
        p.AddAppliedSchema("PhysxCollisionAPI")
        p.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(offset))
    return dict(thickness=fw["thickness"], offset=offset, colliders=len(writes))


def finish_spawn(base, *, engine: str, precise: bool = False, grasped: bool = False, hints=(),
                 variants: str | None = None, lock_zero_range: bool = False, limit_solref: bool = False,
                 log_prefix: str | None = None, support: dict | None = None, material: dict | None = None,
                 receiver_dt: float | None = None):
    """``base``, then every spawn rule of both builders in order: colliders and mass, variants, joints, normaliser.
    ``material``: the spawn's REALM-declared physics material (``RigidBodyMaterialCfg`` keywords: an object's class,
    ``realm.assets.contact_material``, or a support's declared one), bound on every collider after the collider
    rules (``realm.sim.materials.bind_material``). ``receiver_dt``: the spawn is a placement receiver of a scene stepped
    at this physics dt; the thin-floor rule (``realm.sim.colliders.thin_floor``) runs after the collider rules (PhysX
    authors the offset; Newton reads the same measurement and authors nothing)."""
    if engine == "newton":
        newton_decomposition_filter()

    def spawn_fn(prim_path, spawn_cfg, *args, **kwargs):
        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        selected = select_simready_variants(prim, variants) if variants else None
        resolved = resolve_collision_api_prims(prim, engine)     # before the ladder, so it plans the resolved gprims
        if resolved:
            print(f"colliders: {prim.GetPath()} collision API on a non-gprim moved to its gprims {resolved}", flush=True)
        changed = apply_collider_rules(prim, engine=engine, precise=precise, static=is_static_spawn(spawn_cfg),
                                       grasped=grasped, hints=hints)
        if receiver_dt is not None:  # a placement receiver: the thin-floor contact offset (A-R43)
            rule = apply_thin_floor_rule(prim, engine=engine, dt=receiver_dt)
            if rule is not None:
                print(f"colliders: {prim.GetPath()} thin floor {rule['thickness'] * 1000:.2f} mm: contact offset "
                      f"{rule['offset'] * 1000:.2f} mm on {rule['colliders']} colliders", flush=True)
        if support is not None:      # a robot's static support (its definition's ``support``)
            reduce_support_hulls(prim, support)
        if material is not None:     # its REALM-declared material over the asset's, every engine alike
            print(f"materials: {prim.GetPath()} mu {material['static_friction']:g} "
                  f"({material.get('friction_combine_mode', 'average')}) on {bind_material(prim, material)} colliders",
                  flush=True)
        locked = newton_lock_zero_range_joints(prim) if lock_zero_range else None
        limited = None
        if limit_solref:
            limited = newton_limit_solref(prim)
        normalized = normalize_spawned(prim, engine=engine)
        for line in spawn_log_lines(prim.GetPath(), log_prefix, changed, locked, limited, selected):
            print(line, flush=True)
        _report(prim, normalized)
        return prim

    return clone(spawn_fn) if not hasattr(base, "__wrapped__") else spawn_fn
