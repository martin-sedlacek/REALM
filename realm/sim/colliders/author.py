"""Collider rules on the USD stage: read mesh colliders, plan them with the ladder, author the result."""

from __future__ import annotations

import hashlib
import json
import os
from typing import NamedTuple

import numpy as np

from realm.sim.colliders.geometry import concavity_depth, hull_mesh, mesh_metrics, surface_gap
from realm.sim.colliders.ladder import (COARSE_APPROXIMATIONS, COLLIDER_RULES_VERSION, PRECISE_APPROXIMATION,
                                        PRECISE_MIN_DEPTH_M, choose_collider, collider_cache_dir,
                                        collider_rules_mode, effective_depth, needs_precise_collider,
                                        newton_hull_vertex_limit, precise_min_depth)
from realm.sim.colliders.report import auto_log, legacy_log, off_log

#: Newton's default hull vertex limit (``newton:maxHullVertices``), which clips a hull to a subset.
NEWTON_DEFAULT_HULL_VERTICES = 64
#: Salt of the metrics cache key; change it when :func:`mesh_metrics` changes meaning.
METRICS_CACHE_VERSION = b"metrics-v1"


class ColliderPlanRow(NamedTuple):
    """One mesh collider of plan_colliders: path, authored and new approximation (None: at its rung), rule, metrics."""
    path: object
    approximation: str
    new: str | None
    rule: str
    metrics: dict


def mesh_world_geometry(part):
    """Points (world frame, so in metres after the object's scale) and triangles of a ``UsdGeom.Mesh``."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(part)
    points = np.asarray(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
    counts = mesh.GetFaceVertexCountsAttr().Get() or []
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
    faces, k = [], 0
    for c in counts:
        f = indices[k:k + c]
        faces += [(f[0], f[i], f[i + 1]) for i in range(1, c - 1)]
        k += c
    m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(part))
    return points @ m[:3, :3] + m[3, :3], np.asarray(faces, int).reshape(-1, 3)


def local_geometry(part):
    """Points and triangles of a ``UsdGeom.Mesh`` in its own frame, scaled to metres by its world scale."""
    from pxr import UsdGeom

    points, faces = mesh_world_geometry(part)
    m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(part))[:3, :3]
    raw = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get() or [], float).reshape(-1, 3)
    return raw * np.linalg.norm(m, axis=1), faces


_METRICS_CACHE: dict = {}


def part_metrics(part, primitives: bool = True) -> dict:
    """:func:`mesh_metrics` of a mesh collider (own frame, metres), memoised in-process and on disk."""
    pts, faces = local_geometry(part)
    key = hashlib.sha1(np.round(pts, 7).astype(np.float32).tobytes() + faces.astype(np.int32).tobytes()
                       + bytes([primitives]) + METRICS_CACHE_VERSION).hexdigest()
    if key in _METRICS_CACHE:
        return _METRICS_CACHE[key]
    root = collider_cache_dir()
    path = os.path.join(root, f"metrics_{key}.json") if root else None
    metrics = None
    if path and os.path.isfile(path):
        try:
            with open(path) as fh:
                metrics = json.load(fh)
        except (OSError, ValueError):
            metrics = None
    if metrics is None:
        metrics = mesh_metrics(pts, faces, primitives=primitives)
        if path:
            try:
                with open(f"{path}.{os.getpid()}.tmp", "w") as fh:
                    json.dump(metrics, fh)
                os.replace(f"{path}.{os.getpid()}.tmp", path)
            except OSError:
                pass
    _METRICS_CACHE[key] = metrics
    return metrics


def rigid_body_of(part):
    "The nearest ancestor (or ``part``) with ``UsdPhysics.RigidBodyAPI``, or None (a static collider)."
    from pxr import UsdPhysics

    p = part
    while p and p.IsValid() and not p.IsPseudoRoot():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return p
        p = p.GetParent()
    return None


def is_movable(body) -> bool:
    "A rigid body that is enabled and not kinematic."
    from pxr import UsdPhysics

    if body is None:
        return False
    api = UsdPhysics.RigidBodyAPI(body)
    return api.GetRigidBodyEnabledAttr().Get() is not False and not api.GetKinematicEnabledAttr().Get()


def mesh_colliders(prim):
    "Enabled ``UsdGeom.Mesh`` colliders below ``prim``, instance proxies included."
    from pxr import Usd, UsdGeom, UsdPhysics

    for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if part.IsA(UsdGeom.Mesh) and part.HasAPI(UsdPhysics.CollisionAPI) \
                and UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is not False:
            yield part


def _editable(prim, paths):
    "Make the instances that hold any of ``paths`` editable in this stage (outermost first)."
    stage = prim.GetStage()
    while True:
        holder = None
        for path in paths:
            p = stage.GetPrimAtPath(path)
            while p and p.IsInstanceProxy():
                p = p.GetParent()
            if p and p.IsInstance():
                holder = p
                break
        if holder is None:
            return
        holder.SetInstanceable(False)


def plan_colliders(prim, *, engine: str, movable=None, grasped: bool = False) -> list:
    """[:class:`ColliderPlanRow`] per enabled mesh collider below ``prim``; ``movable`` None reads each body."""
    parts = [(part, rigid_body_of(part)) for part in mesh_colliders(prim)]
    by_body = {}
    for part, body in parts:
        by_body.setdefault(str(body.GetPath()) if body else "", []).append(part)
    threshold = precise_min_depth(engine)
    plan = []
    for part, body in parts:
        attr = part.GetAttribute("physics:approximation")
        approximation = (attr.Get() if attr and attr.HasValue() else None) or "none"
        moving = is_movable(body) if movable is None else movable
        metrics = part_metrics(part)
        siblings = by_body[str(body.GetPath()) if body else ""]
        depth = effective_depth(metrics["concavity_depth"], lambda: body_depth(part, siblings), len(siblings),
                                threshold)
        if depth != metrics["concavity_depth"]:
            metrics = dict(metrics, concavity_depth=depth)
        new, rule = choose_collider(approximation, metrics, engine=engine, movable=moving, grasped=grasped,
                                    depth=threshold)
        plan.append(ColliderPlanRow(part.GetPath(), approximation, new, rule, metrics))
    return plan


def body_depth(part, parts, samples: int = 20000) -> float:
    """Depth (m, 99th percentile, world frame) of ``part``'s hull from the surface of all ``parts`` of its body."""
    pts, _ = mesh_world_geometry(part)
    hull = hull_mesh(pts)
    if hull is None:
        return 0.0
    surf_p, surf_f, n = [], [], 0
    for q in parts:
        p, f = mesh_world_geometry(q)
        surf_p.append(p)
        surf_f.append(f + n)
        n += len(p)
    return surface_gap(hull[0], hull[1], np.concatenate(surf_p), np.concatenate(surf_f), samples=samples,
                       percentile=99)


def precise_manipulated_colliders(prim) -> int:
    """Decompose coarse colliders below ``prim`` that overfill by more than ``PRECISE_MIN_DEPTH_M``; their count."""
    from pxr import Usd, UsdGeom, UsdPhysics

    depths = {}

    def upgrade(part):
        if not (part.IsA(UsdGeom.Mesh) and part.HasAPI(UsdPhysics.CollisionAPI)):
            return False
        if UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is False:
            return False          # a disabled guide mesh (the pour bottle's) never collides
        attr = part.GetAttribute("physics:approximation")
        approximation = attr.Get() if attr else None
        if approximation not in COARSE_APPROXIMATIONS:
            return False
        key = str(part.GetPath())
        if key not in depths:
            depths[key] = concavity_depth(*mesh_world_geometry(part), approximation=approximation)
        return needs_precise_collider("main", approximation, depths[key])

    def coarse_instance():  # outermost first; nested instances surface on the next pass
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if p.IsInstance() and any(upgrade(q) for q in Usd.PrimRange(p, Usd.TraverseInstanceProxies())):
                return p.GetPath()
        return None

    stage = prim.GetStage()
    while (path := coarse_instance()) is not None:
        stage.GetPrimAtPath(path).SetInstanceable(False)
    count = 0
    for part in Usd.PrimRange(prim):
        if upgrade(part):
            UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr().Set(PRECISE_APPROXIMATION)
            count += 1
    return count


def newton_full_hulls(prim, limit=None) -> int:
    """Lift Newton's 64-vertex hull limit below ``prim`` (Newton's clipped hull cuts into the mesh); their count."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    count = 0
    for part in Usd.PrimRange(prim):
        if not (part.IsA(UsdGeom.Mesh) and part.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        approximation = part.GetAttribute("physics:approximation")
        if not approximation or approximation.Get() != "convexHull" or part.IsInstanceProxy():
            continue
        vertices = max(len(UsdGeom.Mesh(part).GetPointsAttr().Get() or []), NEWTON_DEFAULT_HULL_VERTICES)
        part.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int, custom=False).Set(
            min(vertices, limit) if limit else vertices)
        count += 1
    return count


def asset_geometry_hash(usd_path: str) -> str:
    """Collider-gate identity of the composed stage: geometry, transforms, physics properties and rules."""
    from pxr import Usd, UsdGeom, UsdPhysics

    digest = hashlib.sha1(COLLIDER_RULES_VERSION.encode())
    if precise_min_depth("newton") != PRECISE_MIN_DEPTH_M:     # Newton's own hull / decomposition switch
        digest.update(f"newton_depth {precise_min_depth('newton')!r}".encode())
    stage = Usd.Stage.Open(usd_path)
    digest.update(str((UsdGeom.GetStageMetersPerUnit(stage), UsdPhysics.GetStageKilogramsPerUnit(stage))).encode())
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        digest.update(str((prim.GetPath(), prim.GetTypeName(), prim.GetAppliedSchemas())).encode())
        for attr in sorted(prim.GetAttributes(), key=lambda a: a.GetName()):
            name = attr.GetName()
            if name.startswith(('physics:', 'physx', 'newton:', 'mjc:', 'xformOp')) or name in (
                'size', 'radius', 'height', 'axis', 'faceVertexCounts', 'subdivisionScheme'):
                digest.update(str((name, attr.Get())).encode())
        for rel in sorted(prim.GetRelationships(), key=lambda r: r.GetName()):
            if rel.GetName().startswith(('physics:', 'material:binding')):
                digest.update(str((rel.GetName(), rel.GetTargets())).encode())
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            digest.update(np.asarray(mesh.GetPointsAttr().Get() or [], np.float32).tobytes())
            digest.update(np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int32).tobytes())
    return digest.hexdigest()


def auto_colliders(prim, *, engine: str, movable=None, grasped: bool = False, hints=(), notes=None) -> dict:
    """Apply plan_colliders and the mass rule below ``prim``; {rule: count} of what changed."""
    from pxr import UsdPhysics

    from realm.sim.mass import apply_mass_fixes, apply_mass_rule

    plan = [row for row in plan_colliders(prim, engine=engine, movable=movable, grasped=grasped) if row.new]
    full_hulls = []
    if engine == "newton":   # instanced hulls stay clipped to 64 vertices unless editable (newton_full_hulls)
        full_hulls = [part.GetPath() for part in mesh_colliders(prim) if part.IsInstanceProxy()
                      and part.GetAttribute("physics:approximation").Get() == "convexHull"]
    _editable(prim, [row.path for row in plan] + full_hulls)
    stage = prim.GetStage()
    counts = {}
    for row in plan:
        part = stage.GetPrimAtPath(row.path)
        UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr().Set(row.new)
        if "NewtonSDFCollisionAPI" in part.GetAppliedSchemas():
            part.RemoveAppliedSchema("NewtonSDFCollisionAPI")     # it overrides physics:approximation on Newton
        counts[row.rule] = counts.get(row.rule, 0) + 1
    changed = apply_mass_rule(prim, hints, movable=movable, notes=notes, engine=engine)
    if changed:
        counts["mass"] = changed
    for problem, n in apply_mass_fixes(prim, movable=movable).items():   # bodies the rule could not weigh
        counts[problem] = counts.get(problem, 0) + n
    return counts


def _articulated(prim) -> bool:
    """An active moving joint below ``prim`` (DROID's one-body spawner deactivates a SimReady prop's joints)."""
    from pxr import Usd, UsdPhysics

    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        is_joint = p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint) or p.IsA(UsdPhysics.SphericalJoint)
        if is_joint and UsdPhysics.Joint(p).GetJointEnabledAttr().Get() is not False:
            return True
    return False


def apply_collider_rules(prim, *, engine: str, precise: bool = False, static=None, grasped: bool = False,
                         hints=(), mode=None) -> str:
    """REALM's collider default for the object at ``prim`` (``mode``: auto / legacy / off); returns a log line."""
    mode = collider_rules_mode() if mode is None else mode
    movable = None if static is None else not static
    if mode == "off":
        from realm.sim.mass import plan_mass_rule

        rows = plan_colliders(prim, engine=engine, movable=movable, grasped=grasped)
        return off_log([(row.new, row.rule) for row in rows],
                       [decision for _, decision, _ in plan_mass_rule(prim, hints, movable=movable)])
    if mode == "legacy" or _articulated(prim):
        upgraded = precise_manipulated_colliders(prim) if precise else 0
        return legacy_log(upgraded, newton_full_hulls(prim) if engine == "newton" else 0)
    notes = []
    counts = auto_colliders(prim, engine=engine, movable=movable, grasped=grasped, hints=hints, notes=notes)
    return auto_log(counts, newton_full_hulls(prim, newton_hull_vertex_limit()) if engine == "newton" else 0, notes)


