"""REALM's mass rule on the USD stage, and the mass-property checks (both engines, both scene builders)."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from realm.assets.mass_rule import decide_body, material_class
from realm.sim.colliders.author import _editable, is_movable, mesh_world_geometry, rigid_body_of
from realm.sim.colliders.geometry import hull_mesh
from realm.sim.colliders.mass_properties import (geometric_mass_properties, inertia_problems, kept_com, mass_changed,
                                                 mass_note, mass_shares, part_mass_geometry, summarise_body)
from realm.sim.spawn_rules import primitive_points


def _author_shape_inertia(part, api, mass: float, com=None) -> None:
    """Author centre of mass and inertia of a solid of ``mass`` shaped as mesh ``part`` through its MassAPI ``api``."""
    _, faces = mesh_world_geometry(part)
    local = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get() or [], float).reshape(-1, 3)
    centre, moments, (w, x, y, z) = geometric_mass_properties(mass, local, faces, com)
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*(float(v) for v in centre)))
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(v) for v in moments)))
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, x, y, z))


def plan_mass_fixes(prim, movable=None) -> list:
    """[(prim path, problems)] for movable MassAPI meshes below ``prim`` with impossible inertia or centre of mass."""
    out = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.MassAPI) or not p.IsA(UsdGeom.Mesh):
            continue
        if not (is_movable(rigid_body_of(p)) if movable is None else movable):
            continue
        api = UsdPhysics.MassAPI(p)
        mass = api.GetMassAttr().Get()
        if not mass or mass <= 0:
            continue
        points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float).reshape(-1, 3)
        problems = inertia_problems(mass, api.GetCenterOfMassAttr().Get(), api.GetDiagonalInertiaAttr().Get(), points)
        if problems:
            out.append((p.GetPath(), problems))
    return out


def apply_mass_fixes(prim, movable=None) -> dict:
    """Recompute impossible authored mass properties below ``prim`` from the collider's shape, mass kept; {problem: count}."""
    masses = plan_mass_fixes(prim, movable=movable)
    _editable(prim, [path for path, _ in masses])
    stage = prim.GetStage()
    counts = {}
    for path, problems in masses:
        part = stage.GetPrimAtPath(path)
        api = UsdPhysics.MassAPI(part)
        _author_shape_inertia(part, api, api.GetMassAttr().Get(), kept_com(problems, api.GetCenterOfMassAttr().Get()))
        for problem in problems:
            counts[problem] = counts.get(problem, 0) + 1
    return counts


def material_density(part):
    "Authored density (kg/m^3) of ``part``: its ``MassAPI`` density, else its bound physics material's, else None."
    if part.HasAPI(UsdPhysics.MassAPI):
        d = UsdPhysics.MassAPI(part).GetDensityAttr().Get()
        if d:
            return float(d)
    for purpose in ("physics", ""):
        binding = UsdShade.MaterialBindingAPI(part)
        material, _ = binding.ComputeBoundMaterial(purpose) if purpose else binding.ComputeBoundMaterial()
        if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            d = UsdPhysics.MaterialAPI(material.GetPrim()).GetDensityAttr().Get()
            if d:
                return float(d)
    return None


def _bound_material_names(part):
    """[(material name, weight)] of what ``part`` is made of: subset and face bindings, else its physics material."""
    def bound(prim, purpose=""):
        b = UsdShade.MaterialBindingAPI(prim)
        m, _ = b.ComputeBoundMaterial(purpose) if purpose else b.ComputeBoundMaterial()
        return m.GetPrim().GetName() if m else None

    out = []
    total = len(UsdGeom.Mesh(part).GetFaceVertexCountsAttr().Get() or []) if part.IsA(UsdGeom.Mesh) else 1
    covered = 0
    if part.IsA(UsdGeom.Mesh):
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(part)):
            if subset.GetFamilyNameAttr().Get() not in (None, "", "materialBind"):
                continue
            n = len(np.asarray(subset.GetIndicesAttr().Get() or []))
            name = bound(subset.GetPrim())
            if name and n:
                out.append((name, float(n)))
                covered += n
    name = bound(part)
    if name and total - covered > 0:
        out.append((name, float(total - covered)))
    if not out:
        physics = bound(part, "physics")
        if physics:
            out.append((physics, float(max(total, 1))))
    return out


def _authored_mass(prim):
    "``physics:mass`` authored on ``prim`` (also where a wrapper deleted the MassAPI that carried it), or None."
    attr = prim.GetAttribute("physics:mass")
    if attr and attr.HasAuthoredValue():
        value = attr.Get()
        if value and value > 0:
            return float(value)
    return None


def _root_frame(prim):
    "(inverse of ``prim``'s local-to-world transform, |det| of its linear part): the asset frame at scale 1."
    m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), float)
    return np.linalg.inv(m), float(abs(np.linalg.det(m[:3, :3])))


def _part_geometry(part, inverse):
    """(points, triangles, closed or None) of one collider in the asset frame (a primitive: its tessellated hull)."""
    if part.IsA(UsdGeom.Mesh):
        pts, faces = mesh_world_geometry(part)
        if not len(pts):
            return None
        return (np.c_[pts, np.ones(len(pts))] @ inverse)[:, :3], faces, None
    values = {k: part.GetAttribute(k).Get() for k in ("size", "radius", "height", "axis")
              if part.GetAttribute(k) and part.GetAttribute(k).Get() is not None}
    try:
        local = primitive_points(str(part.GetTypeName()), **values)
    except (TypeError, ValueError):
        return None
    m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(part), float)
    hull = hull_mesh((np.c_[local, np.ones(len(local))] @ m @ inverse)[:, :3])
    return (hull[0], hull[1], True) if hull is not None else None


def _collider_parts(prim):
    "Enabled colliders below ``prim`` that the mass rule weighs: meshes and UsdGeom primitives."
    for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not part.HasAPI(UsdPhysics.CollisionAPI) or not part.IsA(UsdGeom.Gprim):
            continue
        if UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is False:
            continue
        yield part


def collision_api_prims(prim) -> list:
    """[(prim, [gprims])] below ``prim``: a prim carrying ``UsdPhysics.CollisionAPI`` that is not a gprim (an Xform,
    a Scope), whose gprims in its own rigid body carry no collision API. OpenUSD's physics parser, which both engines
    reports no shape for such a prim (OpenUSD 25.11 ``usdPhysics/parseUtils.cpp:3034-3040``), so Newton, which builds
    from that parser, gives its geometry no collider; omni.physx applies the prim's API to the mesh under it (GPU
    delivery census, the cabinet carcass: 32 shapes; wiki/r15/drawer-colliders.md)."""
    out = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or p.IsA(UsdGeom.Gprim):
            continue
        body = rigid_body_of(p)
        gprims = [g for g in Usd.PrimRange(p, Usd.TraverseInstanceProxies())
                  if g != p and g.IsA(UsdGeom.Gprim) and rigid_body_of(g) == body]
        if gprims and not any(g.HasAPI(UsdPhysics.CollisionAPI) for g in gprims):
            out.append((p, gprims))
    return out


#: Engines whose USD import builds no shape for a collision API on a non-gprim (OpenUSD's generic parser); omni.physx
#: builds the gprims under it itself (GPU census, the cabinet carcass: 32 shapes), so the rule authors nothing there.
UNRESOLVED_COLLISION_API_ENGINES = ("newton",)


def resolve_collision_api_prims(prim, engine: str) -> list:
    """REALM's rule for :func:`collision_api_prims`, at build time on the spawned prim (never the asset file): the
    prim's gprims collide on every engine, as omni.physx already builds them from the authored file. On an engine
    whose import does not (:data:`UNRESOLVED_COLLISION_API_ENGINES`: Newton) the collision moves to the gprims, each
    taking ``CollisionAPI`` with the prim's ``collisionEnabled`` and, for a mesh, ``MeshCollisionAPI`` with the
    prim's approximation, and the prim's own collision APIs are removed. On PhysX the stage is left as authored:
    moving the API there changed omni.physx's decomposition of the carcass (32 -> 16 shapes, R1.2-after at 3febbc3).
    Returns the paths of the gprims that became colliders (none on PhysX)."""
    if engine not in UNRESOLVED_COLLISION_API_ENGINES:
        return []
    found = collision_api_prims(prim)
    _editable(prim, [g.GetPath() for _, gprims in found for g in gprims])
    stage = prim.GetStage()
    done = []
    for holder, gprims in found:
        enabled = UsdPhysics.CollisionAPI(holder).GetCollisionEnabledAttr().Get()
        approx = holder.GetAttribute("physics:approximation")
        approx = approx.Get() if approx and approx.HasAuthoredValue() else None
        for g in gprims:
            g = stage.GetPrimAtPath(g.GetPath())
            api = UsdPhysics.CollisionAPI.Apply(g)
            if enabled is False:
                api.CreateCollisionEnabledAttr(False)
            if g.IsA(UsdGeom.Mesh):
                mesh_api = UsdPhysics.MeshCollisionAPI.Apply(g)
                if approx:
                    mesh_api.CreateApproximationAttr(approx)
            done.append(g.GetPath().pathString)
        holder = stage.GetPrimAtPath(holder.GetPath())
        holder.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        holder.RemoveAPI(UsdPhysics.CollisionAPI)
    return done


def _mass_carrier(part, body):
    "The first prim from ``part`` up to ``body`` that authors a ``physics:mass``, or None."
    p = part
    while p and p.IsValid() and not p.IsPseudoRoot():
        if _authored_mass(p):
            return p
        if p == body:
            return None
        p = p.GetParent()
    return None


def body_mass_facts(prim, movable=None) -> list:
    """[(body prim, facts, [(part, group key, geometry)])] the mass rule weighs per movable body, in ``prim``'s frame."""
    inverse, _ = _root_frame(prim)
    parts_of = {}
    for part in _collider_parts(prim):
        body = rigid_body_of(part)
        if body is not None:
            parts_of.setdefault(body, []).append(part)
    out = []
    for body, parts in parts_of.items():
        if not (is_movable(body) if movable is None else movable):
            continue
        rows, measured, names = [], [], set()
        for part in parts:
            geometry = _part_geometry(part, inverse)
            if geometry is None:
                continue
            pts, faces, closed = geometry
            g = part_mass_geometry(pts, faces, closed)
            bound = _bound_material_names(part)
            names.update(n for n, _ in bound)
            key = material_class(bound) or ""
            carrier = _mass_carrier(part, body)
            rows.append((part, key, g))
            measured.append((key, g, pts, material_density(part),
                             None if carrier is None else (carrier.GetPath(), _authored_mass(carrier))))
        if not rows:
            continue
        d = body.GetAttribute("physics:density")
        d = d.Get() if d else None
        out.append((body, summarise_body(measured, _authored_mass(body), float(d) if d else None, names), rows))
    return out


def plan_mass_rule(prim, hints=(), movable=None) -> list:
    """[(body, decision, [(part, kg)])]: the mass rule per movable body at the spawn's scale, split over its colliders."""
    _, volume_scale = _root_frame(prim)
    out = []
    for body, facts, rows in body_mass_facts(prim, movable=movable):
        decision = decide_body(facts, tuple(hints or ()), volume_scale)
        if decision is None:
            continue
        shares = mass_shares(decision, [(key, geometry) for _, key, geometry in rows])
        out.append((body, decision, [(part, kg) for (part, _, _), kg in zip(rows, shares)]))
    return out


#: Engines composing a collider's diagonalInertia with its principalAxes; PhysX drops the axes (bodies spin at reset).
SHAPE_INERTIA_ENGINES = ("newton",)


def _clear_mass_frame(api) -> None:
    """Unset ``api``'s inertia and centre of mass (a zero diagonal and -inf com read as unset): the engine composes them."""
    inertia = api.GetDiagonalInertiaAttr()
    if inertia.HasAuthoredValue() and any(float(v) for v in (inertia.Get() or ())):
        inertia.Set(Gf.Vec3f(0.0, 0.0, 0.0))
    if api.GetCenterOfMassAttr().HasAuthoredValue():
        api.GetCenterOfMassAttr().Set(Gf.Vec3f(-float("inf"), -float("inf"), -float("inf")))


def apply_mass_rule(prim, hints=(), movable=None, notes=None, engine: str = "newton", unauthored_only=False) -> int:
    """Author the mass rule below ``prim``: body mass and collider shares (inertia per engine); bodies that changed.
    ``unauthored_only``: only the bodies with no authored mass (an articulated object's links,
    ``mass_rule.decide_articulated_body``)."""
    plan = plan_mass_rule(prim, hints, movable=movable)
    if unauthored_only:
        plan = [row for row in plan if row[1]["authored_kg"] is None]
    _editable(prim, [body.GetPath() for body, _, _ in plan] + [part.GetPath() for _, _, parts in plan for part, _ in parts])
    stage = prim.GetStage()
    changed = 0
    for body, decision, parts in plan:
        body = stage.GetPrimAtPath(body.GetPath())
        mass = float(decision["mass_kg"])
        for part, kg in parts:
            part = stage.GetPrimAtPath(part.GetPath())
            api = UsdPhysics.MassAPI.Apply(part)
            api.CreateMassAttr().Set(float(kg))
            if engine not in SHAPE_INERTIA_ENGINES:
                _clear_mass_frame(api)
            elif part.IsA(UsdGeom.Mesh):
                _author_shape_inertia(part, api, float(kg))
        api = UsdPhysics.MassAPI.Apply(body)
        api.CreateMassAttr().Set(mass)
        _clear_mass_frame(api)
        changed += mass_changed(mass, decision["authored_kg"])
        if notes is not None:
            notes.append(mass_note(body.GetName(), decision))
    return changed
