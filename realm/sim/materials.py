"""An object's or support's REALM-declared physics material (``bind_material``), in the runtime stage only.

Every spawn binds the material ``realm.assets.contact_material`` decides for it (its class, or a support's declared
material) on all of its colliders, the same attributes on every engine: one coefficient, restitution 0, the
``max`` combine rule (PhysX reads the combine modes; Newton / MuJoCo-Warp combines by the larger coefficient)."""
from __future__ import annotations

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from realm.assets.contact_material import default_material
from realm.sim.colliders.author import _editable
from realm.sim.mass import _collider_parts, collision_api_prims

CONTACT_MATERIAL = "RealmContactMaterial"
DEFAULT_MATERIAL = "RealmDefaultMaterial"


def usd_material_attributes(values: dict) -> dict:
    """USD attributes of a physics material given as Isaac Lab ``RigidBodyMaterialCfg`` keywords, with that cfg's
    defaults (restitution 0, both combine modes ``average``): what a shape spawner's ``physics_material`` authors."""
    # Isaac Lab 3.0.0 sim/spawners/materials/physics_materials_cfg.py (RigidBodyMaterialCfg defaults).
    return {"physics:staticFriction": float(values["static_friction"]),
            "physics:dynamicFriction": float(values["dynamic_friction"]),
            "physics:restitution": float(values.get("restitution", 0.0)),
            "physxMaterial:frictionCombineMode": str(values.get("friction_combine_mode", "average")),
            "physxMaterial:restitutionCombineMode": str(values.get("restitution_combine_mode", "average"))}


def _physics_material(stage, path, attributes: dict):
    "A physics material prim at ``path`` authoring ``attributes`` (``usd_material_attributes``)."
    mat = UsdShade.Material.Define(stage, path)
    UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    prim = mat.GetPrim()
    prim.AddAppliedSchema("PhysxMaterialAPI")          # PhysX reads the combine modes; Newton ignores them
    for name, value in attributes.items():
        kind = Sdf.ValueTypeNames.Token if isinstance(value, str) else Sdf.ValueTypeNames.Float
        prim.CreateAttribute(name, kind).Set(value)
    return mat


def bind_material(prim, values: dict) -> int:
    """Bind ``values`` (``RigidBodyMaterialCfg`` keywords) on every collider below ``prim`` with the ``physics``
    purpose and ``strongerThanDescendants``: the spawn steps with its REALM-declared material, whatever the asset
    binds (a SimReady package's per-class materials, a wrapper's blanket one). In the runtime stage only; no asset
    file is written. Returns the colliders bound."""
    paths = [part.GetPath() for part in _collider_parts(prim)]
    # the gprims under a collision API on a non-gprim: omni.physx makes their shapes and reads their own binding
    # (the cabinet carcass stepped with the asset's 0.5 until this; realm.sim.mass.collision_api_prims)
    paths += [g.GetPath() for _, gprims in collision_api_prims(prim) for g in gprims if g.GetPath() not in paths]
    if not paths:
        return 0
    _editable(prim, paths)
    stage = prim.GetStage()
    mat = _physics_material(stage, prim.GetPath().AppendChild(CONTACT_MATERIAL), usd_material_attributes(values))
    for path in paths:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(
            mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    return len(paths)


def unbound_colliders(prim) -> list:
    """Colliders below ``prim`` that no physics material is bound to, directly or through an ancestor: every prim
    with the collision API (disabled ones too, which the engines still list as shapes: the Robotiq knuckles, the
    flange coupler) and, below a non-geometry collider (a collection's holder), its geometry: PhysX makes the shapes
    from those meshes and reads their own binding, not the holder's."""
    candidates = []
    for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not part.HasAPI(UsdPhysics.CollisionAPI):
            continue
        candidates.append(part)
        if not part.IsA(UsdGeom.Gprim):
            candidates += [p for p in Usd.PrimRange(part, Usd.TraverseInstanceProxies())
                           if p != part and p.IsA(UsdGeom.Gprim)]
    out = []
    for part in dict.fromkeys(candidates):
        # ComputeBoundMaterial("physics") falls back to the all-purpose (render) binding: only a material with the
        # physics material API counts as declared
        bound, _ = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial("physics")
        if not (bound and bound.GetPrim().HasAPI(UsdPhysics.MaterialAPI)):
            out.append(part.GetPath())
    return out


def bind_default_material(prim) -> int:
    """Bind the declared default material (``realm.assets.contact_material.default_material``) directly on every
    collider below ``prim`` that has none: a robot's links and unbound pads step the same coefficient on every
    engine instead of each engine's own default. Declared materials (the shared robots' pads) are kept. In the
    runtime stage only; returns the colliders bound."""
    paths = unbound_colliders(prim)
    if not paths:
        return 0
    _editable(prim, paths)
    stage = prim.GetStage()
    mat = _physics_material(stage, prim.GetPath().AppendChild(DEFAULT_MATERIAL),
                            usd_material_attributes(default_material()))
    for path in paths:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(
            mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    return len(paths)
