"""The USD the articulation spawners author on spawned prims (container pxr or usd-core; no Isaac Lab)."""

from __future__ import annotations

import math
from itertools import combinations

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from realm.config.engine import EngineSettings, settings_or_env
from realm.sim.newton_cfg import NEWTON_LIMIT_SOLIMP, newton_limit_solref_values

#: PreviewSurface finish of the flange coupler (colour and opacity come from the robot definition).
COUPLER_ROUGHNESS = COUPLER_METALLIC = 0.5


def author_jaw_mimic(follower, leader, gearing: float, *, typed=None, axis_attr: bool = True) -> None:
    """Couple jaw ``follower`` to ``leader`` (``PhysxMimicJointAPI:rotX``); gearing +1 opposed, -1 mirrored jaws."""
    if typed is None:
        try:
            from pxr import PhysxSchema  # noqa: F401
            typed = True
        except ImportError:
            typed = False
    if typed:
        from pxr import PhysxSchema

        api = PhysxSchema.PhysxMimicJointAPI.Apply(follower, "rotX")   # single-DOF joint: the instance
        api.CreateReferenceJointRel().SetTargets([leader.GetPath()])   # name / axis tokens are nominal
        if axis_attr:
            api.CreateReferenceJointAxisAttr().Set("rotX")
        api.CreateGearingAttr().Set(float(gearing))
        api.CreateOffsetAttr().Set(0.0)
        return
    # what Newton's importer reads (import_usd.py: PhysxMimicJointAPI:<axis> + physxMimicJoint:<axis>:*)
    follower.AddAppliedSchema("PhysxMimicJointAPI:rotX")
    follower.CreateRelationship("physxMimicJoint:rotX:referenceJoint").SetTargets([leader.GetPath()])
    if axis_attr:
        follower.CreateAttribute("physxMimicJoint:rotX:referenceJointAxis", Sdf.ValueTypeNames.Token).Set("rotX")
    follower.CreateAttribute("physxMimicJoint:rotX:gearing", Sdf.ValueTypeNames.Float).Set(float(gearing))
    follower.CreateAttribute("physxMimicJoint:rotX:offset", Sdf.ValueTypeNames.Float).Set(0.0)


def author_joint_limits(prim, limits: dict, source: str = "") -> None:
    """Author ``limits`` (revolute joint name -> (lower, upper) rad) on the joints of that name below ``prim``, in the
    runtime stage (USD revolute limits are degrees). The DROID Robotiq's inner finger and knuckle joints are unlimited
    (+-180 deg) in franka.usd; with nothing to stop them, about 50 N on the open fingertips folded the linkage past
    the finger joint's own limit at its velocity limit and the solver blew it apart (link speeds over 100 m/s,
    objects thrown at 13-73 m/s; lane dbisect, 2026-11-21)."""
    joints = {p.GetName(): p for p in Usd.PrimRange(prim) if p.IsA(UsdPhysics.RevoluteJoint)}
    for name, (lower, upper) in limits.items():
        if name not in joints:
            raise ValueError(f"{source}: no revolute joint {name!r} under {prim.GetPath()} for its linkage limits")
        joint = UsdPhysics.RevoluteJoint(joints[name])
        joint.CreateLowerLimitAttr(math.degrees(lower))
        joint.CreateUpperLimitAttr(math.degrees(upper))


def newton_limit_solref(prim, settings: EngineSettings | None = None) -> list:
    """Author MuJoCo limit solref / solimp on a Newton task object's limited joints (Newton's own mapping is too soft)."""
    solref = newton_limit_solref_values(settings_or_env(settings))
    if solref is None:
        return []
    names = []
    for part in Usd.PrimRange(prim):
        if not (part.IsA(UsdPhysics.RevoluteJoint) or part.IsA(UsdPhysics.PrismaticJoint)):
            continue
        lo, hi = (part.GetAttribute(f"physics:{k}Limit").Get() for k in ("lower", "upper"))
        if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
            continue
        # MjcJointAPI declares both as uniform double[] (mujoco experimental/usd/mjcPhysics/jointAPI.h)
        part.CreateAttribute("mjc:solreflimit", Sdf.ValueTypeNames.DoubleArray, custom=False,
                             variability=Sdf.VariabilityUniform).Set(list(solref))
        part.CreateAttribute("mjc:solimplimit", Sdf.ValueTypeNames.DoubleArray, custom=False,
                             variability=Sdf.VariabilityUniform).Set(list(NEWTON_LIMIT_SOLIMP))
        names.append(part.GetName())
    return names


def add_flange_coupler(robot_prim, body, coupler: dict):
    """Author the tool-flange adapter cylinder with a collider on ``body`` (no body, DOF or mass of its own)."""
    stage = robot_prim.GetStage()
    r, h = float(coupler["radius"]), float(coupler["length"])
    cyl = UsdGeom.Cylinder.Define(stage, body.GetPath().AppendChild("flange_coupler"))
    cyl.CreateAxisAttr(UsdGeom.Tokens.z)
    cyl.CreateRadiusAttr(r)
    cyl.CreateHeightAttr(h)
    cyl.CreateExtentAttr([Gf.Vec3f(-r, -r, -h / 2), Gf.Vec3f(r, r, h / 2)])
    cyl.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, h / 2))

    material = UsdShade.Material.Define(stage, body.GetPath().AppendChild("flange_coupler_material"))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*coupler["rgba"][:3]))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(coupler["rgba"][3]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(COUPLER_ROUGHNESS)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(COUPLER_METALLIC)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(material)

    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    reference = next((p for p in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                      if p.HasAPI(UsdPhysics.CollisionAPI) and p != cyl.GetPrim()), None)
    if reference is None:
        return cyl.GetPrim()
    for schema in reference.GetAppliedSchemas():
        if "Collision" in schema and "Mesh" not in schema and schema not in cyl.GetPrim().GetAppliedSchemas():
            cyl.GetPrim().AddAppliedSchema(schema)
    for attr in reference.GetAttributes():
        name = attr.GetName()
        if name.split(":")[0] in ("physxCollision", "newton", "mjc") and attr.HasAuthoredValue():
            cyl.GetPrim().CreateAttribute(name, attr.GetTypeName()).Set(attr.Get())
    physics_material = UsdShade.MaterialBindingAPI(reference).GetDirectBinding("physics").GetMaterial()
    if physics_material:
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(
            physics_material, UsdShade.Tokens.weakerThanDescendants, "physics")
    return cyl.GetPrim()


def bind_pad_material(root_prim, friction: float, combine: str | None = None) -> int:
    """Bind the colliders of every ``*finger*`` link under ``root_prim`` (an arm's own fingers) to one pad material of
    ``friction`` and PhysX friction ``combine`` (None: PhysX's average), authored under ``root_prim``; how many."""
    material = UsdShade.Material.Define(root_prim.GetStage(), root_prim.GetPath().AppendChild("PadPhysicsMaterial"))
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr().Set(float(friction))
    api.CreateDynamicFrictionAttr().Set(float(friction))
    if combine:
        material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")  # PhysxSchema's, authored without importing it
        material.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(combine)
    colliders = [p for p in Usd.PrimRange(root_prim)
                 if p.HasAPI(UsdPhysics.CollisionAPI) and "finger" in p.GetParent().GetName()]
    for collider in colliders:
        UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    return len(colliders)


def filter_within_arms(stage, robot_paths, sides) -> None:
    "No contact between the rigid links of one arm (each side's ``<side>_*`` children); the arms still collide."
    for path in robot_paths:
        for side in sides:
            links = [p for p in stage.GetPrimAtPath(path).GetChildren()
                     if p.GetName().startswith(side + "_") and p.HasAPI(UsdPhysics.RigidBodyAPI)]
            for a, b in combinations(links, 2):
                UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel().AddTarget(b.GetPath())
