"""Registry object wrappers built from their row (pxr; container or usd-core). The row data: realm.assets.wrappers.

:func:`build` writes one row's wrapper; :func:`wrapper_file` builds it once per input hash (row, size, task colour)
into the asset root's cache and returns the file; :func:`resolve` maps a logical wrapper path (as plans and task
configs name objects) to that file and leaves every other path alone. No object is named here: what a row needs
is data on the row, everything else is a rule (:func:`drop_scenery`, :func:`drop_lids`, :func:`recolor`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from realm.assets.registry import registry
from realm.assets.usd_inspect import inspect_stage
from realm.assets.wrappers import (IDENTITY_AXES, axes, axes_matrix, build_inputs, cache_path, is_built, key_of,
                                   missing_source, source_usd)

# Physics schemas removed from a non-articulated source: the wrapper's root is the one rigid body.
STRIP = ("PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsArticulationRootAPI", "PhysxRigidBodyAPI",
         "PhysxArticulationAPI", "PhysxContactReportAPI")
MERGED_BODY_SCHEMAS = ("PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI")
# Collider approximations the runtime cannot use for a dynamic body; replaced by the row's default.
UNUSABLE_APPROXIMATIONS = (None, "none", "sdf", "meshSimplification")
#: The wrapper file's collider material (kept so built wrappers stay valid); no engine steps it: every spawn binds
#: its class's material over it (``realm.assets.contact_material``, ``realm.sim.materials.bind_material``).
STATIC_FRICTION, DYNAMIC_FRICTION = 1.0, 0.8
#: Parts of a wall-mounted source that model its wall, not the object: direct children (not bodies) of a body
#: welded to the world whose name is one of these words or starts with one and "_".
SCENERY_WORDS = ("wall", "skirting", "edge_trim", "feet", "foot_pads")
SHOULDER_STEPS = 8  # rings between a hollow vessel's wall and its neck
VESSEL_SEGMENTS = 24
VESSEL_SEGMENT_OVERLAP = 1.05  # wall boxes slightly wider than their arc: no gaps between neighbours
HOLLOW_APPROXIMATION = "compound boxes (hollow, stepped shoulder)"


def wrapper_file(key: str, row: dict, size=None, asset=None, root=None) -> str:
    """``key``'s wrapper at ``size`` (with the task object's ``asset`` colour), building it first if this input hash
    has none (atomic: concurrent builders agree)."""
    inputs = build_inputs(row, size, asset)
    out = cache_path(key, inputs, root)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".model.{os.getpid()}.usda")
        try:
            build(key, row, tmp, size=size, asset=asset, root=root)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    return str(out)


def resolve(path: str, size=None, asset=None, reg: dict | None = None, root=None) -> str:
    "The file to open for ``path``: a registry object's built wrapper at ``size``, else ``path`` unchanged."
    reg = registry() if reg is None else reg
    key = key_of(path, reg)
    if key is None or not is_built(reg[key]):
        return path
    return wrapper_file(key, reg[key], size, asset, root)


def src_frame_rotation(path):
    "Rows of the rotation the wrapper at ``path`` applies to its source (``/obj/src_frame``), scale included."
    stage = Usd.Stage.Open(str(path))
    m = UsdGeom.Xformable(stage.GetPrimAtPath("/obj/src_frame")).GetLocalTransformation()
    return [[m[r][c] for c in range(3)] for r in range(3)]


def build(key, row, path, size=None, asset=None, root=None):
    """Write ``key``'s wrapper at ``size`` to ``path``; returns its measured fields (realm.assets.wrappers.MEASURED)
    for that build (in source axes when ``size`` is None)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if row.get("procedural"):
        return author_prop(row["procedural"], path)
    src = source_usd(row["source"], root)
    if src is None:
        raise FileNotFoundError(missing_source(key, row, root))
    return wrap(Path(os.path.abspath(src)), row, path, axes(row, size), (asset or {}).get("rgb"))


# ---------------------------------------------------------------- wrapping a source package

@dataclass
class _Wrapper:
    "The wrapper stage being built around one source."
    stage: object
    obj: object          # /obj, the wrapper's default prim
    holder: object       # /obj/src_frame: unit / up-axis fix, then centring
    source: object       # /obj/src_frame/src, the referenced source
    source_layer: str    # the source file, relative to the wrapper's folder
    source_root: object  # the source's default prim path
    up_axis: str
    meters_per_unit: float


def wrap(src, row, path, perm=IDENTITY_AXES, rgb=None):
    """Write the wrapper of ``row``'s source USD ``src`` to ``path``, its axes permuted by ``perm`` and its render
    colour ``rgb`` (a task object's); returns its measured fields."""
    art = row.get("joints")
    w = _new_wrapper(src, path)
    art_info = _prepare_source(w, row, rgb)
    xform, yaw, extent = _place(w, perm, row.get("turn"), art)
    if art:
        _root_articulation(w, xform, art_info, yaw)
    else:
        UsdPhysics.RigidBodyAPI.Apply(w.obj.GetPrim())
        # Empty: realm.sim.mass sets density; Isaac Lab only edits existing MassAPIs.
        UsdPhysics.MassAPI.Apply(w.obj.GetPrim())
    material, approximations, colliders = _bind_colliders(w.stage, w.holder.GetPrim(), bool(row.get("container")))
    if row.get("hollow"):
        colliders = _hollow_vessel(w.stage, material, row["hollow"])
        approximations = {HOLLOW_APPROXIMATION}
    w.stage.GetRootLayer().Save()
    return {"native_extent": [round(v, 5) for v in extent], "colliders": colliders,
            "approximation": sorted(approximations), "articulated": art_info if art else None}


def _new_wrapper(src, path):
    "A new wrapper stage at ``path`` referencing ``src``'s default prim under ``/obj/src_frame/src``."
    path.unlink(missing_ok=True)
    source_stage = Usd.Stage.Open(str(src))
    source_default = source_stage.GetDefaultPrim() or source_stage.GetPseudoRoot().GetChildren()[0]
    source_layer = os.path.relpath(src, path.parent)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    obj = UsdGeom.Xform.Define(stage, "/obj")
    stage.SetDefaultPrim(obj.GetPrim())
    holder = UsdGeom.Xform.Define(stage, "/obj/src_frame")
    source = stage.DefinePrim("/obj/src_frame/src")
    source.GetReferences().AddReference(source_layer, source_default.GetPath())
    uninstance(source)
    return _Wrapper(stage, obj, holder, source, source_layer, source_default.GetPath(),
                    UsdGeom.GetStageUpAxis(source_stage), UsdGeom.GetStageMetersPerUnit(source_stage))


def _prepare_source(w, row, rgb):
    "Scenery and lids dropped, nested bodies, articulation or one body, colour; returns the articulation info or None."
    art = row.get("joints")
    drop_scenery(w.source)
    if row.get("container") and not art:
        drop_lids(w.source, w.up_axis)
    scope = w.holder.GetPrim()  # the source plus any links lifted out of it
    if art:
        for prim in Usd.PrimRange(w.source):  # merged links stop being bodies (their geometry joins the parent)
            if prim.GetName() in art.get("merge", ()):
                remove_schemas(prim, MERGED_BODY_SCHEMAS)
        lift_nested_bodies(w.stage, w.source, w.source_layer, w.source_root)
    relativize(scope)
    art_info = None
    if art:
        art_info = articulate(w.stage, scope, art)
    else:
        for prim in Usd.PrimRange(w.source):
            remove_schemas(prim, STRIP)
            if prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdPhysics.Scene):
                prim.SetActive(False)
    if rgb:
        recolor(scope, rgb)
    return art_info


def _place(w, perm, turn, art):
    "Units, up axis, axis permutation or turn, front yaw and centring of the holder; returns (xform, yaw, extent)."
    xform = UsdGeom.Xformable(w.holder)
    translate_op = xform.AddTranslateOp()
    orient_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    orient_op.Set(Gf.Quatd(1, 0, 0, 0))
    if abs(w.meters_per_unit - 1.0) > 1e-9:
        mpu = w.meters_per_unit
        xform.AddScaleOp().Set(Gf.Vec3f(mpu, mpu, mpu))
    if w.up_axis == "Y":
        xform.AddRotateXOp().Set(90.0)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

    def bounds():
        cache.Clear()
        return world_range(cache, w.holder.GetPrim())

    bound = world_range(cache, w.holder.GetPrim())
    rows = turn or (axes_matrix(perm) if tuple(perm) != IDENTITY_AXES else None)
    if rows:
        orient_op.Set(rotation_quat(rows))
        bound = bounds()
    yaw = 0.0
    if art:
        yaw = front_yaw(w.stage, w.holder.GetPrim(), art, cache)
        if yaw:
            _turn(orient_op, Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
            bound = bounds()
    centre = (bound.GetMin() + bound.GetMax()) / 2
    translate_op.Set(Gf.Vec3d(-centre[0], -centre[1], -centre[2]))
    return xform, yaw, [float(v) for v in bound.GetMax() - bound.GetMin()]


def _root_articulation(w, xform, art_info, yaw):
    "Put the articulation's root link at the wrapper origin (the holder takes the root's inverse rigid pose)."
    root = w.stage.GetPrimAtPath("/obj/" + art_info["root_link"])
    root_pose = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    rigid = Gf.Matrix4d().SetTransform(root_pose.ExtractRotation(), root_pose.ExtractTranslation())
    quat = root_pose.ExtractRotationQuat()
    sign = -1.0 if quat.GetReal() < 0 else 1.0   # q and -q are one rotation: record the one with w >= 0
    art_info["root_quat"] = [round(sign * float(quat.GetReal()), 6)] + [round(sign * float(v), 6)
                                                                         for v in quat.GetImaginary()]
    holder_pose = xform.GetLocalTransformation() * rigid.GetInverse()
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(holder_pose)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bound = world_range(cache, w.holder.GetPrim())
    art_info["centre_in_root"] = [round(float(v), 6) for v in (bound.GetMin() + bound.GetMax()) / 2]
    art_info["front_yaw_deg"] = yaw
    UsdPhysics.ArticulationRootAPI.Apply(root)  # Isaac Lab's fix_root_link welds this body to the world


def _bind_colliders(stage, scope, container):
    "The shared physics material and every collider's approximation; returns (material, approximations, count)."
    material = UsdShade.Material.Define(stage, "/obj/PhysicsMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(STATIC_FRICTION)
    physics_material.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    physics_material.CreateRestitutionAttr(0.0)
    approximations, colliders = set(), 0
    for prim in Usd.PrimRange(scope):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        colliders += 1
        if prim.IsA(UsdGeom.Mesh):
            mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
            approximation = mesh_collision.GetApproximationAttr().Get()
            if approximation in UNUSABLE_APPROXIMATIONS:
                approximation = default_approximation(container)
                mesh_collision.CreateApproximationAttr().Set(approximation)
            approximations.add(approximation)
        _bind_physics_material(prim, material)
    if colliders == 0:  # visual-only source: collide on the visual meshes
        for prim in Usd.PrimRange(scope):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(default_approximation(container))
                _bind_physics_material(prim, material)
                colliders += 1
        approximations.add("visual:" + default_approximation(container))
    return material, approximations, colliders


def _hollow_vessel(stage, material, profile, segments=VESSEL_SEGMENTS):
    """Replace a bottle's colliders with a hollow shell of box colliders, ``profile`` in native units
    (``r_out r_in r_mouth z_lo z_floor z_shoulder z_lip z_hi``): a floor, a cylindrical wall (r_in, up to
    z_shoulder), a shoulder narrowing from r_in to r_mouth up to z_lip in small steps, and a neck (r_mouth, z_lip
    to z_hi). A step taller than a foam ball's radius (3 mm) holds the balls in its corner at any tilt. Returns
    the collider count."""
    p = profile
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/obj/src_frame/src")):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
    offset = UsdGeom.Xformable(stage.GetPrimAtPath("/obj/src_frame")).GetOrderedXformOps()[0].Get()  # centring
    stage.DefinePrim("/obj/hollow", "Scope")
    width = 2 * math.pi * p["r_out"] / segments * VESSEL_SEGMENT_OVERLAP

    def box(name, centre, size, yaw=0.0):
        cube = UsdGeom.Cube.Define(stage, f"/obj/hollow/{name}")
        cube.CreateSizeAttr(1.0)
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        xform = UsdGeom.XformCommonAPI(cube)
        xform.SetTranslate(Gf.Vec3d(centre[0] + offset[0], centre[1] + offset[1], centre[2] + offset[2]))
        xform.SetRotate(Gf.Vec3f(0, 0, math.degrees(yaw)))
        xform.SetScale(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        _bind_physics_material(cube.GetPrim(), material)

    def ring(name, r_inner, z_centre, height):
        "``segments`` boxes from r_inner to r_out, centred at z_centre."
        r_mid = (r_inner + p["r_out"]) / 2
        for k in range(segments):
            angle = 2 * math.pi * k / segments
            box(f"{name}_{k:02d}", (r_mid * math.cos(angle), r_mid * math.sin(angle), z_centre),
                (p["r_out"] - r_inner, width, height), angle)

    box("floor", (0, 0, (p["z_lo"] + p["z_floor"]) / 2), (2 * p["r_out"], 2 * p["r_out"], p["z_floor"] - p["z_lo"]))
    ring("wall", p["r_in"], (p["z_floor"] + p["z_shoulder"]) / 2, p["z_shoulder"] - p["z_floor"])
    ring("neck", p["r_mouth"], (p["z_lip"] + p["z_hi"]) / 2, p["z_hi"] - p["z_lip"])
    # The shoulder is a staircase of SHOULDER_STEPS rings, each stepping in by under a sixth of a foam
    # ball's radius at the pour bottles' scale (0.4 mm), so a ball rolls over it once the bottle tips
    # past about 120 deg. Tilted boxes would shear under the bottle's non-uniform spawn scale (xy != z),
    # and convex-mesh plates launched balls on Newton.
    step = (p["z_lip"] - p["z_shoulder"]) / SHOULDER_STEPS
    for i in range(SHOULDER_STEPS):
        r_inner = p["r_in"] + (p["r_mouth"] - p["r_in"]) * (i + 1) / SHOULDER_STEPS
        ring(f"shoulder_{i}", r_inner, p["z_shoulder"] + (i + 0.5) * step, step)
    return 1 + (2 + SHOULDER_STEPS) * segments


# ---------------------------------------------------------------- helpers

def default_approximation(container):
    return "convexDecomposition" if container else "convexHull"


def under_obj(path):
    "``path`` relative to the wrapper's default prim ``/obj``."
    return str(path).replace("/obj/", "", 1)


def remove_schemas(prim, schemas):
    for api in schemas:
        if api in prim.GetAppliedSchemas():
            prim.RemoveAppliedSchema(api)


def world_range(cache, prim):
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


def recolor(scope, rgb):
    """Set the diffuse colour of the object's own material: the UsdPreviewSurface / OmniPBR shaders of the material
    bound to its largest render mesh (labels, stickers and trims keep theirs)."""
    meshes = [p for p in Usd.PrimRange(scope) if p.IsA(UsdGeom.Mesh)
              and UsdGeom.Imageable(p).ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)]
    if not meshes:
        return
    body = max(meshes, key=lambda p: len(p.GetAttribute("points").Get() or ()))
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial()
    if not material:
        return
    for prim in Usd.PrimRange(material.GetPrim()):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        if shader.GetIdAttr().Get() == "UsdPreviewSurface":
            diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
            diffuse.DisconnectSource()
            diffuse.Set(Gf.Vec3f(*rgb))
        elif "OmniPBR" in str(shader.GetSourceAsset("mdl") or ""):
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(""))


def _bodies_of_joint(stage, joint):
    "(body0, body1) of ``joint``: the rigid bodies its targets belong to (None where it names none)."
    return tuple(next((_body_of(stage, t) for t in rel.GetTargets()), None)
                 for rel in (UsdPhysics.Joint(joint).GetBody0Rel(), UsdPhysics.Joint(joint).GetBody1Rel()))


def drop_scenery(source):
    """A wall-mounted source models its wall: drop the wall parts (:data:`SCENERY_WORDS`) of every body it welds to
    the world (a fixed joint naming one body), and that weld (Isaac Lab's ``fix_root_link`` fixes the root)."""
    stage = source.GetStage()
    for joint in [p for p in Usd.PrimRange(source) if p.IsA(UsdPhysics.FixedJoint)]:
        bodies = [b for b in _bodies_of_joint(stage, joint) if b is not None]
        if len(bodies) != 1:
            continue
        for part in bodies[0].GetChildren():
            name = part.GetName().lower()
            if not part.HasAPI(UsdPhysics.RigidBodyAPI) and any(name == w or name.startswith(w + "_")
                                                                 for w in SCENERY_WORDS):
                part.SetActive(False)
        joint.SetActive(False)


def drop_lids(source, up_axis):
    """A container is open: of two bodies its source welds together (a fixed joint), drop the one reaching higher
    (its lid)."""
    stage = source.GetStage()
    up = 1 if up_axis == "Y" else 2
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for joint in [p for p in Usd.PrimRange(source) if p.IsA(UsdPhysics.FixedJoint)]:
        bodies = _bodies_of_joint(stage, joint)
        if None in bodies or bodies[0] == bodies[1]:
            continue
        tops = [world_range(cache, b).GetMax()[up] for b in bodies]
        bodies[tops.index(max(tops))].SetActive(False)


def _body_of(stage, path):
    "The rigid body owning ``path`` (itself or its nearest ancestor with RigidBodyAPI)."
    prim = stage.GetPrimAtPath(path)
    while prim and prim.IsValid() and not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return prim if prim and prim.IsValid() else None


def _zero_masses(scope, bodies):
    "Authored masses (a 286 kg cabinet) -> density from realm.sim.mass; mesh-level masses would override it."
    for body in bodies:
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr().Set(0.0)
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0, 0, 0))
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(-math.inf, -math.inf, -math.inf))
    for prim in Usd.PrimRange(scope):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI) and "PhysicsMassAPI" in prim.GetAppliedSchemas():
            prim.RemoveAppliedSchema("PhysicsMassAPI")


def _joints(stage, scope, art, merge):
    "``({name: joint row}, child body paths)``: merged links, welds and fixed joints deactivated, limits applied."
    joints, children = {}, set()
    for prim in Usd.PrimRange(scope):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = [_body_of(stage, t) for t in joint.GetBody0Rel().GetTargets()]
        body1 = [_body_of(stage, t) for t in joint.GetBody1Rel().GetTargets()]
        merged = any(t.name in merge or stage.GetPrimAtPath(t).GetParent().GetName() in merge
                     for t in joint.GetBody1Rel().GetTargets())
        if (merged or not body1 or body1[0] is None or (body0 and body0[0] is None) or (body0 and body0[0] == body1[0])
                or prim.IsA(UsdPhysics.FixedJoint)):
            prim.SetActive(False)
            continue
        children.add(body1[0].GetPath())
        name = prim.GetName()
        if name in art.get("limits", {}):
            lower, upper = art["limits"][name]
            prim.GetAttribute("physics:lowerLimit").Set(float(lower))
            prim.GetAttribute("physics:upperLimit").Set(float(upper))
        if name in art.get("lock", ()):
            prim.GetAttribute("physics:lowerLimit").Set(0.0)
            prim.GetAttribute("physics:upperLimit").Set(0.0)
            continue
        joints[name] = {
            "type": "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else "prismatic",
            "lower": float(prim.GetAttribute("physics:lowerLimit").Get()),
            "upper": float(prim.GetAttribute("physics:upperLimit").Get()),
            "child": under_obj(body1[0].GetPath()),
        }
    return joints, children


def articulate(stage, scope, art):
    """Turn the source's bodies and joints into one articulation; returns its registry ``articulated`` entry.

    Merged links, fixed-to-world bases (Isaac Lab fixes the root) and welds are deactivated; locked joints get
    zero limits. The single remaining unparented body is the root link.
    """
    merge = set(art.get("merge", ()))
    for prim in Usd.PrimRange(scope):
        if prim.IsA(UsdPhysics.Scene):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if "PhysxArticulationAPI" in prim.GetAppliedSchemas():
                prim.RemoveAppliedSchema("PhysxArticulationAPI")
    bodies = [prim for prim in Usd.PrimRange(scope) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    _zero_masses(scope, bodies)
    joints, children = _joints(stage, scope, art, merge)
    roots = [body for body in bodies if body.GetPath() not in children and body.GetName() not in merge]
    assert len(roots) == 1, f"articulation roots {roots}; bodies {[b.GetName() for b in bodies]}; children {children}"
    info = {
        "joints": joints,
        "links": {body.GetName(): under_obj(body.GetPath()) for body in bodies if body.GetName() not in merge},
        "root_link": under_obj(roots[0].GetPath()),
    }
    if art.get("openable"):
        name = art["openable"]
        lower, upper = joints[name]["lower"], joints[name]["upper"]
        closed_at_lower = abs(lower) <= abs(upper)  # closed at the limit nearer zero
        info["openable"] = {
            "joint": name,
            "closed": lower if closed_at_lower else upper,
            "open": upper if closed_at_lower else lower,
            **({"start_fraction": art["start_fraction"]} if "start_fraction" in art else {}),
        }
    if art.get("toggle"):
        joint = joints[art["toggle"]["joint"]]  # off at its lower limit (at the upper one for `on_below`)
        info["toggle"] = {**art["toggle"], "start": joint["upper"] if "on_below" in art["toggle"] else joint["lower"]}
    return info


def _ancestors(prim, stop):
    parent = prim.GetParent()
    while parent and parent.IsValid() and parent != stop.GetParent():
        yield parent
        parent = parent.GetParent()


def lift_nested_bodies(stage, source, source_layer, source_root):
    """Re-reference every rigid body nested under another one as a sibling of the source (PhysX rejects nested
    bodies), keeping its world pose and bound materials and retargeting the joints; returns how many."""
    bodies = [prim for prim in Usd.PrimRange(source) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    nested = [body for body in bodies if any(a.HasAPI(UsdPhysics.RigidBodyAPI) for a in _ancestors(body, source))]
    moved = {}
    now = Usd.TimeCode.Default()
    for body in nested:
        materials = {}
        for prim in Usd.PrimRange(body):
            if prim.IsA(UsdGeom.Gprim):
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if material:
                    materials[prim.GetPath().MakeRelativePath(body.GetPath())] = material.GetPath()
        in_source = (UsdGeom.Xformable(body).ComputeLocalToWorldTransform(now)
                     * UsdGeom.Xformable(source).ComputeLocalToWorldTransform(now).GetInverse())
        lifted = stage.DefinePrim(source.GetParent().GetPath().AppendChild("lifted_" + body.GetName()))
        lifted.GetReferences().AddReference(source_layer,
                                            source_root.AppendPath(body.GetPath().MakeRelativePath(source.GetPath())))
        xform = UsdGeom.Xformable(lifted)
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(False)
        xform.AddTransformOp().Set(in_source)
        for relative, material_path in materials.items():
            prim = stage.GetPrimAtPath(lifted.GetPath().AppendPath(relative))
            if prim:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath(material_path)))
        moved[body.GetPath()] = lifted.GetPath()
        body.SetActive(False)
    for prim in Usd.PrimRange(source):
        if prim.IsA(UsdPhysics.Joint):
            for rel in (UsdPhysics.Joint(prim).GetBody0Rel(), UsdPhysics.Joint(prim).GetBody1Rel()):
                targets = [next((moved[old].AppendPath(t.MakeRelativePath(old)) for old in moved if t.HasPrefix(old)), t)
                           for t in rel.GetTargets()]
                if targets != list(rel.GetTargets()):
                    rel.SetTargets(targets)
    return len(nested)


def front_yaw(stage, scope, art, cache):
    "Degrees about z (a multiple of 90) that turn the prop's door / switch link onto +x of its body."
    name = art.get("openable") or (art.get("toggle") or {}).get("joint")
    joint = next((p for p in Usd.PrimRange(scope) if p.IsA(UsdPhysics.Joint) and p.GetName() == name), None)
    if joint is None:
        return 0.0
    link = _body_of(stage, UsdPhysics.Joint(joint).GetBody1Rel().GetTargets()[0])
    link_range, all_range = world_range(cache, link), world_range(cache, scope)
    offset = (link_range.GetMin() + link_range.GetMax()) / 2 - (all_range.GetMin() + all_range.GetMax()) / 2
    horizontal = math.hypot(offset[0], offset[1])
    if horizontal < 1e-3 or horizontal < 0.5 * abs(offset[2]):  # centred or above / below: no front
        return 0.0
    return -90.0 * round(math.atan2(offset[1], offset[0]) / (math.pi / 2))


def relativize(scope):
    "Replace resetXformStack transforms with the equivalent parent-relative ones (they would ignore the wrapper)."
    now = Usd.TimeCode.Default()
    reset = [p for p in Usd.PrimRange(scope) if p.IsA(UsdGeom.Xformable) and UsdGeom.Xformable(p).GetResetXformStack()]
    world = {p.GetPath(): UsdGeom.Xformable(p).ComputeLocalToWorldTransform(now) for p in reset}
    parent = {p.GetPath(): UsdGeom.Xformable(p.GetParent()).ComputeLocalToWorldTransform(now) for p in reset}
    for prim in reset:
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(False)
        xform.AddTransformOp().Set(world[prim.GetPath()] * parent[prim.GetPath()].GetInverse())


def uninstance(root):
    while True:
        instances = [p for p in Usd.PrimRange(root) if p.IsInstance()]
        if not instances:
            return
        for prim in instances:
            prim.SetInstanceable(False)


def rotation_quat(rows):
    "The orientation of the rotation with matrix ``rows`` (column-vector convention: x' = rows @ x)."
    rot = Gf.Matrix3d(*[float(rows[j][i]) for i in range(3) for j in range(3)])
    return Gf.Rotation(Gf.Matrix4d(rot, Gf.Vec3d(0)).ExtractRotation()).GetQuat()


def perm_quat(p):
    "Proper rotation taking source axis p[i] onto axis i (a reflection is mirrored back in x, never z)."
    return rotation_quat(axes_matrix(p))


def _turn(orient_op, rotation):
    "Append ``rotation`` to the wrapper's orientation."
    orient_op.Set(Gf.Quatd((Gf.Rotation(orient_op.Get()) * rotation).GetQuat()))


def _bind_physics_material(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants, "physics")


# ---------------------------------------------------------------- REALM-authored props

#: The two prop looks a part names (``look``: light, the default, or dark) and the prop roughness.
PROP_LOOKS = {"light": (.8, .82, .84), "dark": (.07, .08, .09)}
PROP_ROUGHNESS = .6
#: A prop body's authored mass: its box volume at this density (kg/m^3), at most PROP_MAX_MASS kg.
PROP_DENSITY, PROP_MAX_MASS = 450, .25


def _prop_material(stage, name, color):
    mat = UsdShade.Material.Define(stage, "/obj/Looks/" + name)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(PROP_ROUGHNESS)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _prop_part(stage, part, looks):
    """One ``procedural.parts`` row under ``/obj``: a ``box`` (``size``, ``yaw`` deg), a ``cylinder`` (``radius``,
    ``height``, ``axis``) or a convex ``mesh`` (``points``, ``counts``, ``indices``), at ``at``, in its ``look``,
    colliding unless ``collide: false``."""
    path = "/obj/" + part["name"]
    if part["shape"] == "box":
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(1.)
        xf = UsdGeom.XformCommonAPI(geom)
        xf.SetTranslate(Gf.Vec3d(*part["at"]))
        xf.SetRotate(Gf.Vec3f(0, 0, part.get("yaw", 0)))
        xf.SetScale(Gf.Vec3f(*part["size"]))
    elif part["shape"] == "cylinder":
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateRadiusAttr(part["radius"])
        geom.CreateHeightAttr(part["height"])
        geom.CreateAxisAttr(part.get("axis", "Z"))
        UsdGeom.XformCommonAPI(geom).SetTranslate(Gf.Vec3d(*part["at"]))
    else:
        geom = UsdGeom.Mesh.Define(stage, path)
        geom.CreatePointsAttr([tuple(p) for p in part["points"]])
        geom.CreateFaceVertexCountsAttr(part["counts"])
        geom.CreateFaceVertexIndicesAttr(part["indices"])
        geom.CreateSubdivisionSchemeAttr("none")
    if part["shape"] == "cylinder":   # (a cylinder's collider is applied before its look, as authored)
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    elif part["shape"] == "mesh":
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(looks[part.get("look", "light")])
    if part["shape"] == "box" and part.get("collide", True):
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())


def author_prop(procedural, path):
    """A REALM-authored prop from its row's ``procedural`` data (``size`` m, ``parts``); returns its measured fields."""
    size = procedural["size"]
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(min(PROP_MAX_MASS, math.prod(size) * PROP_DENSITY))
    looks = {name: _prop_material(stage, name, color) for name, color in PROP_LOOKS.items()}
    for part in procedural["parts"]:
        _prop_part(stage, part, looks)
    stage.GetRootLayer().Export(str(path))
    facts = inspect_stage(str(path))
    return {"native_extent": facts["extent"], "centre_offset": facts["origin_offset"]}
