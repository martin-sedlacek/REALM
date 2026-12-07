"""DROID ``ObjectSpec`` -> Isaac Lab asset cfg (container only); the one object path of both builders."""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import bind_visual_material, clone
from pxr import Usd, UsdGeom, UsdPhysics

from realm.assets.contact_material import object_material
from realm.assets.mass_rule import object_hint
from realm.environments.masses import primitive_mass
from realm.environments.spec import ObjectSpec
from realm.sim.articulation import fixed_root_spawner, newton_limit_spawner
from realm.sim.colliders import PRECISE_ROLES
from realm.sim.frames import prim_origin
from realm.sim.materials import bind_material
from realm.sim.mass import apply_mass_rule, resolve_collision_api_prims
from realm.sim.layout import (DEFAULT_JOINT_DAMPING, DEFAULT_PRIMITIVE_RGBA, LOCK_DAMPING,
                               LOCK_STIFFNESS, merged_body)
from realm.sim.object_rules import DEFAULT_TASK_JOINT_EFFORT, ColliderRulesSpawn, cylinder_dims
from realm.sim.object_usd import _body_count_factory, body_offset_of, effective_origin_offset, inspect_usd, usd_path_of
from realm.sim.presets import SimPreset
from realm.sim.spawn_normalize import finish_spawn, report_normalized
from realm.sim.spawn_rules import SIMREADY_VARIANTS


def view_body_offset(spec: ObjectSpec, catalog, preset: SimPreset):
    """:func:`body_offset_of` the asset of a movable, non-articulated ``spec`` whose view body is not its prim."""
    variants = tuple(SIMREADY_VARIANTS[preset.physics_family].items()) if spec.kind == "simready" else ()
    return body_offset_of(usd_path_of(spec, catalog), variants)



def _rigid_body_props(kinematic: bool):

    # schemas_cfg.py:123 UsdPhysicsRigidBodyCfg(kinematic_enabled): applied to every RigidBodyAPI carrier below.
    return sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True) if kinematic else None


def primitive_spawner(spec: ObjectSpec, material: dict | None = None):
    "A primitive's shape spawner; ``material``: its REALM-declared physics material (``RigidBodyMaterialCfg`` keywords)."

    rgba = spec.primitive.get("rgba", DEFAULT_PRIMITIVE_RGBA)
    extent = [float(v) for v in spec.bounding_box]
    common = dict(
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True if spec.fixed_base else None),
        # REALM's mass rule on the primitive's solid (the planner's plan_mass is the same call)
        mass_props=sim_utils.MassCfg(mass=primitive_mass(spec)),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(float(c) for c in rgba[:3])),
        activate_contact_sensors=True,
    )
    if material is not None:
        common["physics_material"] = sim_utils.RigidBodyMaterialCfg(**material)
    shape = spec.primitive["shape"]
    if shape == "cube":
        return sim_utils.CuboidCfg(size=tuple(extent), **common)
    if shape == "sphere":
        return sim_utils.SphereCfg(radius=0.5 * min(extent), **common)
    if shape == "cylinder":
        axis, radius, height = cylinder_dims(extent)
        return sim_utils.CylinderCfg(radius=radius, height=height, axis=axis, **common)
    raise ValueError(f"{spec.name}: unknown primitive shape {shape!r}")


#: Rigid-body schemas moved from a merged object's parts to its prim (layout.merged_body).
_BODY_SCHEMAS = ("PhysicsRigidBodyAPI", "PhysxRigidBodyAPI")


def one_body_spawner():
    """``UsdFileCfg.func`` spawning a welded multi-body asset as one compound rigid body."""
    return clone(spawn_usd_as_one_body)


def spawn_usd_as_one_body(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """``spawn_from_usd_file``, then one rigid body at the prim; contact reporting via the clone wrapper (prims.py:742)."""
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg.replace(activate_contact_sensors=False),
                               translation, orientation)
    for part in Usd.PrimRange(prim):
        if part == prim:
            continue
        if part.IsA(UsdPhysics.Joint):
            part.SetActive(False)
            continue
        for schema in _BODY_SCHEMAS:
            if schema in part.GetAppliedSchemas():
                part.RemoveAppliedSchema(schema)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    return prim


def spawn_usd_with_material(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """``spawn_from_usd`` binding ``cfg.visual_material`` per mesh / subset (prims.py:766): kitless skips it (from_files.py:748)."""
    material = cfg.visual_material
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg.replace(visual_material=None),
                               translation, orientation)
    for part in Usd.PrimRange(prim):
        if part.IsInstance():
            part.SetInstanceable(False)
    material_path = f"{prim_path}/{cfg.visual_material_path}"
    material.func(material_path, material)
    stage = prim.GetStage()
    for part in Usd.PrimRange(prim):
        if part.IsA(UsdGeom.Mesh) or part.IsA(UsdGeom.Subset):
            bind_visual_material(part.GetPath(), material_path, stage=stage)
    return prim


def with_visual_material(spawn, material):
    """A surface spawner restyled with ``material``; its geometry and physics are unchanged."""
    if not isinstance(spawn, sim_utils.UsdFileCfg):
        return spawn.replace(visual_material=material)   # shapes bind their material kitless too
    rules = getattr(spawn.func, "_realm_collider_rules", None)     # the collider default stays on
    if (rules.base if rules else spawn.func) != sim_utils.UsdFileCfg().func:
        raise NotImplementedError("restyling a USD surface with a custom spawner (one body / fixed root)")
    func = clone(spawn_usd_with_material)
    if rules:
        func = collider_rules_spawner(func, precise=rules.precise, newton=rules.newton, grasped=rules.grasped,
                                      hints=rules.hints, material=rules.material)
    return spawn.replace(func=func, visual_material=material)


def usd_spawner(spec: ObjectSpec, usd_path: str, preset: SimPreset, one_body: bool = False, hints=(),
                material: dict | None = None):
    "A USD object's spawner; ``material``: its REALM-declared physics material, bound on every collider at spawn."

    scale = tuple(float(s) for s in spec.scale)
    kwargs = dict(
        usd_path=usd_path,
        scale=None if all(abs(s - 1.0) < 1e-9 for s in scale) else scale,
        activate_contact_sensors=True,
    )
    if spec.kind == "simready":
        kwargs["variants"] = dict(SIMREADY_VARIANTS[preset.physics_family])
    if one_body:
        kwargs["func"] = one_body_spawner()
    if spec.is_articulated:
        if spec.fixed_base:
            kwargs["func"] = fixed_root_spawner()
        else:
            kwargs["fix_root_link"] = False
    elif spec.fixed_base:
        kwargs["rigid_props"] = _rigid_body_props(True)
    if spec.is_articulated:
        kwargs["func"] = normalizer_spawner(kwargs.get("func") or sim_utils.UsdFileCfg().func, preset.physics_family,
                                            material, hints=hints)
        if preset.physics_family == "newton":
            kwargs["func"] = newton_limit_spawner(kwargs["func"])
    else:
        kwargs["func"] = collider_rules_spawner(kwargs.get("func") or sim_utils.UsdFileCfg().func,
                                                precise=spec.role in PRECISE_ROLES,
                                                newton=preset.physics_family == "newton",
                                                grasped=spec.role == "main", hints=hints, material=material,
                                                receiver_dt=preset.physics_dt if spec.role == "target" else None)
    return sim_utils.UsdFileCfg(**kwargs)


def normalizer_spawner(base, engine: str, material: dict | None = None, hints=()):
    """``base``, then REALM's collision-API rule (``realm.sim.mass.resolve_collision_api_prims``: a collision API on
    a non-gprim moves to its gprims, as ``finish_spawn`` does for rigid spawns), the mass rule on every link without an authored mass (``realm.sim.mass.apply_mass_rule``
    ``unauthored_only``: the planner's ``masses.articulated_mass``; authored links keep theirs), ``material`` on every
    collider (``realm.sim.materials.bind_material``, as ``finish_spawn`` binds it) and the spawn normaliser (for
    spawns finish_spawn skips: articulated objects)."""

    def spawn_fn(prim_path, spawn_cfg, *args, **kwargs):
        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        resolved = resolve_collision_api_prims(prim, engine)
        if resolved:
            print(f"colliders: {prim.GetPath()} collision API on a non-gprim moved to its gprims {resolved}", flush=True)
        notes = []
        if apply_mass_rule(prim, hints, notes=notes, engine=engine, unauthored_only=True):
            print(f"masses: {prim.GetPath()} links without an authored mass: {'; '.join(notes)}", flush=True)
        if material is not None:
            print(f"materials: {prim.GetPath()} mu {material['static_friction']:g} "
                  f"({material.get('friction_combine_mode', 'average')}) on {bind_material(prim, material)} colliders",
                  flush=True)
        report_normalized(prim, engine)
        return prim

    # A resolved convexDecomposition on Newton takes REALM's CoACD route, installed for the process by any rigid
    # spawn's finish_spawn (every scene has one: its support and scenery).
    return clone(spawn_fn) if not hasattr(base, "__wrapped__") else spawn_fn


def collider_rules_spawner(base, precise: bool, newton: bool, grasped: bool = False, hints=(),
                           support: dict | None = None, material: dict | None = None,
                           receiver_dt: float | None = None):
    """``base`` (a ``UsdFileCfg.func``), then REALM's collider default and the spawn normaliser via ``finish_spawn``;
    ``support``: the spawn is a robot's static support, reduced by this rule (``reduce_support_hulls``);
    ``material``: the spawn's declared physics material (its class, or a support's), bound on every collider."""
    func = finish_spawn(base, engine="newton" if newton else "physx", precise=precise, grasped=grasped,
                        hints=hints, support=support, material=material, receiver_dt=receiver_dt)
    func._realm_collider_rules = ColliderRulesSpawn(base, precise, newton, grasped, hints, material)
    return func


def with_support_material(spawn, material: dict):
    """A support surface's spawner binding its declared ``material`` (``RigidBodyMaterialCfg`` keywords) in place
    of its class's at build time: a shape through its ``physics_material``, a USD asset on every collider after
    REALM's collider rules. Rule: every support surface steps with a REALM-declared material
    (tooling/physics/delivery_compare.py checks it)."""
    # Isaac Lab 3.0.0 sim/spawners/materials/physics_materials_cfg.py (RigidBodyMaterialCfg);
    # VERIFY-IN-CONTAINER: Newton's USD import reads the physics-purpose binding on the static surface.
    if not isinstance(spawn, sim_utils.UsdFileCfg):
        return spawn.replace(physics_material=sim_utils.RigidBodyMaterialCfg(**material))
    rules = getattr(spawn.func, "_realm_collider_rules", None)
    if rules is None:
        raise NotImplementedError("a support material on a USD surface spawned without REALM's collider rules")
    return spawn.replace(func=collider_rules_spawner(rules.base, precise=rules.precise, newton=rules.newton,
                                                     grasped=rules.grasped, hints=rules.hints, material=material))


def articulated_object_cfg(spec: ObjectSpec, usd_path: str, preset: SimPreset, prim_path: str,
                           origin_offset=None, material: dict | None = None, hints=()):
    art = spec.articulation
    joint = str(art["joint"])
    info = inspect_usd(usd_path)
    joint_names = [j[0] for j in info["joints"]]
    if joint_names and joint not in joint_names:
        raise ValueError(f"{spec.name}: task joint {joint!r} not among the asset's joints {joint_names}")
    actuators = {
        "task": ImplicitActuatorCfg(
            joint_names_expr=[joint],
            stiffness=float(art.get("stiffness") or 0.0),
            damping=float(art.get("damping") if art.get("damping") is not None else DEFAULT_JOINT_DAMPING),
            joint_effort_limit=float(art.get("max_effort") or DEFAULT_TASK_JOINT_EFFORT),
        )
    }
    others = [name for name in joint_names if name != joint]
    if others:
        actuators["locked"] = ImplicitActuatorCfg(joint_names_expr=others, stiffness=LOCK_STIFFNESS,
                                                  damping=LOCK_DAMPING)
    # Isaac Lab 3.0.0 rejects overlapping patterns ('.*' and the task joint), so name each joint.
    joint_pos = {name: 0.0 for name in others}
    joint_pos[joint] = float(art.get("init_pos") or 0.0)
    origin = prim_origin(spec, origin_offset)
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=usd_spawner(spec, usd_path, preset, hints=hints, material=material),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(float(v) for v in origin), rot=tuple(float(v) for v in spec.orientation),
            joint_pos=joint_pos),
        actuators=actuators,
    )


def object_cfg(spec: ObjectSpec, prim_path: str, preset: SimPreset, catalog, one_body: bool | None = None):
    """(cfg, has_view): RigidObjectCfg / ArticulationCfg with a view, or AssetBaseCfg for fixed non-articulated objects."""
    origin_offset = effective_origin_offset(spec, catalog)
    pos = tuple(float(v) for v in prim_origin(spec, origin_offset))
    rot = tuple(float(v) for v in spec.orientation)
    # Every object steps with its material class's material, the same attributes on every engine.
    material = object_material(spec, catalog)
    if spec.kind == "primitive":
        spawn = primitive_spawner(spec, material)
    elif spec.is_articulated:
        return articulated_object_cfg(spec, usd_path_of(spec, catalog), preset, prim_path,
                                      origin_offset=origin_offset, material=material,
                                      hints=object_hint(spec, catalog)), True
    else:
        spawn = usd_spawner(spec, usd_path_of(spec, catalog), preset,
                            one_body=merged_body(spec, _body_count_factory(catalog)) if one_body is None else one_body,
                            hints=object_hint(spec, catalog), material=material)
    if spec.fixed_base:
        return AssetBaseCfg(prim_path=prim_path, spawn=spawn,
                            init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot)), False
    return RigidObjectCfg(prim_path=prim_path, spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot)), True
