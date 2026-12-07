"""P8.1.2-3 delivery comparison (host): what REALM declares for a cell, against what an engine says it steps with.

    uv run python -m tooling.physics.delivery_compare declared --robot DROID --task rotate_mug --kind B-HOBJ \
        --seed 0 --preset physx
    uv run python -m tooling.physics.delivery_compare compare --dump tmp/p8/delivery/<cell>.json \
        [--reference tests/golden/r15_delivery_declared.json]
    uv run --with usd-core==26.11 python -m tooling.physics.delivery_compare reference \
        --json tests/golden/r15_delivery_declared.json --page wiki/r15/delivery-declared.md   # R2.1's reference

The declared side (:func:`declared_cell`) is host-pure: the robot definition and its per-engine actuator
groups (``realm.robots.robot_cfg.physics_actuators``), the PhysX solver iterations (``robot_cfg``), a G1
profile's plan provenance (gains, armature, friction; the Dex1 mimic followers undriven), another shared profile's
settings as its family's actuator data names them (``realm/config/robots/<family>/reference.yaml`` ``actuators``:
gains, effort, finger velocity), the mass rule's decision (``realm.environments.masses``)
under the plan's B-HOBJ factors (``mass_scale`` clipped at ``mass_clip_kg``, inertia scaled with it), every
object's class material (``realm.assets.contact_material``: one coefficient, restitution 0, combine ``max``, the
same on every engine) and the shared engine's ``TABLE_MATERIAL*`` (read from the source with ``ast``: that
module imports the simulator), the collider rung the collider snapshot records
(``tests/golden/collider_snapshot.json``), an articulated main's planned joint, and the preset's time step and
substeps. A field REALM sets nowhere is declared with value ``None`` (the engine's default applies): the
comparison lists the engine's value as ``undeclared``.

The comparison rule (:func:`compare`): every declared field against every matching engine record; equal
within the field's tolerance (:data:`TOLERANCE`, relative, absolute floor) is silent, otherwise one row
``declared, engine, ratio, where it is declared``. Every authored attribute the dump found on the stage is
compared with the engine value it maps to (``maps_to``): a different value is ``authored_not_in_effect``
(the Robotiq's authored 64/1 iterations when the solver runs 16/1), none at all ``authored_not_reported``.

Dump format (``realm-delivery-dump/1``), one JSON file per cell and phase, written by the GPU census
(P8.1.1, ``tooling/physics/delivery_census.py``, GPU; ``tooling/physics/delivery_summary.py`` compares a whole
census), env 0 unless ``env`` says otherwise::

    {"format": "realm-delivery-dump/1",
     "cell": {"robot": "DROID", "task": "rotate_mug", "kind": "B-HOBJ", "seed": 0, "preset": "physx",
              "num_envs": 2, "commit": "<sha>", "phase": "reset2"},      # "built" | "reset1" | "reset2"
     "scene": {"physics_dt": 0.00833, "decimation": 8, "substeps": 1, "gravity": [0, 0, -9.81],
               "solver": {...engine options, free form...}},
     "actors": [{"entity": "robot", "name": "<articulation root path>",
                 "solver_position_iterations": 16, "solver_velocity_iterations": 1}],
     "bodies": [{"entity": "object:mug", "name": "<body name or path>", "env": 0, "mass": 0.31,
                 "inertia_diag": [..3], "principal_axes": [x, y, z, w], "com": [..3]}],
     "shapes": [{"entity": "object:mug", "name": "<collider path>", "body": "<body name>",
                 "static_friction": 1.0, "dynamic_friction": 0.8, "restitution": 0.0,
                 "friction_combine": "average", "restitution_combine": "average",
                 "contact_offset": 0.002, "rest_offset": 0.0, "collider": "convexHull", "vertices": 64}],
     "joints": [{"entity": "robot", "name": "panda_joint1", "lower": -2.9, "upper": 2.9,
                 "velocity_limit": 2.175, "effort_limit": 87.0, "stiffness": 0.0, "damping": 0.0,
                 "armature": 0.25, "friction": 0.0, "drive_type": "force"}],
     "authored": [{"entity": "robot", "path": "/World/envs/env_0/Robot/Robotiq_2F_85",
                   "attribute": "physxArticulation:solverPositionIterationCount", "value": 64,
                   "maps_to": ["actors", "solver_position_iterations"], "name": "<record name or regex>"}]}

``entity`` is ``robot``, ``support:<name>`` (the robot's static support or the shared table, ``support:table``)
or ``object:<plan object name>``. Values are what the engine reports: PhysX from the tensor views and the
PhysX property queries, Newton from the model arrays and the MuJoCo-Warp model the solver steps (never the
builder's inputs). Masses in kg, lengths in m, angles in rad, velocities in rad/s or m/s. ``authored`` lists
every physics attribute the census found authored on the stage that names a quantity in the other sections.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Optional

import numpy as np

FORMAT = "realm-delivery-dump/1"
ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ("scene", "actors", "bodies", "shapes", "joints")
#: field -> (relative tolerance, absolute floor): float32 read-backs, products for derived values.
TOLERANCE = {
    "mass": (1e-4, 1e-7), "mass_total": (1e-4, 1e-7), "inertia_diag": (1e-3, 1e-10),
    "static_friction": (1e-5, 1e-6), "dynamic_friction": (1e-5, 1e-6), "restitution": (1e-5, 1e-6),
    "lower": (1e-4, 1e-5), "upper": (1e-4, 1e-5), "velocity_limit": (1e-4, 1e-6), "effort_limit": (1e-4, 1e-6),
    "stiffness": (1e-4, 1e-8), "damping": (1e-4, 1e-8), "armature": (1e-4, 1e-8), "friction": (1e-4, 1e-8),
    "physics_dt": (1e-6, 1e-9), "decimation": (0.0, 0.0), "substeps": (0.0, 0.0),
    "solver_position_iterations": (0.0, 0.0), "solver_velocity_iterations": (0.0, 0.0),
}
DEFAULT_TOLERANCE = (1e-4, 1e-8)
#: PhysX ``mass_total`` rows within this relative band of the declared value (outside :data:`TOLERANCE`) are
#: ``explained``, listed, not hidden: PhysX steps with exactly the body mass the spawn authors (the census's
#: ``authored`` physics:mass equals the engine's to the last bit, e.g. the teaspoon, one collider), and that spawn-time
#: mass-rule decision on the shipped SimReady package differs from the plan's decision on the stored facts by up to
#: 0.13 % (R2.1, 2026-11-27; A-R13.1). Newton keeps :data:`TOLERANCE`.
PHYSX_MASS_TOTAL_EXPLAINED = 2e-3
EXPLAINED_MASS_WHY = ("explained: PhysX delivers the spawn's authored body mass exactly; the spawn's mass-rule "
                      "decision on the shipped package differs from the plan's on the stored facts (<= 0.2 %)")
#: The material fields a support surface must step with as declared (``support_failures``).
SUPPORT_FIELDS = ("static_friction", "dynamic_friction", "friction_combine")
#: Newton reports a collider by its ``GeoType`` name: the declared kinds (USD approximation or primitive shape)
#: each one delivers. A hull and the pieces of a decomposition are both convex meshes to the solver.
NEWTON_COLLIDERS = {"BOX": {"cube", "boundingCube"}, "SPHERE": {"sphere", "boundingSphere"},
                    "CONVEX_MESH": {"convexHull", "convexDecomposition"}}


@dataclass(frozen=True)
class Declared:
    """One declared field: ``entity``, record section, record ``name`` (regex, full match), field, value, where.
    ``value`` None: REALM declares nothing; the engine's default applies."""
    entity: str
    section: str
    name: str
    field: str
    value: object
    where: str


# --------------------------------------------------------------------------------------------------------------
# reading REALM's own constants without importing simulator modules
# --------------------------------------------------------------------------------------------------------------
def source_constant(path: str, name: str) -> tuple:
    """(keyword dict or literal, "path:line") of a module-level ``name = Call(k=v, ...)`` / ``dict(...)`` / literal,
    read with ``ast`` (the module may import the simulator)."""
    tree = ast.parse((ROOT / path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
            if isinstance(value, ast.Call):
                out = {kw.arg: ast.literal_eval(kw.value) for kw in value.keywords}
            else:
                out = ast.literal_eval(value)
            return out, f"{path}:{node.lineno}"
    raise KeyError(f"{name} not assigned at module level in {path}")


def declared_materials() -> dict:
    "name -> (values, where) of every physics material REALM authors."
    return {name: source_constant(path, name) for path, name in (
        ("realm/sim/shared_scene.py", "TABLE_MATERIAL"),
        ("realm/sim/shared_scene.py", "TABLE_MATERIAL_PAD_COMBINE"),
        ("realm/sim/shared_scene.py", "CONVEYOR_MATERIAL"),
    )}


# --------------------------------------------------------------------------------------------------------------
# the declared side
# --------------------------------------------------------------------------------------------------------------
def _scene(preset_name: str, shared_hz: Optional[float]) -> list:
    "Time step (DROID: the preset's; a shared robot: its own ``physics_hz``), DROID's decimation, Newton substeps."
    from realm.config.engine import NEWTON_SUBSTEPS
    from realm.sim.presets import resolve_preset

    preset = resolve_preset(preset_name)
    if shared_hz:
        out = [Declared("scene", "scene", "scene", "physics_dt", 1.0 / shared_hz, "the shared robot's physics_hz")]
    else:
        where = f"realm/sim/presets.py ({preset.name})"
        out = [Declared("scene", "scene", "scene", "physics_dt", preset.physics_dt, where),
               Declared("scene", "scene", "scene", "decimation", preset.decimation, where)]
    if preset.physics_family == "newton":
        out.append(Declared("scene", "scene", "scene", "substeps", NEWTON_SUBSTEPS, "realm/config/engine.py NEWTON_SUBSTEPS"))
    return out


def _droid_robot(spec, family: str) -> list:
    from realm.robots import robot_cfg
    from realm.robots.definition import load_definition

    definition = load_definition(spec.robot.definition)
    where = f"realm/robots/definitions/{spec.robot.definition}.yaml"
    out = []
    groups = robot_cfg.physics_actuators(definition, family, spec.robot.actuator_overrides)
    for group in groups.values():
        for field in ("stiffness", "damping", "effort_limit", "velocity_limit", "armature", "friction"):
            value = getattr(group, field)
            if value is None:
                continue
            per_joint = value if isinstance(value, dict) else {pattern: value for pattern in group.joints}
            for pattern, v in per_joint.items():
                out.append(Declared("robot", "joints", pattern, field, float(v), f"{where} actuators.{group.name}"))
    if family == "physx":
        for field, value in (("solver_position_iterations", robot_cfg.PHYSX_POSITION_ITERATIONS),
                             ("solver_velocity_iterations", robot_cfg.PHYSX_VELOCITY_ITERATIONS)):
            out.append(Declared("robot", "actors", ".*", field, value, "realm/robots/robot_cfg.py PHYSX_*_ITERATIONS"))
    out += _default_material_rows()
    return out


def _default_material_rows() -> list:
    """DROID's robot links and Robotiq pads (REALM declares no pad friction for DROID) and the ground plane: the
    declared default material (``realm.assets.contact_material.default_material``), the same on every engine."""
    from realm.assets.contact_material import DEFAULT_MU, default_material

    where = f"realm/assets/contact_material.py DEFAULT_MU {DEFAULT_MU:g}"
    return (_material_rows("robot", default_material(), where + ", bound by realm/sim/articulation.py robot_spawner")
            + _material_rows("support:defaultGroundPlane", default_material(),
                             where + ", realm/sim/scene_builder.py ground"))


def g1_mimic_followers(profile, configuration: dict, family: str) -> set:
    """The Dex1 finger joints a G1 profile spawns as undriven mimic followers (``realm/robots/g1.py``
    ``finger_followers``: stiffness and damping 0) under the plan's knobs; on Newton the followers join the
    leaders' drive when ``newton_driven_followers`` is set or ``newton_finger_mimic`` is off
    (``realm/sim/shared_backend.py`` ``newton_finger_actuators``)."""
    if profile.family != "g1" or not configuration.get("finger_mimic", True):
        return set()
    if family == "newton" and (configuration.get("newton_driven_followers") or
                               not configuration.get("newton_finger_mimic", True)):
        return set()
    return {profile.finger_joints[side][1] for side in profile.sides}


def _g1_robot(profile, transfer, family: str) -> list:
    "A G1 profile's gains as its plan records them (``transfer.provenance.dynamics``); mimic followers undriven."
    dynamics = transfer.provenance["dynamics"]
    configuration = transfer.configuration or {}
    where = f"plan transfer.provenance.dynamics ({transfer.provenance.get('model')})"
    followers = g1_mimic_followers(profile, configuration, family)
    finger_kd = dynamics.get("finger_kd")
    kd_where = where
    if family == "newton" and configuration.get("newton_finger_kd") is not None:
        finger_kd, kd_where = configuration["newton_finger_kd"], "plan configuration newton_finger_kd"
    out = []
    for side in profile.sides:
        for k, joint in enumerate(profile.arm_joints[side]):
            for key, field in (("arm_kp", "stiffness"), ("arm_kd", "damping"), ("arm_armature", "armature"),
                               ("arm_friction", "friction")):
                if key in dynamics and k < len(dynamics[key]):
                    out.append(Declared("robot", "joints", re.escape(joint), field, float(dynamics[key][k]), where))
        for joint in profile.finger_joints[side]:
            if joint in followers:
                for field in ("stiffness", "damping"):
                    out.append(Declared("robot", "joints", re.escape(joint), field, 0.0,
                                        "realm/robots/g1.py finger_followers: the mimic follower, undriven "
                                        "(plan configuration finger_mimic)"))
                continue
            for value, field, source in ((dynamics.get("finger_kp"), "stiffness", where),
                                         (finger_kd, "damping", kd_where)):
                if value is not None:
                    out.append(Declared("robot", "joints", re.escape(joint), field, float(value), source))
    return out


def actuator_data(family: str):
    """How a shared robot family's profiles build their actuators from its settings, as robot data
    (``realm/config/robots/<family>/reference.yaml`` ``actuators``); None when the family declares none."""
    from realm.config.io import load_yaml

    path = ROOT / "realm/config/robots" / family / "reference.yaml"
    return (load_yaml(path.read_text()) or {}).get("actuators") if path.is_file() else None


def _profile_actuators(profile, spec: dict) -> list:
    """A shared profile's actuators from its family's actuator data (:func:`actuator_data`): per arm joint and per
    stock finger each field from the profile's gain set or a settings key; a mounted gripper module's fingers are
    declared as not read on the host."""
    from realm.config.io import load_yaml

    source = spec["settings"]
    data = load_yaml((ROOT / source).read_text())
    name = profile.profile["gains"]
    gains = data["gains"][name]

    def value(rule, k=None):
        if "gains" in rule:
            raw, where = gains[rule["gains"]], f"{source} gains.{name}"
        else:
            raw, where = data[rule["settings"]], f"{source} {rule['settings']}"
        return raw[rule["index"] if "index" in rule else k] if isinstance(raw, list) else raw, where

    out = []
    for side in profile.sides:
        for k, joint in enumerate(profile.arm_joints[side]):
            for field, rule in spec["arm"].items():
                v, where = value(rule, k)
                out.append(Declared("robot", "joints", re.escape(joint), field, float(v), where))
        for joint in profile.finger_joints[side]:
            if profile.gripper:
                out.append(Declared("robot", "joints", re.escape(joint), "stiffness", None,
                                    f"{spec['mounted_gripper']} ({profile.gripper.name}; engine settings, "
                                    "not read on the host)"))
                continue
            for field, rule in spec["fingers"].items():
                v, where = value(rule)
                out.append(Declared("robot", "joints", re.escape(joint), field, float(v), where))
    return out


def _shared_robot(spec, family: str) -> list:
    """A shared robot's actuators: from the plan's provenance when it records the dynamics (G1), else from its
    family's actuator data (:func:`actuator_data`); a family with neither is declared as not read on the host."""
    from realm.robots.registry import shared_profiles

    PROFILES = shared_profiles()

    transfer = spec.transfer
    profile = PROFILES[transfer.robot]()
    if ((transfer.provenance or {}).get("dynamics")):
        return _g1_robot(profile, transfer, family)
    spec = actuator_data(profile.family)
    if spec is not None:
        return _profile_actuators(profile, spec)
    return [Declared("robot", "joints", ".*", "stiffness", None,
                     f"realm/robots/{profile.family}.py articulation_cfg (not read on the host)")]


def _primitive_inertia(shape: str, extent, mass: float) -> list:
    "Diagonal inertia (kg m^2) of a solid uniform primitive of ``extent`` (full sizes) in its own axes."
    a, b, c = (float(v) for v in extent)
    if shape == "cube":
        return [mass * (b * b + c * c) / 12, mass * (a * a + c * c) / 12, mass * (a * a + b * b) / 12]
    if shape == "sphere":
        r = 0.5 * min(a, b, c)
        return [0.4 * mass * r * r] * 3
    return []


def _object(obj, family: str, shared: bool, task: str) -> list:
    from realm.assets.shipped import WRAPPER, use_shipped
    from realm.config.shared import MASS_CLIP_KG
    from realm.environments.masses import plan_mass

    entity = f"object:{obj.name}"
    physics = obj.physics or {}
    # every object, fixed scenery included, steps with its class's material on every engine. On a shared twin the
    # surface steps with the table's (``support:table``) and the census names the other scenery
    # ``support:TwinScenery_<n>``, not by plan name: those are not declared here.
    scenery = shared and (obj.role == "surface" or obj.fixed_base and not obj.is_articulated)
    out = [] if scenery else _object_material(obj, entity)
    if obj.role in ("surface", "immutable") or obj.fixed_base and not obj.is_articulated:
        return out
    shipped = family == "physx" and obj.kind == "usd" and bool(WRAPPER.search(obj.usd_path or "")) and use_shipped(family)
    base = plan_mass(obj)
    where = "realm/assets/mass_rule.py via realm/environments/masses.plan_mass"
    if obj.kind == "primitive":
        where = "realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass)"
    if shipped:
        where += " (PhysX spawns the shipped SimReady package: its mass rule input is the package)"
    if base is not None:
        scale = float(physics.get("mass_scale", 1.0))
        clip = float(physics.get("mass_clip_kg", MASS_CLIP_KG))
        mass = min(base * scale, clip) if "mass_scale" in physics else base
        tag = f"; B-HOBJ mass_scale {scale:.4g} clipped at {clip:g} kg" if "mass_scale" in physics else ""
        out.append(Declared(entity, "entity", ".*", "mass_total", mass, where + tag))
        if obj.kind == "primitive":
            inertia = _primitive_inertia(obj.primitive["shape"], obj.bounding_box, mass)
            if inertia:
                out.append(Declared(entity, "bodies", ".*", "inertia_diag", inertia,
                                    "solid uniform primitive of the planned extent and declared mass" + tag))
    out += _collider(obj, family, shipped, task, entity)
    if obj.is_articulated:
        out += _articulation(obj, entity)
        if not shared:
            colliders = _articulated_colliders(obj, entity)
            if colliders and any(d.field == "collider" and d.value is None for d in out):
                out = [d for d in out if not (d.field == "collider" and d.value is None)] + colliders
            bodies = _articulated_bodies(obj, entity)
            if bodies:   # per body: B-HOBJ clips each body, not the sum
                out = [d for d in out if d.field != "mass_total"]
            out += bodies + _articulated_joints(obj, entity)
    return out


#: The material fields every object and support declares (``RigidBodyMaterialCfg`` keyword -> dump field).
MATERIAL_FIELDS = {"static_friction": "static_friction", "dynamic_friction": "dynamic_friction",
                   "restitution": "restitution", "friction_combine_mode": "friction_combine"}


def _material_rows(entity: str, values: dict, where: str) -> list:
    return [Declared(entity, "shapes", ".*", field, values[key], where)
            for key, field in MATERIAL_FIELDS.items() if key in values]


def _object_material(obj, entity) -> list:
    "The object's class material (``realm.assets.contact_material``), the same on every engine."
    from realm.assets.contact_material import material, object_class

    cls, source = object_class(obj)
    return _material_rows(entity, material(cls),
                          f"realm/assets/contact_material.py class {cls} ({source}), bound by realm/sim/objects.py")


def _collider(obj, family, shipped, task, entity) -> list:
    "The collider the snapshot records for this object and engine (approximation after the rules)."
    if obj.kind == "primitive":
        return [Declared(entity, "shapes", ".*", "collider", obj.primitive["shape"], "realm/sim/objects.py primitive_spawner")]
    snapshot = _collider_snapshot()
    key = f"registry/{task}/{obj.name}/{family}"
    row = snapshot.get(key)
    if shipped or row is None:
        why = "shipped package (realm/assets/shipped.py)" if shipped else f"no collider snapshot row {key}"
        return [Declared(entity, "shapes", ".*", "collider", None, why)]
    kinds = sorted(set(row.get("colliders_after") or []))
    return [Declared(entity, "shapes", ".*", "collider", kinds[0] if len(kinds) == 1 else kinds,
                     f"tests/golden/collider_snapshot.json {key} (realm/sim/colliders/ladder.py LADDER)")]


_SNAPSHOT: dict = {}


def _collider_snapshot() -> dict:
    if not _SNAPSHOT:
        _SNAPSHOT.update(json.loads((ROOT / "tests/golden/collider_snapshot.json").read_text())["audit"])
    return _SNAPSHOT


def _articulation(obj, entity) -> list:
    "The planned task joint: stiffness / damping (x B-HOBJ factors) and limits when the plan gives them."
    art, physics = obj.articulation, obj.physics or {}
    where = "task config articulation (plan)"
    out = []
    for field, factor in (("stiffness", "stiffness_scale"), ("damping", "damping_scale")):
        if art.get(field) is not None:
            value = float(art[field]) * float(physics.get(factor, 1.0))
            tag = f"; B-HOBJ {factor} {physics[factor]:.4g}" if factor in physics else ""
            out.append(Declared(entity, "joints", re.escape(art["joint"]), field, value, where + tag))
    for field in ("lower", "upper"):
        if art.get(field) is not None:
            out.append(Declared(entity, "joints", re.escape(art["joint"]), field, float(art[field]), where))
    return out


#: The articulated-object spawn's constants (``realm/sim/objects.py`` ``articulated_object_cfg``), read with ``ast``.
ARTICULATION_CONSTANTS = (("realm/sim/layout.py", "DEFAULT_JOINT_DAMPING"), ("realm/sim/layout.py", "LOCK_STIFFNESS"),
                          ("realm/sim/layout.py", "LOCK_DAMPING"), ("realm/sim/object_rules.py",
                                                                    "DEFAULT_TASK_JOINT_EFFORT"))
#: Authored PhysX joint attributes the DROID spawn leaves in effect on the task joint (its ``ImplicitActuatorCfg``
#: sets stiffness, damping and effort only): attribute -> dump field.
ASSET_JOINT_FIELDS = {"physxJoint:maxJointVelocity": "velocity_limit", "physxJoint:jointFriction": "friction",
                      "physxJoint:armature": "armature"}
#: B-HOBJ factor of each asset joint field (``realm.sim.hidden_physics.JOINT_FACTORS``; armature is not scaled).
ASSET_JOINT_FACTORS = {"velocity_limit": "max_velocity_scale", "friction": "friction_scale"}


def _constants() -> dict:
    return {name: source_constant(path, name) for path, name in ARTICULATION_CONSTANTS}


def _expanded(usd_path: str) -> str:
    from realm.assets.catalog import expand_path

    return expand_path(usd_path)


_ASSET_JOINTS: dict = {}


def asset_joint_facts(usd_path: str):
    """joint name -> {field: authored value in engine units} of the articulated asset at ``usd_path``
    (:data:`ASSET_JOINT_FIELDS`, revolute velocities in rad/s), read with pxr; None when pxr is not importable on
    this host (the fields are then declared None: ``uv run --with usd-core`` declares them)."""
    if usd_path in _ASSET_JOINTS:
        return _ASSET_JOINTS[usd_path]
    try:
        from pxr import Usd, UsdPhysics
    except ImportError:
        return None
    stage = Usd.Stage.Open(_expanded(usd_path))
    facts = {}
    for prim in stage.Traverse():
        revolute = prim.IsA(UsdPhysics.RevoluteJoint)
        if not (revolute or prim.IsA(UsdPhysics.PrismaticJoint)):
            continue
        row = {}
        for attribute, field in ASSET_JOINT_FIELDS.items():
            a = prim.GetAttribute(attribute)
            if a and a.HasAuthoredValue() and a.Get() is not None:
                value = float(a.Get())
                row[field] = math.radians(value) if revolute and field == "velocity_limit" else value
        facts[prim.GetName()] = row
    _ASSET_JOINTS[usd_path] = facts
    return facts


_ASSET_COLLIDERS: dict = {}


def asset_collider_facts(usd_path: str):
    """body name -> sorted approximations of its enabled colliders in the articulated asset at ``usd_path`` (the
    articulated spawn keeps them: ``realm.sim.colliders.author.apply_collider_rules`` legacy branch); None without
    pxr."""
    if usd_path in _ASSET_COLLIDERS:
        return _ASSET_COLLIDERS[usd_path]
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError:
        return None
    stage = Usd.Stage.Open(_expanded(usd_path))
    facts: dict = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() \
                is False:
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            continue
        # a mesh's approximation (also when authored on a non-mesh prim, as the cabinet's base_link Xform: whether
        # the engine builds a shape there is what the dump shows), else the gprim type (``cube``)
        approximation = prim.GetAttribute("physics:approximation")
        kind = approximation.Get() if approximation and approximation.HasAuthoredValue() or prim.IsA(UsdGeom.Mesh) \
            else prim.GetTypeName().lower()
        facts.setdefault(body.GetName(), set()).add(str(kind or "none"))
    _ASSET_COLLIDERS[usd_path] = {b: sorted(k) for b, k in facts.items()}
    return _ASSET_COLLIDERS[usd_path]


def _articulated_colliders(obj, entity):
    """Per body of a DROID articulated object, its asset's enabled collider approximations; None without pxr or a
    stored snapshot decision (the ``.*`` row then stands)."""
    facts = asset_collider_facts(obj.usd_path)
    if not facts:
        return None
    where = f"asset authored {obj.usd_path} (articulated: collider rules skipped, realm/sim/colliders/author.py)"
    return [Declared(entity, "shapes", f".*/{re.escape(body)}(/.*)?", "collider", kinds[0] if len(kinds) == 1 else kinds,
                     where) for body, kinds in sorted(facts.items())]


def _articulated_joints(obj, entity) -> list:
    """The DROID articulated spawn's joints beyond the plan's gains: the task joint's effort (the plan's
    ``max_effort``, else ``DEFAULT_TASK_JOINT_EFFORT``) and its default damping, x B-HOBJ factors; the asset's
    authored velocity cap, friction and armature it leaves in effect (velocity and friction x B-HOBJ); every other
    joint locked at ``LOCK_STIFFNESS`` / ``LOCK_DAMPING``."""
    art, physics = obj.articulation, obj.physics or {}
    joint = str(art["joint"])
    name = re.escape(joint)
    constants = _constants()
    where = "realm/sim/objects.py articulated_object_cfg"

    def tag(factor):
        return f"; B-HOBJ {factor} {physics[factor]:.4g}" if factor in physics else ""

    out = []
    effort, effort_where = (float(art["max_effort"]), "task config articulation (plan) max_effort") \
        if art.get("max_effort") else (float(constants["DEFAULT_TASK_JOINT_EFFORT"][0]),
                                       f"{constants['DEFAULT_TASK_JOINT_EFFORT'][1]} DEFAULT_TASK_JOINT_EFFORT")
    out.append(Declared(entity, "joints", name, "effort_limit",
                        effort * float(physics.get("max_effort_scale", 1.0)),
                        f"{effort_where} via {where}" + tag("max_effort_scale")))
    if art.get("damping") is None:
        value, at = constants["DEFAULT_JOINT_DAMPING"]
        out.append(Declared(entity, "joints", name, "damping", float(value) * float(physics.get("damping_scale", 1.0)),
                            f"{at} DEFAULT_JOINT_DAMPING via {where}" + tag("damping_scale")))
    facts = asset_joint_facts(obj.usd_path)
    asset_where = f"asset authored {obj.usd_path} (left in effect by {where})"
    if facts is None:
        out += [Declared(entity, "joints", name, field, None, asset_where + "; pxr not importable on this host")
                for field in ASSET_JOINT_FIELDS.values()]
    else:
        for field in ASSET_JOINT_FIELDS.values():
            value = facts.get(joint, {}).get(field)
            factor = ASSET_JOINT_FACTORS.get(field)
            if value is not None and factor:
                value *= float(physics.get(factor, 1.0))
            out.append(Declared(entity, "joints", name, field, value,
                                asset_where + (tag(factor) if factor else "") if value is not None else
                                f"not authored on {joint} in {obj.usd_path}: the engine's default"))
        for other in sorted(set(facts) - {joint}):
            for field, key in (("stiffness", "LOCK_STIFFNESS"), ("damping", "LOCK_DAMPING")):
                value, at = constants[key]
                out.append(Declared(entity, "joints", re.escape(other), field, float(value),
                                    f"{at} {key} via {where} (locked joint)"))
    return out


def articulated_body_mass(body: dict, hints=(), volume_scale: float = 1.0) -> dict:
    """``mass_kg`` and ``decision`` of one link of an articulated object (``plan_masses.yaml`` facts), as the spawn
    sets it on both engines (``realm.sim.objects.normalizer_spawner``, ``apply_mass_rule`` ``unauthored_only``): its
    authored mass, else the mass rule's material-class estimate (``mass_rule.decide_articulated_body``; the cabinet's
    drawers: wood over their enabled box colliders, 0.3216 kg each)."""
    from realm.assets.mass_rule import decide_articulated_body

    d = decide_articulated_body(body, tuple(hints), volume_scale)
    if d is None:
        return dict(mass_kg=None, decision="no authored mass, no stored volume")
    if d.get("authored_kg") is not None:
        return dict(mass_kg=float(d["mass_kg"]), decision="authored (articulated)")
    classes = ", ".join(f"{g['class']} {g['density']:g} kg/m^3" for g in d.get("groups") or []) or d["decision"]
    return dict(mass_kg=float(d["mass_kg"]), decision=f"mass rule (articulated, no authored mass): {classes}")


def _articulated_bodies(obj, entity) -> list:
    """Per link of an articulated object (``realm/config/objects/plan_masses.yaml``): its authored mass, else the
    mass rule (:func:`articulated_body_mass`, the planner's ``masses.articulated_mass``), x B-HOBJ ``mass_scale``
    clipped per body at ``mass_clip_kg`` (``realm.sim.hidden_physics.scaled_mass_properties``)."""
    from realm.assets.mass_rule import object_hint
    from realm.config.shared import MASS_CLIP_KG
    from realm.environments.masses import _catalog, load_masses, mass_key

    entry = load_masses().get(mass_key(obj) or "")
    physics = obj.physics or {}
    sx, sy, sz = (float(v) for v in obj.scale)
    hints = object_hint(obj, _catalog() if obj.kind == "simready" else None)
    out = []
    for body in (entry or {}).get("bodies") or []:
        decided = articulated_body_mass(body, hints, sx * sy * sz)
        if decided["mass_kg"] is None:
            continue
        mass, where = float(decided["mass_kg"]), f"realm/config/objects/plan_masses.yaml {mass_key(obj)}: {decided['decision']}"
        if "mass_scale" in physics:
            clip = float(physics.get("mass_clip_kg", MASS_CLIP_KG))
            mass = min(mass * float(physics["mass_scale"]), clip)
            where += f"; B-HOBJ mass_scale {physics['mass_scale']:.4g} clipped at {clip:g} kg per body"
        out.append(Declared(entity, "bodies", ".*" + re.escape(str(body["body"])), "mass", mass, where))
    return out


def _support(spec) -> list:
    """A transferred twin's support (``support:table``): the shared table's material, ``TABLE_MATERIAL_PAD_COMBINE``
    when ``pad_combine`` > 0; the twin's surface takes the table's place and is bound that material at build time
    (``realm/sim/shared_twins.py`` ``configure_scenery``)."""
    materials = declared_materials()
    pad = float((spec.transfer.configuration or {}).get("pad_combine") or 0.0)
    name = "TABLE_MATERIAL_PAD_COMBINE" if pad > 0 else "TABLE_MATERIAL"
    values, where = materials[name]
    where += " (on a twin's surface, bound by realm/sim/shared_twins.py configure_scenery)"
    return _material_rows("support:table", values, f"{where} {name}")


def declared_cell(plan: dict, preset: str = "physx") -> list:
    """Every field REALM declares for this plan's cell (env 0) on ``preset``: scene, robot, support, objects."""
    from realm.environments.spec import ScenePlan
    from realm.sim.presets import resolve_preset

    spec = ScenePlan.from_dict(plan).env_specs[0]
    family = resolve_preset(preset).physics_family
    shared = spec.transfer is not None
    if shared:
        from realm.robots.registry import shared_profiles

        PROFILES = shared_profiles()

        hz = float(PROFILES[spec.transfer.robot]().physics_hz)
    out = _scene(preset, hz if shared else None)
    out += _shared_robot(spec, family) + _support(spec) if shared else _droid_robot(spec, family)
    for obj in spec.objects:
        out += _object(obj, family, shared, spec.task)
    return out


# --------------------------------------------------------------------------------------------------------------
# the comparison rule
# --------------------------------------------------------------------------------------------------------------
def colliding(shape: dict) -> bool:
    """A shape record takes part in contacts: not ``collision_enabled`` false (PhysX: a
    ``physics:collisionEnabled false`` prim's shape, which the view lists) and, on Newton, ``flags`` with
    ``ShapeFlags.COLLIDE_SHAPES`` (= 2; visual-only and disabled prims are built without it)."""
    return shape.get("collision_enabled") is not False and (shape.get("flags") is None or bool(shape["flags"] & 2))


def records(dump: dict) -> list:
    """Flatten a dump: (entity, section, name, field, value) per reported value; ``entity`` rows sum body masses."""
    if dump.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} dump: format {dump.get('format')!r}")
    out = [("scene", "scene", "scene", key, value) for key, value in (dump.get("scene") or {}).items()
           if not isinstance(value, dict)]
    totals: dict = {}
    for section in SECTIONS[1:]:
        for rec in dump.get(section) or []:
            if rec.get("env", 0) != 0:
                continue
            if section == "shapes" and not colliding(rec):
                continue     # steps no contact: never compared (delivery_census.pair_view_slots)
            for key, value in rec.items():
                if key not in ("entity", "name", "env", "body"):
                    out.append((rec["entity"], section, rec["name"], key, value))
            if section == "bodies" and "mass" in rec:
                totals[rec["entity"]] = totals.get(rec["entity"], 0.0) + float(rec["mass"])
    out += [(entity, "entity", entity, "mass_total", total) for entity, total in totals.items()]
    return out


def equal(field: str, declared, engine) -> bool:
    """Declared and engine values equal within :data:`TOLERANCE` (vectors elementwise; strings exactly; a Newton
    collider's ``GeoType`` name against the declared approximations it stands for, :data:`NEWTON_COLLIDERS`)."""
    if field == "collider" and isinstance(engine, str) and engine in NEWTON_COLLIDERS:
        kinds = {declared} if isinstance(declared, str) else set(declared or ())
        return bool(kinds & NEWTON_COLLIDERS[engine])
    if field.endswith("_combine") and isinstance(engine, str):
        return str(declared) == engine.split(" ", 1)[0]     # Newton: "max (MuJoCo geom pair)"
    if isinstance(declared, (str, bool)) or isinstance(engine, (str, bool)) or isinstance(declared, list) and \
            declared and isinstance(declared[0], str):
        return declared == engine
    rtol, atol = TOLERANCE.get(field, DEFAULT_TOLERANCE)
    d, e = np.asarray(declared, float), np.asarray(engine, float)
    return d.shape == e.shape and bool(np.all(np.abs(d - e) <= np.maximum(atol, rtol * np.abs(d))))


def ratio(declared, engine):
    "engine / declared (elementwise for vectors); None when not numeric or declared is zero."
    try:
        d, e = np.asarray(declared, float), np.asarray(engine, float)
    except (TypeError, ValueError):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(d != 0, e / np.where(d != 0, d, 1), np.nan)
    r = r.tolist()
    if isinstance(r, float):
        return None if math.isnan(r) else r
    return r


def _matches(declared: Declared, rows):
    pattern = re.compile(declared.name)
    return [r for r in rows if r[0] == declared.entity and r[1] == declared.section and r[3] == declared.field
            and pattern.fullmatch(str(r[2]))]


def compare(declared: list, dump: dict) -> dict:
    """``rows``: every difference (``mismatch``, ``not_reported``, ``undeclared``, ``authored_not_in_effect``,
    ``authored_not_reported``); ``counts``: per (status, field)."""
    flat = records(dump)
    preset = (dump.get("cell") or {}).get("preset")
    rows = []
    for d in declared:
        found = _matches(d, flat)
        if not found and d.value is not None:
            rows.append(dict(status="not_reported", entity=d.entity, name=d.name, field=d.field, declared=d.value,
                             engine=None, ratio=None, where=d.where))
        for entity, _, name, field, value in found:
            if d.value is None:
                rows.append(dict(status="undeclared", entity=entity, name=name, field=field, declared=None,
                                 engine=value, ratio=None, where=d.where))
            elif not equal(field, d.value, value):
                status, where = "mismatch", d.where
                if field == "mass_total" and preset == "physx" and _within(d.value, value, PHYSX_MASS_TOTAL_EXPLAINED):
                    status, where = "explained", f"{EXPLAINED_MASS_WHY}; {d.where}"
                rows.append(dict(status=status, entity=entity, name=name, field=field, declared=d.value,
                                 engine=value, ratio=ratio(d.value, value), where=where))
    rows += link_totals(declared, flat)
    for a in dump.get("authored") or []:
        section, field = a["maps_to"]
        probe = Declared(a["entity"], section, a.get("name", ".*"), field, a["value"], a["path"])
        found = _matches(probe, flat)
        base = dict(entity=a["entity"], field=field, declared=a["value"],
                    where=f"authored {a['path']} {a['attribute']}")
        if not found:
            rows.append(dict(base, status="authored_not_reported", name=probe.name, engine=None, ratio=None))
        for entity, _, name, _, value in found:
            if not equal(field, a["value"], value):
                rows.append(dict(base, status="authored_not_in_effect", name=name, engine=value,
                                 ratio=ratio(a["value"], value)))
    counts: dict = {}
    for row in rows:
        key = f"{row['status']}:{row['field']}"
        counts[key] = counts.get(key, 0) + 1
    return dict(rows=rows, counts=counts, support_failures=support_failures(rows))


def _within(declared, engine, rel: float) -> bool:
    try:
        return abs(float(engine) - float(declared)) <= rel * abs(float(declared))
    except (TypeError, ValueError):
        return False


def link_totals(declared: list, flat: list) -> list:
    """The ``mass_total`` an articulated object declares per link (``_articulated_bodies``: B-HOBJ clips each link,
    so the object's total is the sum of its declared links, not one value): per entity with declared ``bodies``
    ``mass`` rows and no declared ``mass_total``, the sum of those against the engine's masses of the same bodies
    (each engine body counted once; a fixed base the object does not declare is left out). A ``mismatch`` row
    with field ``mass_total``; nothing when they agree."""
    by_entity: dict = {}
    totals = {d.entity for d in declared if d.field == "mass_total"}
    for d in declared:
        if d.section == "bodies" and d.field == "mass" and d.value is not None and d.entity not in totals:
            by_entity.setdefault(d.entity, []).append(d)
    rows = []
    for entity, links in by_entity.items():
        engine, seen = 0.0, set()
        for d in links:
            for e, _, name, _, value in _matches(d, flat):
                if name not in seen:
                    seen.add(name)
                    engine += float(value)
        if not seen:
            continue
        want = sum(float(d.value) for d in links)
        if not equal("mass_total", want, engine):
            rows.append(dict(status="mismatch", entity=entity, name=entity, field="mass_total", declared=want,
                             engine=engine, ratio=ratio(want, engine),
                             where=f"the sum of the {len(links)} declared links (articulated: per-link masses)"))
    return rows


def support_failures(rows: list) -> list:
    """The rows by which a support surface does not step with its REALM-declared material (rule: every support has
    one, delivered): a mismatch or a missing report of a declared ``support:`` material field."""
    return [r for r in rows if r["entity"].startswith("support:") and r["status"] in ("mismatch", "not_reported")
            and r["field"] in SUPPORT_FIELDS]


def example_names(pattern: str) -> list:
    """Concrete record names a ``Declared.name`` regex stands for: ``[a-b]`` ranges expanded, ``.*`` read as ``x``
    (``.*`` alone: ``body``), optional ``(...)?`` groups left out, escapes dropped; only the ones the pattern
    matches."""
    if pattern == ".*":
        return ["body"]
    names = [""]
    for token in re.findall(r"\[[^\]]+\]|\.\*|\\.|.", re.sub(r"\([^()]*\)\?", "", pattern)):  # optional groups: absent
        if token.startswith("[") and "-" in token:
            lo, hi = token[1], token[-2]
            options = [chr(c) for c in range(ord(lo), ord(hi) + 1)]
        elif token == ".*":
            options = ["x"]
        else:
            options = [token[-1]]
        names = [n + o for n in names for o in options]
    return [n for n in names if re.fullmatch(pattern, n)] or ["body"]


def dummy_dump(declared: list, cell: Optional[dict] = None) -> dict:
    """A dump that delivers every declared value (one record per declared field; names are the regex itself when
    it is a plain name). The shape the GPU census must write; tests plant defects into it."""
    dump = dict(format=FORMAT, cell=cell or {}, scene={}, actors=[], bodies=[], shapes=[], joints=[], authored=[])
    for d in declared:
        if d.value is None:
            continue
        if d.section == "scene":
            dump["scene"][d.field] = d.value
            continue
        if d.section == "entity":           # mass_total: one body carrying all of it
            d = Declared(d.entity, "bodies", "body", "mass", d.value, d.where)
        names = example_names(d.name)
        section = dump[d.section]
        for name in names:
            rec = next((r for r in section if r["entity"] == d.entity and r["name"] == name), None)
            if rec is None:
                rec = dict(entity=d.entity, name=name, env=0)
                section.append(rec)
            rec[d.field] = d.value
    return dump


# --------------------------------------------------------------------------------------------------------------
# the committed reference (R2.1): the declared side of a set of cells, read back instead of recomputed
# --------------------------------------------------------------------------------------------------------------
REFERENCE_FORMAT = "realm-delivery-declared/1"
#: R2.1's cells: DROID x the ten twins x {Default, B-HOBJ} x both presets at the release seed.
RELEASE_KINDS = ("Default", "B-HOBJ")
RELEASE_PRESETS = ("physx", "newton")


def cell_key(robot: str, task: str, kind: str, seed: int, preset: str) -> str:
    return f"{robot}/{task}/{kind}/seed_{int(seed)}/{preset}"


def _common(entity: str) -> bool:
    "Rows that do not depend on the task: the scene, the robot and the ground plane."
    return entity in ("scene", "robot") or entity == "support:defaultGroundPlane"


def reference(cells, plan_of=None) -> dict:
    """The declared side of every ``(robot, task, kind, seed, preset)`` in ``cells``, with each cell's plan hash.
    Rows are ``[entity, section, name, field, value, where index]`` into ``where``; the scene, robot and ground
    rows, the same for every cell of a robot and preset, are kept once under ``common/<robot>/<preset>``."""
    if plan_of is None:
        from tooling.physics.twin_matrix import plan_cell

        def plan_of(robot, task, kind, seed):
            return plan_cell(robot, task, kind, seed)

    where, index, common, out = [], {}, {}, {}

    def row(d):
        if d.where not in index:
            index[d.where] = len(where)
            where.append(d.where)
        return [d.entity, d.section, d.name, d.field, d.value, index[d.where]]

    for robot, task, kind, seed, preset in cells:
        plan = plan_of(robot, task, kind, seed)
        declared = declared_cell(plan["plan"], preset)
        shared = [row(d) for d in declared if _common(d.entity)]
        key = f"{robot}/{preset}"
        if common.setdefault(key, shared) != shared:
            raise ValueError(f"{cell_key(robot, task, kind, seed, preset)}: its scene / robot rows differ from the "
                             f"other {key} cells")
        out[cell_key(robot, task, kind, seed, preset)] = dict(
            plan_sha256=plan.get("plan_sha256"), declared=[row(d) for d in declared if not _common(d.entity)])
    return dict(format=REFERENCE_FORMAT, where=where, common=common, cells=out)


def release_cells(seed=None, tasks=None) -> list:
    "R2.1's cells: DROID x ``tasks`` (default the ten twins) x :data:`RELEASE_KINDS` x :data:`RELEASE_PRESETS`."
    from realm.config.shared import DEFAULT_SEED
    from tooling.common import TWIN_TASKS

    seed = DEFAULT_SEED if seed is None else seed
    return [("DROID", t, k, seed, p) for t in (tasks or TWIN_TASKS) for k in RELEASE_KINDS for p in RELEASE_PRESETS]


def repin_plans(path: Path, plan_of=None) -> int:
    """Rewrite only the ``plan_sha256`` of every cell of the reference at ``path`` from this checkout's plans (the
    declared rows kept as committed: they need pxr to rebuild); the number of cells whose hash changed. The DROID
    cut runs it: its plans record the release version."""
    if plan_of is None:
        from tooling.physics.twin_matrix import plan_cell

        def plan_of(robot, task, kind, seed):
            return plan_cell(robot, task, kind, seed)

    ref = json.loads(Path(path).read_text())
    changed = 0
    for key, cell in ref["cells"].items():
        robot, task, kind, seed, _ = key.split("/")
        digest = plan_of(robot, task, kind, int(seed.removeprefix("seed_"))).get("plan_sha256")
        changed += digest != cell["plan_sha256"]
        cell["plan_sha256"] = digest
    write_reference(ref, path)
    return changed


def reference_rows(ref: dict, key: str) -> list:
    "``[entity, section, name, field, value, where]`` of one reference cell, the common rows first."
    robot, preset = key.split("/")[0], key.split("/")[-1]
    rows = ref["common"][f"{robot}/{preset}"] + ref["cells"][key]["declared"]
    return [r[:5] + [ref["where"][r[5]]] for r in rows]


def reference_declared(ref: dict, cell: dict) -> list:
    """The committed declared side of a dump's ``cell`` (KeyError when the reference does not hold that cell)."""
    if ref.get("format") != REFERENCE_FORMAT:
        raise ValueError(f"not a {REFERENCE_FORMAT} reference: format {ref.get('format')!r}")
    key = cell_key(cell["robot"], cell["task"], cell["kind"], cell["seed"], cell["preset"])
    return [Declared(*row) for row in reference_rows(ref, key)]


def write_reference(ref: dict, path: Path) -> None:
    "One JSON line per row (diffable)."
    def block(rows, indent):
        return [f"{indent}{json.dumps(r)}" + ("," if j < len(rows) - 1 else "") for j, r in enumerate(rows)]

    lines = ["{", f' "format": {json.dumps(ref["format"])},', ' "where": ['] + block(ref["where"], "  ") + [" ],",
             ' "common": {']
    for i, key in enumerate(sorted(ref["common"])):
        lines += [f"  {json.dumps(key)}: ["] + block(ref["common"][key], "   ") + \
                 ["  ]" + ("," if i < len(ref["common"]) - 1 else "")]
    lines.append(" },")
    lines.append(' "cells": {')
    keys = sorted(ref["cells"])
    for i, key in enumerate(keys):
        cell = ref["cells"][key]
        lines.append(f'  {json.dumps(key)}: {{"plan_sha256": {json.dumps(cell["plan_sha256"])}, "declared": [')
        lines += block(cell["declared"], "   ")
        lines.append("  ]}" + ("," if i < len(keys) - 1 else ""))
    lines += [" }", "}"]
    Path(path).write_text("\n".join(lines) + "\n")


def reference_page(ref: dict, command: str) -> str:
    """The R2.1 declared tables as markdown: the robot and scene rows once per preset (they do not depend on the
    task), then per task one table of its object and support rows, Default and B-HOBJ side by side per preset."""
    cells = ref["cells"]
    keys = sorted(cells)
    seed = keys[0].split("/")[3]
    tasks = list(dict.fromkeys(k.split("/")[1] for k in sorted(keys, key=lambda k: TASK_ORDER(k.split("/")[1]))))
    out = ["# R2.1 delivery census, declared side (reference)", "",
           "Generated; do not edit. The reference the GPU dump is compared against "
           "(`tooling/physics/delivery_compare.py`, JSON `tests/golden/r15_delivery_declared.json`; tests "
           "`tests/test_delivery_reference.py`).", "", "```sh", command, "```", "",
           f"{len(cells)} cells (DROID x {len(tasks)} twins x {' / '.join(RELEASE_KINDS)} x "
           f"{' / '.join(RELEASE_PRESETS)}, {seed.replace('_', ' ')}). Values are what REALM declares, in engine units "
           "(kg, m, rad, s, N, N m); `-`: REALM declares nothing, the engine's default applies and the comparison "
           "lists the engine's value as `undeclared`. `where` names the declaration.", ""]

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.6g}"
        if isinstance(v, list):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        return "-" if v is None else str(v)

    def table(columns, header):
        values, wheres, order = {}, {}, []
        for col, rows in enumerate(columns):
            for entity, section, name, field, value, where in rows:
                k = (entity, name, field)
                if k not in values:
                    values[k], wheres[k] = [None] * len(columns), set()
                    order.append(k)
                values[k][col] = value
                wheres[k].add(re.sub(r"; B-HOBJ .*", "", where) + (" (x B-HOBJ)" if "; B-HOBJ " in where else ""))
        lines = ["| entity | record | field | " + " | ".join(header) + " | where |",
                 "|---|---|---|" + "---|" * len(header) + "---|"]
        for k in order:
            bases = {w.replace(" (x B-HOBJ)", "") for w in wheres[k]}
            hobj = " (x B-HOBJ)" if any(w.endswith(" (x B-HOBJ)") for w in wheres[k]) else ""
            lines.append(f"| {k[0]} | `{k[1]}` | {k[2]} | " + " | ".join(fmt(v) for v in values[k]) + " | "
                         + "; ".join(sorted(bases)).replace("|", "\\|") + hobj + " |")
        return lines

    for preset in RELEASE_PRESETS:
        rows = [r[:5] + [ref["where"][r[5]]] for r in ref["common"][f"DROID/{preset}"]]
        out += [f"## Robot, scene and ground, {preset} (every task and kind)", ""] + table([rows], [preset]) + [""]
    header = [f"{p} {k}" for p in RELEASE_PRESETS for k in RELEASE_KINDS]
    for task in tasks:
        columns = []
        for preset in RELEASE_PRESETS:
            for kind in RELEASE_KINDS:
                key = f"DROID/{task}/{kind}/{seed}/{preset}"
                columns.append([r[:5] + [ref["where"][r[5]]] for r in cells[key]["declared"]] if key in cells else [])
        hashes = ", ".join(f"{k} `{(cells[f'DROID/{task}/{k}/{seed}/physx']['plan_sha256'] or '')[:12]}`"
                           for k in RELEASE_KINDS if f"DROID/{task}/{k}/{seed}/physx" in cells)
        out += [f"## {task}", "", f"Plan hashes: {hashes}.", ""] + table(columns, header) + [""]
    return "\n".join(out)


def TASK_ORDER(task: str) -> int:
    from tooling.common import TWIN_TASKS

    return TWIN_TASKS.index(task) if task in TWIN_TASKS else len(TWIN_TASKS)


def markdown(result: dict) -> str:
    lines = ["| status | entity | record | field | declared | engine | ratio | where declared |",
             "|---|---|---|---|---|---|---|---|"]
    for r in result["rows"]:
        lines.append(f"| {r['status']} | {r['entity']} | {r['name']} | {r['field']} | {r['declared']} | {r['engine']} "
                     f"| {r['ratio']} | {r['where']} |")
    lines += ["", "| status:field | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(result["counts"].items())]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    dec = sub.add_parser("declared", help="print the declared side of one cell as JSON")
    for name in ("--robot", "--task", "--kind"):
        dec.add_argument(name, required=True)
    from realm.config.shared import DEFAULT_SEED

    dec.add_argument("--seed", type=int, default=DEFAULT_SEED)
    dec.add_argument("--preset", default="physx")
    cmp_ = sub.add_parser("compare", help="compare a dump with its cell's declared side")
    cmp_.add_argument("--dump", type=Path, required=True)
    cmp_.add_argument("--reference", type=Path, help="the committed declared side (R2.1) instead of this checkout's")
    ref = sub.add_parser("reference", help="write R2.1's declared reference: DROID x ten twins x {Default, B-HOBJ} x "
                                           "both presets (run with usd-core for the asset-authored joint fields)")
    ref.add_argument("--json", type=Path, required=True)
    ref.add_argument("--page", type=Path)
    ref.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ref.add_argument("--check", action="store_true", help="fail when the file differs from a fresh build")
    pin = sub.add_parser("repin", help="rewrite only the reference's plan hashes from this checkout's plans (no pxr)")
    pin.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "repin":
        print(f"{args.json}: {repin_plans(args.json)} plan hashes rewritten")
        return
    from tooling.physics.twin_matrix import plan_cell

    if args.command == "declared":
        row = plan_cell(args.robot, args.task, args.kind, args.seed)
        print(json.dumps([asdict(d) for d in declared_cell(row["plan"], args.preset)], indent=1))
        return
    if args.command == "reference":
        built = reference(release_cells(args.seed))
        if args.check:
            if json.loads(args.json.read_text()) != json.loads(json.dumps(built)):
                raise SystemExit(f"FAIL: {args.json} differs from the declared side of this checkout")
            print(f"{args.json}: {len(built['cells'])} cells equal")
            return
        write_reference(built, args.json)
        if args.page:
            command = (f"uv run --locked --with usd-core==26.11 python -m tooling.physics.delivery_compare reference "
                       f"--json {args.json} --page {args.page}")
            args.page.write_text(reference_page(built, command))
        print(f"{args.json}: {len(built['cells'])} cells")
        return
    dump = json.loads(args.dump.read_text())
    cell = dump["cell"]
    if args.reference:
        declared = reference_declared(json.loads(args.reference.read_text()), cell)
    else:
        declared = declared_cell(plan_cell(cell["robot"], cell["task"], cell["kind"], cell["seed"])["plan"],
                                 cell["preset"])
    result = compare(declared, dump)
    print(markdown(result))
    if result["support_failures"]:
        raise SystemExit(f"FAIL: {len(result['support_failures'])} support material rows: the support does not step "
                         "with its declared material")


if __name__ == "__main__":
    main()
