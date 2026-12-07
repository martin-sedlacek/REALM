"""P8.1.1 delivery census (GPU): ask the engine what it steps with, for twin cells. Measurement only.

    ./scripts/run_apptainer.sh python -u tooling/physics/delivery_census.py --robot DROID \
        --task rotate_mug,push_switch --kind Default,B-HOBJ --seed 0 --sim_preset physx --num_envs 2 --out /logs/dumps
    uv run python -m tooling.physics.delivery_summary <out root>      # host: every dump against its declared side

Writes ``realm-delivery-dump/1`` (format: ``tooling/physics/delivery_compare.py``) per phase: ``built`` (after the
scene build, before any reset) and ``reset2`` (after reset, warm-up / hold steps, reset). Env 0 is dumped; the
plan has ``--num_envs`` envs (env 0 equals ``twin_matrix.plan_cell``'s one-env plan: checked and recorded). The
shared engine's twin transfer takes one env per wave: ``--num_envs 1`` for G1D and the YAM family.
``--plant`` (PhysX DROID only) plants P8.1.5's three defects so the comparison can be shown to catch them.

PhysX: one rigid-body tensor view over every enabled rigid body under env 0 (masses, inertias, COM pose = centre and
principal axes, per-shape material and contact / rest offsets), the articulation views' DOF getters, the stage's
static colliders and physics-material bindings (PhysX reads statics from USD), the physics scene prim.
Newton: the model arrays (``body_*``, ``shape_*``, ``joint_*``) and the MuJoCo-Warp model the solver steps
(``body_mass``, ``body_inertia``, ``geom_friction``, ``dof_*``, ``jnt_range``, actuator gains, ``opt``).
Every value is read; nothing is set. Errors per section are recorded in ``errors`` and printed.
"""
from __future__ import annotations

from realm.sim import newton_access
import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from tooling.common import add_launcher_args, twin_background, twin_config  # noqa: E402
from tooling.physics.delivery_compare import FORMAT  # noqa: E402
from tooling.physics.twin_engines import ENV0, under  # noqa: E402

ERRORS: list = []
#: PhysX joint friction getters, first that exists wins. ``get_dof_friction_coefficients`` reads 0 on PhysX 5
#: (Isaac Lab's own table shows G1D's 0.026-0.447 delivered): a dump records which one it read
#: (``joints[].friction_source``) so a summary can drop values read the wrong way.
PHYSX_FRICTION_GETTERS = ("get_dof_friction_properties", "get_dof_friction_coefficients")


def _np(x):
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return None if not np.isfinite(v) else v


def guard(section):
    def wrap(fn):
        def inner(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as exc:  # noqa: BLE001 - a census records what it cannot read
                ERRORS.append(f"{section}: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                return None
        return inner
    return wrap


# ----------------------------------------------------------------------------------------------------------------
# entities
# ----------------------------------------------------------------------------------------------------------------
class Entities:
    """Prim path -> entity name: ``robot``, ``object:<plan name>``, ``support:<name>``."""

    def __init__(self, object_prims: dict, env_root=ENV0):
        self.env_root = env_root
        self.objects = sorted(((p, n) for n, p in object_prims.items()), key=lambda t: -len(t[0]))

    def __call__(self, path):
        if under(path, f"{self.env_root}/Robot"):
            return "robot"
        for prefix, name in self.objects:
            if under(path, prefix):
                return f"object:{name}"
        if under(path, self.env_root):
            top = path[len(self.env_root) + 1:].split("/")[0]
        else:
            top = path.strip("/").split("/")[1] if path.count("/") >= 2 else path.strip("/")
        if top == "BimanTable":
            return "support:table"
        return f"support:{top}"


# ----------------------------------------------------------------------------------------------------------------
# USD (authored side; PhysX statics)
# ----------------------------------------------------------------------------------------------------------------
MATERIAL_ATTRS = dict(static_friction="physics:staticFriction", dynamic_friction="physics:dynamicFriction",
                      restitution="physics:restitution", friction_combine="physxMaterial:frictionCombineMode",
                      restitution_combine="physxMaterial:restitutionCombineMode", density="physics:density")


def _attr(prim, name):
    a = prim.GetAttribute(name)
    if not a or not a.HasAuthoredValue():
        return None
    v = a.Get()
    return v if isinstance(v, (bool, int, float, str)) or v is None else str(v)


def physics_material(prim):
    """(material path, {field: value}) bound to ``prim`` for physics (purpose ``physics`` first, then all),
    walking up the hierarchy as UsdShade does."""
    from pxr import UsdShade

    p = prim
    while p and p.IsValid() and str(p.GetPath()) != "/":
        api = UsdShade.MaterialBindingAPI(p)
        for purpose in ("physics", ""):
            try:
                rel = api.GetDirectBindingRel(purpose) if purpose else api.GetDirectBindingRel()
            except Exception:  # noqa: BLE001
                rel = None
            targets = rel.GetTargets() if rel else []
            if targets:
                mat = prim.GetStage().GetPrimAtPath(targets[0])
                if mat and mat.IsValid():
                    vals = {k: _attr(mat, a) for k, a in MATERIAL_ATTRS.items()}
                    if any(v is not None for k, v in vals.items() if k != "density"):
                        return str(mat.GetPath()), vals
        p = p.GetParent()
    return None, {}


def default_material(stage):
    "The physics scene's default material (Isaac Lab binds one to the scene prim)."
    from pxr import UsdPhysics

    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            path, vals = physics_material(prim)
            return str(prim.GetPath()), path, vals
    return None, None, {}


def collision_prims(stage, roots, include_disabled=False):
    """Every enabled collider prim (geometry level) under ``roots``, with its approximation and vertex count;
    ``include_disabled``: the ``physics:collisionEnabled false`` ones too (``collision_enabled`` False), which the
    engines still build as shapes (:func:`pair_view_slots`)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    out, seen = [], set()
    for root in roots:
        top = stage.GetPrimAtPath(root)
        if not top or not top.IsValid():
            continue
        for part in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            path = str(part.GetPath())
            if root == "/World" and under(path, "/World/envs"):
                continue
            if not part.HasAPI(UsdPhysics.CollisionAPI):
                continue
            enabled = UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is not False
            if not enabled and not include_disabled:
                continue
            members = [part] if part.IsA(UsdGeom.Gprim) else [
                p for p in Usd.PrimRange(part, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
            approx = _attr(part, "physics:approximation")
            for m in members:
                mp = str(m.GetPath())
                if mp in seen:
                    continue
                seen.add(mp)
                if m.IsA(UsdGeom.Mesh):
                    pts = UsdGeom.Mesh(m).GetPointsAttr().Get()
                    kind, nv = approx or "mesh(none)", (len(pts) if pts else 0)
                else:
                    kind, nv = m.GetTypeName().lower(), None
                out.append(dict(path=mp, owner=path, prim=m, collider=kind, vertices=nv, collision_enabled=enabled,
                                contact_offset=_attr(part, "physxCollision:contactOffset"),
                                rest_offset=_attr(part, "physxCollision:restOffset")))
    return out


AUTHORED = {
    "physxArticulation:solverPositionIterationCount": ("actors", "solver_position_iterations"),
    "physxArticulation:solverVelocityIterationCount": ("actors", "solver_velocity_iterations"),
    "physxRigidBody:solverPositionIterationCount": ("actors", "solver_position_iterations"),
    "physxRigidBody:solverVelocityIterationCount": ("actors", "solver_velocity_iterations"),
    "physics:mass": ("bodies", "mass"),
    "physics:diagonalInertia": ("bodies", "inertia_diag"),
    "physics:lowerLimit": ("joints", "lower"),
    "physics:upperLimit": ("joints", "upper"),
    "physxJoint:maxJointVelocity": ("joints", "velocity_limit"),
    "physxJoint:armature": ("joints", "armature"),
    "physxJoint:jointFriction": ("joints", "friction"),
}
DRIVE = re.compile(r"drive:(angular|linear):physics:(stiffness|damping|maxForce)")
DRIVE_FIELD = dict(stiffness="stiffness", damping="damping", maxForce="effort_limit")


def authored_mapping(name: str):
    "(section, field) of the dump an authored attribute ``name`` maps to, or None."
    if name in AUTHORED:
        return AUTHORED[name]
    m = DRIVE.fullmatch(name)
    return ("joints", DRIVE_FIELD[m.group(2)]) if m else None


def engine_units(name: str, value, revolute: bool):
    """An authored joint value in the engine's units: USD revolute limits and velocities are in degrees, angular
    drive gains per degree; the engines report radians."""
    m = DRIVE.fullmatch(name)
    if revolute and name in ("physics:lowerLimit", "physics:upperLimit", "physxJoint:maxJointVelocity"):
        return float(np.radians(value))
    if m and m.group(1) == "angular" and m.group(2) in ("stiffness", "damping"):
        return float(value) * 180.0 / np.pi
    return value


def authored_attributes(stage, entities, roots):
    "Every physics attribute authored on the stage under ``roots`` that names a dumped quantity."
    from pxr import Usd, UsdPhysics

    out = []
    for root in roots:
        top = stage.GetPrimAtPath(root)
        if not top or not top.IsValid():
            continue
        for prim in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if root == "/World" and under(path, "/World/envs"):
                continue
            is_joint = prim.IsA(UsdPhysics.Joint)
            for attr in prim.GetAttributes():
                if not attr.HasAuthoredValue():
                    continue
                name = attr.GetName()
                mapped = authored_mapping(name)
                if mapped is None:
                    continue
                section, field = mapped
                v = attr.Get()
                try:
                    v = [float(x) for x in v] if hasattr(v, "__len__") and not isinstance(v, str) else float(v)
                except (TypeError, ValueError):
                    v = str(v)
                if section == "joints" and not is_joint:
                    continue
                rec_name = prim.GetName() if section == "joints" else (".*" if section == "actors" else path)
                if section == "joints":
                    v = engine_units(name, v, prim.IsA(UsdPhysics.RevoluteJoint))
                if section == "bodies" and field == "inertia_diag":
                    ax = prim.GetAttribute("physics:principalAxes")
                    pa = ax.Get() if ax and ax.HasAuthoredValue() else None
                    extra = dict(principal_axes=str(pa) if pa is not None else None)
                else:
                    extra = {}
                out.append(dict(entity=entities(path), path=path, attribute=name, value=v,
                                maps_to=[section, field], name=re.escape(rec_name) if section != "actors" else ".*",
                                **extra))
    return out


# ----------------------------------------------------------------------------------------------------------------
# PhysX
# ----------------------------------------------------------------------------------------------------------------
#: How a PhysX rigid-body view's shape slots are paired with a body's collider prims (:func:`pair_view_slots`).
PAIRED_SORTED = "sorted_path"
PAIRED_ONE_PRIM = "one_prim"
UNVERIFIED = "unverified"
SHAPE_ORDER = ("PhysX view slot k = the k-th of ALL the body's collider prims, collision-disabled included, "
               "sorted by prim path (SdfPath order)")


def sdf_path_key(path: str) -> tuple:
    "Sort key of a prim path in SdfPath order: element by element, an ancestor before its descendants."
    return tuple(str(path).strip("/").split("/"))


def pair_view_slots(nslots: int, prims: list):
    """Pair a PhysX rigid-body view's ``nslots`` shape slots of one body with its collider prims: ``prims`` are ALL
    the body's collider prims (``collision_prims(..., include_disabled=True)``: dicts with ``path`` and
    ``collision_enabled``). Returns ``(pairing, [prim or None per slot])``.

    The view lists every shape PhysX built on the body, the collision-disabled ones too (they carry no contact but
    keep their material: the cabinet's drawer handles read their asset's 0.0, its shell PhysX's default 0.5), in
    prim-path order, not stage order. Measured, not documented (no Isaac Lab / omni.physics.tensors source on the
    host): on the r1_2 / r1_2a / r1_2b / r1_final PhysX dumps and lane B's R2.1 dumps, pairing each body's slots
    with the same cell's Newton shape list (Newton builds disabled shapes too, by prim path) sorted by path puts
    the bound material on 2204 / 2204 enabled-prim slots on 254 / 254 bodies; stage order or enabled-first order
    misses 320 slots on 80 bodies (the five drawers x 16 cells).

    - ``nslots == len(prims)``: slot k is the k-th prim in :func:`sdf_path_key` order (``sorted_path``);
    - one prim and more slots: a decomposition (convexDecomposition builds one shape per piece), every slot is
      that prim's (``one_prim``);
    - otherwise: ``unverified``, no slot is paired with a prim (no guess); the summary sets these slots aside,
      counted, unless every prim of the body is collision-enabled (then any slot is an enabled shape).
    """
    order = sorted(prims, key=lambda c: sdf_path_key(c["path"]))
    if nslots == len(order):
        return PAIRED_SORTED, list(order)
    if len(order) == 1:
        return PAIRED_ONE_PRIM, [order[0]] * nslots
    return UNVERIFIED, [None] * nslots


def view_shape_records(body: str, entity: str, nslots: int, prims: list, mats=None, offsets=None, rests=None,
                       material_of=None) -> list:
    """The dump's ``shapes`` records of one PhysX body: per view slot (:func:`pair_view_slots`), the tensor values
    (``mats`` (nslots, 3) static / dynamic friction and restitution, ``offsets`` / ``rests`` (nslots,)), the paired
    prim's collider and USD material (``material_of(prim) -> (path, values)``), ``collision_enabled`` (the paired
    prim's; None when unpaired, True when unpaired but every prim of the body is enabled) and ``pairing``."""
    pairing, paired = pair_view_slots(nslots, prims)
    all_enabled = bool(prims) and all(c.get("collision_enabled", True) for c in prims)
    out = []
    for k in range(nslots):
        c = paired[k]
        first = c is not None and (pairing != PAIRED_ONE_PRIM or k == 0)
        name = c["path"] if first else (f"{c['path']}#shape{k}" if c is not None else f"{body}#shape{k}")
        rec = dict(entity=entity, name=name, body=body, env=0, shape_order=SHAPE_ORDER, pairing=pairing,
                   collision_enabled=c.get("collision_enabled", True) if c is not None else (True if all_enabled
                                                                                              else None))
        if pairing == UNVERIFIED:
            rec["pairing_detail"] = f"{nslots} view slots, {len(prims)} collider prims: slot order unknown"
        if mats is not None and k < len(mats):
            rec.update(static_friction=_f(mats[k][0]), dynamic_friction=_f(mats[k][1]), restitution=_f(mats[k][2]))
        if offsets is not None and k < len(offsets):
            rec.update(contact_offset=_f(offsets[k]), rest_offset=_f(rests[k]) if rests is not None else None)
        if c is not None and first:
            rec.update(collider=c["collider"], vertices=c["vertices"])
        if c is not None and material_of is not None:
            mpath, vals = material_of(c["prim"])
            rec.update(usd_material=mpath, usd_material_values={k2: v for k2, v in vals.items() if v is not None},
                       friction_combine=vals.get("friction_combine") or ("average" if mpath else None),
                       restitution_combine=vals.get("restitution_combine") or ("average" if mpath else None))
        out.append(rec)
    return out


@guard("physx bodies/shapes")
def physx_bodies_shapes(stage, entities, dump):
    from isaaclab_physx.physics import PhysxManager
    from pxr import Usd, UsdPhysics

    bodies = []
    for part in Usd.PrimRange(stage.GetPrimAtPath(ENV0), Usd.TraverseInstanceProxies()):
        if part.HasAPI(UsdPhysics.RigidBodyAPI) and \
                UsdPhysics.RigidBodyAPI(part).GetRigidBodyEnabledAttr().Get() is not False:
            bodies.append(str(part.GetPath()))
    view = PhysxManager.get_physics_sim_view().create_rigid_body_view(bodies)
    paths = [str(p) for p in view.prim_paths]
    masses = _np(view.get_masses()).reshape(len(paths))
    inertias = _np(view.get_inertias()).reshape(len(paths), 9)
    coms = _np(view.get_coms()).reshape(len(paths), 7)
    mats = offsets = rests = None
    try:
        mats = _np(view.get_material_properties()).reshape(len(paths), -1, 3)
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"physx material properties: {exc}")
    try:
        offsets = _np(view.get_contact_offsets()).reshape(len(paths), -1)
        rests = _np(view.get_rest_offsets()).reshape(len(paths), -1)
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"physx contact/rest offsets: {exc}")
    # every collider prim, collision-disabled ones too: PhysX's view lists their shapes (pair_view_slots)
    colliders = collision_prims(stage, [ENV0, "/World"], include_disabled=True)
    by_body: dict = {}
    for c in colliders:
        p = c["path"]
        while p and p != "/" and p not in paths:
            p = p.rsplit("/", 1)[0]
        by_body.setdefault(p if p in paths else None, []).append(c)
    for i, path in enumerate(paths):
        ent = entities(path)
        bprim = stage.GetPrimAtPath(path)
        dump["bodies"].append(dict(entity=ent, name=path, env=0, mass=_f(masses[i]),
                                   kinematic=_attr(bprim, "physics:kinematicEnabled"),
                                   inertia_diag=[_f(v) for v in inertias[i].reshape(3, 3).diagonal()],
                                   inertia_offdiag_max=_f(np.abs(inertias[i].reshape(3, 3) - np.diag(
                                       inertias[i].reshape(3, 3).diagonal())).max()),
                                   inertia_eig=[_f(v) for v in np.linalg.eigvalsh(
                                       0.5 * (inertias[i].reshape(3, 3) + inertias[i].reshape(3, 3).T))],
                                   com=[_f(v) for v in coms[i, :3]], principal_axes=[_f(v) for v in coms[i, 3:]]))
        shapes = by_body.get(path, [])
        nshape = mats.shape[1] if mats is not None else 0
        # the view pads every body to max_shapes with all-zero slots: drop trailing padding
        while nshape > len(shapes) and not np.any(mats[i, nshape - 1]) and \
                (offsets is None or offsets[i, nshape - 1] == 0):
            nshape -= 1
        if mats is None:
            nshape = len(shapes)
        dump["shapes"] += view_shape_records(
            path, ent, nshape, shapes, mats=mats[i, :nshape] if mats is not None else None,
            offsets=offsets[i, :nshape] if offsets is not None else None,
            rests=rests[i, :nshape] if rests is not None else None, material_of=physics_material)
    # statics: PhysX takes them from the stage
    scene_prim, dpath, dvals = default_material(stage)
    dump["scene"]["solver"]["default_material"] = dict(path=dpath, **{k: v for k, v in dvals.items() if v is not None})
    for c in by_body.get(None, []):
        if not c["collision_enabled"]:
            continue     # a disabled static collider: no shape to compare
        mpath, vals = physics_material(c["prim"])
        src = vals if mpath else dvals
        rec = dict(entity=entities(c["path"]), name=c["path"], body=None, env=0, static=True,
                   source="stage binding (PhysX reads static colliders from USD)" if mpath else
                   f"no binding: scene default material {dpath}",
                   static_friction=src.get("static_friction"), dynamic_friction=src.get("dynamic_friction"),
                   restitution=src.get("restitution"),
                   friction_combine=src.get("friction_combine") or "average",
                   restitution_combine=src.get("restitution_combine") or "average",
                   collider=c["collider"], vertices=c["vertices"], usd_material=mpath,
                   contact_offset=c["contact_offset"], rest_offset=c["rest_offset"])
        dump["shapes"].append(rec)


PHYSX_DOF = dict(stiffness="get_dof_stiffnesses", damping="get_dof_dampings", effort_limit="get_dof_max_forces",
                 velocity_limit="get_dof_max_velocities", armature="get_dof_armatures")


@guard("physx joints")
def physx_joints(scene, entities, dump):
    for key, asset in scene.articulations.items():
        view = asset.root_view
        prims = [str(p) for p in view.prim_paths]
        inst = next((i for i, p in enumerate(prims) if under(p, ENV0)), None)
        if inst is None:
            continue
        ent = entities(prims[inst])
        names = list(asset.joint_names)
        vals = {}
        for field, getter in PHYSX_DOF.items():
            try:
                vals[field] = _np(getattr(view, getter)()).reshape(view.count, -1)[inst]
            except Exception as exc:  # noqa: BLE001
                ERRORS.append(f"physx {key} {getter}: {exc}")
        try:
            limits = _np(view.get_dof_limits()).reshape(view.count, -1, 2)[inst]
        except Exception as exc:  # noqa: BLE001
            limits = None
            ERRORS.append(f"physx {key} get_dof_limits: {exc}")
        friction = friction_source = None
        for getter in PHYSX_FRICTION_GETTERS:
            if hasattr(view, getter):
                try:
                    friction = _np(getattr(view, getter)()).reshape(view.count, len(names), -1)[inst, :, 0]
                    friction_source = getter
                    break
                except Exception as exc:  # noqa: BLE001
                    ERRORS.append(f"physx {key} {getter}: {exc}")
        drive = None
        try:
            drive = _np(view.get_drive_types()).reshape(view.count, -1)[inst]
        except Exception:  # noqa: BLE001
            pass
        for j, name in enumerate(names):
            rec = dict(entity=ent, name=name, env=0, articulation=key)
            for field, arr in vals.items():
                rec[field] = _f(arr[j])
            if limits is not None:
                rec.update(lower=_f(limits[j, 0]), upper=_f(limits[j, 1]))
            if friction is not None:
                rec.update(friction=_f(friction[j]), friction_source=friction_source)
            if drive is not None:
                rec["drive_type"] = int(drive[j])
            dump["joints"].append(rec)
        dump["actors"].append(dict(entity=ent, name=prims[inst], articulation=key, dofs=len(names),
                                   lab_joint_vel_limits=None))


@guard("physx scene")
def physx_scene(stage, entities, dump):
    from pxr import UsdPhysics

    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            attrs = {a.GetName(): (a.Get() if isinstance(a.Get(), (int, float, bool, str)) else str(a.Get()))
                     for a in prim.GetAttributes() if a.HasAuthoredValue()}
            dump["scene"]["solver"]["physics_scene"] = dict(path=str(prim.GetPath()), **attrs)
            g = UsdPhysics.Scene(prim)
            d, m = g.GetGravityDirectionAttr().Get(), g.GetGravityMagnitudeAttr().Get()
            if d is not None and m is not None:
                dump["scene"]["gravity"] = [float(x) * float(m) for x in d]
    # actors' iteration counts in effect are not exposed by the tensor API: list what the roots author
    from pxr import Usd

    for part in Usd.PrimRange(stage.GetPrimAtPath(ENV0), Usd.TraverseInstanceProxies()):
        if part.HasAPI(UsdPhysics.ArticulationRootAPI):
            dump["scene"]["solver"].setdefault("articulation_roots", []).append(dict(
                path=str(part.GetPath()), entity=entities(str(part.GetPath())),
                position=_attr(part, "physxArticulation:solverPositionIterationCount"),
                velocity=_attr(part, "physxArticulation:solverVelocityIterationCount")))


# ----------------------------------------------------------------------------------------------------------------
# Newton
# ----------------------------------------------------------------------------------------------------------------
def _arr(obj, *names):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return _np(v)
    return None


@guard("newton bodies/shapes")
def newton_bodies_shapes(entities, dump):

    model, solver = newton_access.model(), newton_access.solver()
    labels = [str(v) for v in model.body_label]
    mass, inertia, com = _np(model.body_mass), _np(model.body_inertia), _np(model.body_com)
    mj = solver.mjw_model
    nb = solver.mj_model.nbody
    to_newton = _np(solver.mjc_body_to_newton)[0]
    mj_mass = _np(mj.body_mass).reshape(-1, nb)[0]
    mj_inertia = _np(mj.body_inertia).reshape(-1, nb, 3)[0]
    mj_iquat = _np(mj.body_iquat).reshape(-1, nb, 4)[0]
    mj_of = {int(b): k for k, b in enumerate(to_newton) if b >= 0}
    env_bodies = [b for b, lab in enumerate(labels) if under(lab, ENV0) or not lab.startswith("/World/envs")]
    for b in env_bodies:
        lab = labels[b]
        rec = dict(entity=entities(lab), name=lab, env=0, mass=_f(mass[b]),
                   inertia_diag=[_f(v) for v in np.asarray(inertia[b]).reshape(3, 3).diagonal()],
                   inertia_offdiag_max=_f(np.abs(np.asarray(inertia[b]).reshape(3, 3) - np.diag(
                       np.asarray(inertia[b]).reshape(3, 3).diagonal())).max()),
                   inertia_eig=[_f(v) for v in np.linalg.eigvalsh(np.asarray(inertia[b], float).reshape(3, 3))],
                   com=[_f(v) for v in com[b]])
        if b in mj_of:
            k = mj_of[b]
            rec.update(solver_mass=_f(mj_mass[k]), solver_inertia_principal=[_f(v) for v in mj_inertia[k]],
                       principal_axes_wxyz=[_f(v) for v in mj_iquat[k]])
        dump["bodies"].append(rec)
    slabels = [str(v) for v in model.shape_label]
    sbody = _np(model.shape_body)
    mu = _arr(model, "shape_material_mu")
    rest = _arr(model, "shape_material_restitution")
    margin = _arr(model, "shape_contact_margin", "shape_margin")
    thick = _arr(model, "shape_thickness", "shape_gap")
    stype = _arr(model, "shape_type")
    flags = _arr(model, "shape_flags")
    geom_mu = None
    try:
        g2s = _np(solver.mjc_geom_to_newton_shape)[0]
        gf = _np(mj.geom_friction)
        gf = gf.reshape(-1, len(g2s), 3)[0] if gf.ndim == 3 else gf.reshape(len(g2s), 3)
        geom_mu = {int(s): gf[g] for g, s in enumerate(g2s) if s >= 0}
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"newton geom friction: {exc}")
    for s, lab in enumerate(slabels):
        if not (under(lab, ENV0) or not lab.startswith("/World/envs")):
            continue
        b = int(sbody[s])
        rec = dict(entity=entities(lab), name=lab, body=labels[b] if b >= 0 else None, env=0, static=b < 0)
        if mu is not None:
            rec.update(static_friction=_f(mu[s]), dynamic_friction=_f(mu[s]))
        if rest is not None:
            rec["restitution"] = _f(rest[s])
        if margin is not None:
            rec["contact_offset"] = _f(margin[s])
        if thick is not None:
            rec["rest_offset"] = _f(thick[s])
        if stype is not None:
            try:
                import newton

                rec["collider"] = newton.GeoType(int(stype[s])).name
            except Exception:  # noqa: BLE001
                rec["collider"] = int(stype[s])
        if flags is not None:
            rec["flags"] = int(flags[s])
            # pair_view_slots' rule is a no-op here: every Newton shape carries its prim path (``shape_label``), so
            # nothing is paired by position; a collision-disabled prim is built as a shape without COLLIDE_SHAPES
            # (= 2; the drawers' Mesh / Cylinder*: flags 1 / 0), set aside by that flag (delivery_compare.records)
        rec["friction_combine"] = "max (MuJoCo geom pair)"
        if geom_mu is not None:
            if s in geom_mu:
                rec["solver_friction"] = [_f(v) for v in geom_mu[s]]
            else:
                rec["solver_friction"] = None
        dump["shapes"].append(rec)


@guard("newton joints")
def newton_joints(scene, entities, dump):

    model, solver = newton_access.model(), newton_access.solver()
    mj = solver.mjw_model
    labels = [str(v) for v in model.joint_label]
    qd_start, dims = _np(model.joint_qd_start), _np(model.joint_dof_dim)
    fields = dict(lower="joint_limit_lower", upper="joint_limit_upper", effort_limit="joint_effort_limit",
                  velocity_limit="joint_velocity_limit", stiffness="joint_target_ke", damping="joint_target_kd",
                  armature="joint_armature", friction="joint_friction")
    arrs = {k: _arr(model, v) for k, v in fields.items()}
    mode = _arr(model, "joint_dof_mode", "joint_target_mode")
    dof_map = _np(solver.mjc_dof_to_newton_dof)[0]
    mj_arm, mj_damp, mj_fl = (_np(getattr(mj, n)).reshape(-1, len(dof_map))[0] for n in
                              ("dof_armature", "dof_damping", "dof_frictionloss"))
    mapping = _np(solver.mjc_actuator_to_newton_idx)
    mapping = mapping[0] if mapping.ndim == 2 else mapping
    decoded = np.where(mapping >= 0, mapping, -mapping - 2)
    gains = _np(mj.actuator_gainprm).reshape(-1, len(mapping), 10)[0]
    biases = _np(mj.actuator_biasprm).reshape(-1, len(mapping), 10)[0]
    frc = _np(mj.actuator_forcerange).reshape(-1, len(mapping), 2)[0] if hasattr(mj, "actuator_forcerange") else None
    for j, lab in enumerate(labels):
        if not under(lab, ENV0) or int(np.sum(dims[j])) != 1:
            continue
        ax = int(qd_start[j])
        rec = dict(entity=entities(lab.rsplit("/", 1)[0]), name=lab.rsplit("/", 1)[-1], path=lab, env=0)
        for k, a in arrs.items():
            if a is not None:
                rec[k] = _f(a[ax])
        if mode is not None:
            rec["drive_type"] = int(mode[ax])
        mk = np.flatnonzero(dof_map == ax)
        if len(mk):
            rec.update(solver_armature=_f(mj_arm[mk[0]]), solver_damping=_f(mj_damp[mk[0]]),
                       solver_frictionloss=_f(mj_fl[mk[0]]))
        acts = np.flatnonzero((decoded == ax) & (mapping != -1))
        pos = acts[mapping[acts] >= 0]
        rec["solver_kp"] = _f(gains[pos, 0].sum()) if len(pos) else None
        rec["solver_kd"] = _f(-biases[acts, 2].sum()) if len(acts) else None
        if frc is not None and len(acts):
            rec["solver_forcerange"] = [_f(v) for v in frc[acts[0]]]
        dump["joints"].append(rec)


@guard("newton scene")
def newton_scene(dump):

    model, solver = newton_access.model(), newton_access.solver()
    try:
        dump["scene"]["gravity"] = [float(v) for v in np.asarray(_np(model.gravity)).reshape(-1)[:3]]
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"newton gravity: {exc}")
    opt = solver.mjw_model.opt
    out = {}
    for name in ("timestep", "iterations", "ls_iterations", "solver", "cone", "impratio", "tolerance",
                 "ls_tolerance", "integrator", "disableflags", "enableflags", "ccd_iterations"):
        v = getattr(opt, name, None)
        if v is None:
            continue
        try:
            v = _np(v).reshape(-1).tolist()
            v = v[0] if len(v) == 1 else v
        except Exception:  # noqa: BLE001
            v = v if isinstance(v, (int, float, str, bool)) else str(v)
        out[name] = v
    dump["scene"]["solver"]["mjwarp_opt"] = out
    try:
        cfg = newton_access.physics_cfg()
        sub = {}
        for path in ("num_substeps", "solver_cfg"):
            v = getattr(cfg, path, None)
            if v is not None:
                sub[path] = v if isinstance(v, (int, float, str, bool)) else repr(v)[:2000]
        dump["scene"]["solver"]["physics_cfg"] = sub
        n = getattr(cfg, "num_substeps", None)
        if isinstance(n, int):
            dump["scene"]["substeps"] = n
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"newton cfg: {exc}")


# ----------------------------------------------------------------------------------------------------------------
# one cell
# ----------------------------------------------------------------------------------------------------------------
def dump_phase(env, shared, family, cell, phase, object_prims):
    ERRORS.clear()
    # both robots' envs carry their built scene's handles (``Env.h``, realm.sim.scene_handles.SceneHandles)
    scene, sim = env.h.scene, env.h.sim
    stage = scene.stage
    entities = Entities(object_prims)
    dump = dict(format=FORMAT, cell=dict(cell, phase=phase), scene=dict(solver={}), actors=[], bodies=[], shapes=[],
                joints=[], authored=[])
    try:
        dump["scene"]["physics_dt"] = float(sim.get_physics_dt())
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"physics_dt: {exc}")
    if not shared:
        dump["scene"]["decimation"] = int(env.h.decimation)
    else:
        dump["scene"]["solver"]["shared_decimation"] = int(getattr(env, "decimation", -1))
    if family == "physx":
        physx_bodies_shapes(stage, entities, dump)
        physx_joints(scene, entities, dump)
        physx_scene(stage, entities, dump)
    else:
        newton_bodies_shapes(entities, dump)
        newton_joints(scene, entities, dump)
        newton_scene(dump)
    try:
        dump["authored"] = authored_attributes(stage, entities, [ENV0, "/World"])
    except Exception as exc:  # noqa: BLE001
        ERRORS.append(f"authored: {exc}")
    dump["errors"] = list(ERRORS)
    dump["object_prims"] = object_prims
    return dump


def build(args, family):
    import numpy as np  # noqa: F811
    from tooling.physics.twin_matrix import digest, plan_cell

    ref = plan_cell(args.robot, args.task, args.kind, args.seed)
    if ref["status"] != "ready":
        return None, ref, None
    cfg = twin_config(args.task)
    rng = np.random.default_rng(args.seed)
    run_ids = list(range(args.num_envs))
    if args.robot == "DROID":
        from realm.environments.planner import build_plan, default_background
        from realm.environments.env import droid_env
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup
        from realm.sim.presets import resolve_preset

        sampled = build_plan(cfg, args.kind, args.num_envs, rng, seed=args.seed, run_ids=run_ids)
        for spec in sampled.env_specs:
            spec.extras.setdefault("background", default_background(cfg))
        plan = sampled.to_dict()
        env = droid_env(ScenePlan.from_dict(plan), resolve_preset(args.sim_preset),
                        CameraSetup(render=False, record=False), args.device)
    else:
        from realm.environments.env import shared_env
        from realm.environments.shared_planner import build_plan as shared_plan
        from realm.robots.registry import shared_profiles

        PROFILES = shared_profiles()

        plan = shared_plan(cfg, PROFILES[args.robot](), rng, run_ids, args.kind, twin_background(args.task),
                           seed=args.seed)
        env = shared_env(cfg, robot=args.robot, num_envs=args.num_envs, seed=args.seed, cameras=True, plan=plan,
                         perturbation=args.kind, background=twin_background(args.task))
    env0 = dict(plan, env_specs=plan["env_specs"][:1])
    same = digest(env0) == ref["plan_sha256"] if "plan_sha256" in ref else None
    if not same:
        a, b = plan["env_specs"][0], ref["plan"]["env_specs"][0]
        same = json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    return env, ref, dict(env0_equals_plan_cell=bool(same))


def plant(env, plan_main):
    """P8.1.5 planted defects (PhysX DROID only, probe overrides): (1) friction bound after spawn: a USD physics
    material (0.123 / 0.123) bound to the main object's colliders after the engine loaded them; (2) mass set after
    inertia: the engine mass of the main object x3.5 through the tensor view, inertia untouched; (3) a joint limit
    not delivered: panda_joint4's engine velocity limit set to 2.62 rad/s (the definition says 2.175)."""
    import torch
    from pxr import Sdf, Usd, UsdPhysics, UsdShade

    h = env.h
    stage = h.scene.stage
    handle = h.env_objects[0][plan_main]
    root = f"{ENV0}/{handle.asset.cfg.prim_path.rsplit('/', 1)[-1]}"
    mat = UsdShade.Material.Define(stage, Sdf.Path("/World/P8Planted/Mat"))
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(0.123)
    api.CreateDynamicFrictionAttr(0.123)
    n = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
            n += 1
    import warp as wp

    def roundtrip(getter, setter, count, edit):
        raw = getter()
        is_wp = isinstance(raw, wp.array)
        t = wp.to_torch(raw).clone() if is_wp else (raw.torch if hasattr(raw, "torch") else raw).clone()
        edit(t.view(count, -1))
        idx = torch.arange(count, dtype=torch.int32, device=t.device)
        if is_wp:
            setter(wp.from_torch(t), wp.from_torch(idx))
        else:
            setter(t, idx)

    view = handle.asset.root_view
    roundtrip(view.get_masses, view.set_masses, view.count, lambda t: t[handle.inst].mul_(3.5))
    rv = h.robot.root_view
    j = list(h.robot.joint_names).index("panda_joint4")
    roundtrip(rv.get_dof_max_velocities, rv.set_dof_max_velocities, rv.count, lambda t: t[:, j].fill_(2.62))
    return dict(friction_bound_colliders=n, main_root=root, mass_factor=3.5, joint="panda_joint4", velocity_limit=2.62)


def object_prims_of(env, shared):
    out = {}
    if shared:
        for name, o in env.objects.items():
            key = o["key"] if isinstance(o, dict) else getattr(o, "key", None)
            if key:
                out[name] = f"{ENV0}/{key}"
    else:
        for name, h in env.h.env_objects[0].items():
            if h.asset is not None:
                out[name] = f"{ENV0}/{h.asset.cfg.prim_path.rsplit('/', 1)[-1]}"
            else:
                out[name] = f"{ENV0}/{h.key}"
    return out


def run(args):
    from realm.sim.presets import resolve_preset

    family = resolve_preset(args.sim_preset).physics_family
    shared = args.robot != "DROID"
    cell = dict(robot=args.robot, task=args.task, kind=args.kind, seed=args.seed, preset=args.sim_preset,
                num_envs=args.num_envs, commit=os.environ.get("P8D_COMMIT"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.robot}__{args.task}__{args.kind}__s{args.seed}__{args.sim_preset}" + ("__planted" if args.plant else "")
    t0 = time.time()
    env, ref, check = build(args, family)
    if env is None:
        (out / f"{stem}.refused.json").write_text(json.dumps(ref, default=str))
        print(f"P8D_CELL {stem} {ref['status']}: {ref.get('reason')}", flush=True)
        return
    cell.update(check)
    prims = object_prims_of(env, shared)
    try:
        if args.plant:
            from realm.environments.spec import ScenePlan  # noqa: F401

            main = env.plan.env_specs[0].main_object().name
            cell["planted"] = plant(env, main)
            print("P8D_PLANTED", json.dumps(cell["planted"]), flush=True)
        d = dump_phase(env, shared, family, cell, "built", prims)
        (out / f"{stem}__built.json").write_text(json.dumps(d, default=str))
        if shared:
            from tooling.physics.twin_cell import hold_action

            env.reset()
            for _ in range(args.steps):
                env.step(hold_action(env.robot, env.policy_state()), render=False)
            env.reset()
        else:
            env.reset()
            obs = env.warmup()
            action = np.concatenate([obs.joint_pos, np.ones((args.num_envs, 1))], axis=1)
            for _ in range(args.steps):
                env.step(action)
            env.reset()
        d = dump_phase(env, shared, family, cell, "reset2", prims)
        (out / f"{stem}__reset2.json").write_text(json.dumps(d, default=str))
        print(f"P8D_CELL {stem} ok bodies={len(d['bodies'])} shapes={len(d['shapes'])} joints={len(d['joints'])} "
              f"authored={len(d['authored'])} errors={len(d['errors'])} wall={time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--robot", default="DROID")
    known, _ = pre.parse_known_args()
    shared = known.robot != "DROID"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="DROID")
    parser.add_argument("--task", required=True, help="comma-separated twin tasks (DROID: several per process)")
    parser.add_argument("--kind", default="Default", help="comma-separated kinds")
    from realm.config.shared import DEFAULT_SEED

    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--plant", action="store_true", help="P8.1.5 planted defects (PhysX DROID)")
    add_launcher_args(parser, shared)
    if "--sim_preset" not in parser._option_string_actions:
        from tooling.common import add_preset_args

        add_preset_args(parser)
    args = parser.parse_args()
    cells = [(t, k) for t in args.task.split(",") for k in args.kind.split(",")]
    if shared:
        from realm.sim.launcher import start

        start(args, cameras=True)
        for t, k in cells:
            a = argparse.Namespace(**{**vars(args), "task": t, "kind": k})
            try:
                run(a)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                print(f"P8D_CELL {args.robot}__{t}__{k} crash {type(exc).__name__}: {exc}", flush=True)
        sys.stdout.flush()
        os._exit(0)
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset

    with launch(resolve_preset(args.sim_preset), args, cameras=False):
        for t, k in cells:
            a = argparse.Namespace(**{**vars(args), "task": t, "kind": k})
            try:
                run(a)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                print(f"P8D_CELL {args.robot}__{t}__{k} crash {type(exc).__name__}: {exc}", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
