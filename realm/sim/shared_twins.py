"""Spawn the original twin assets through the DROID scene builder in the shared engine."""
from __future__ import annotations

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from realm.assets.catalog import Catalog
from realm.assets.shipped import engine_object
from realm.config.shared import SWITCH_TOGGLE_FRACTION
from realm.environments.spec import ObjectSpec
from realm.sim.frames import view_root_pose
from realm.sim.object_rules import init_joint_q
from realm.sim.objects import (effective_origin_offset, inspect_usd, object_cfg as make_cfg, usd_path_of,
                               view_body_offset, with_support_material)
from realm.sim.presets import PRESETS
from realm.sim.spawn_rules import SIMREADY_VARIANTS


def object_cfg(fields, key, backend):
    """A twin object's cfg and facts on the shared engine: the object this engine spawns (as DROID's engine_plan)."""
    catalog = Catalog.load()
    preset = PRESETS[backend.family]
    spec = engine_object(ObjectSpec(**fields), backend.family)
    cfg, has_view = make_cfg(spec, f"{{ENV_REGEX_NS}}/{key}", preset, catalog)
    if not has_view:
        return cfg, None
    origin = effective_origin_offset(spec, catalog)
    body_paths = [""]
    if spec.kind != "primitive":
        usd = Usd.Stage.Open(usd_path_of(spec, catalog))
        root = usd.GetDefaultPrim()
        if spec.kind == "simready":
            for name, value in SIMREADY_VARIANTS[preset.physics_family].items():
                root.GetVariantSets().GetVariantSet(name).SetVariantSelection(value)
        body_paths = [str(p.GetPath().MakeRelativePath(root.GetPath())) for p in Usd.PrimRange(root)
                      if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        body_paths = ["" if path == "." else path for path in body_paths]
    merged = len(body_paths) > 1 and not spec.is_articulated
    body = None if spec.kind == "primitive" or merged else view_body_offset(spec, catalog, preset)
    pose = view_root_pose(spec, origin, body)
    info = dict(kind="articulation" if spec.is_articulated else spec.kind,
                half_extents=(np.asarray(spec.extent) / 2).tolist(),
                centre_offset=(np.asarray([0, 0, 0] if origin is None else origin) * spec.scale).tolist(),
                native_extent=spec.native_extent, placeholder=False,
                droid_body_paths=[""] if merged else body_paths,
                droid_object=spec, droid_body_offset=body,
                droid_initial_pose=np.r_[pose[0], pose[1]].tolist())
    if spec.is_articulated:
        path = usd_path_of(spec, catalog)
        facts = inspect_usd(path)
        stage = Usd.Stage.Open(path)
        root = stage.GetDefaultPrim()
        joints = {}
        for name, kind, lo, hi in facts["joints"]:
            prim = next(p for p in Usd.PrimRange(root) if p.GetName() == name)
            child = UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()[0]
            joints[name] = dict(type=kind, lower=lo, upper=hi,
                                child=str(child.MakeRelativePath(root.GetPath())))
        joint = spec.articulation["joint"]
        lo, hi = (joints[joint][k] for k in ("lower", "upper"))
        info["articulated"] = dict(joints=joints,
                                    links={p.rsplit("/", 1)[-1]: p.lstrip("/") for p in facts["bodies"]},
                                    root_link=facts["bodies"][0].lstrip("/"),
                                    toggle=dict(joint=joint, start=lo,
                                                on_above=lo + SWITCH_TOGGLE_FRACTION * (hi - lo)))
        # Isaac Lab 3.0.0 assets/articulation/articulation_cfg.py:21.
        # VERIFY-IN-CONTAINER: twin toggle starts at the same measured limit as DROID.
        initial = spec.articulation.get("init_pos")
        if initial is None:   # the USD limits are degrees
            initial = np.deg2rad(init_joint_q(spec.articulation, (lo, hi)))
        cfg.init_state.joint_pos[joint] = float(initial)
    return cfg, info


def configure_scenery(env, stage: dict, objects: dict, background, support_material: dict):
    """A twin stage's scenery into ``objects`` (its surface as the table, stepping with ``support_material``, the
    table's, bound at build time) and its backdrop into ``stage``: the stage's own panorama proxy, else the shared
    background; the scenery prim paths (collision obstacles)."""
    scene = env.spec["scene"]["droid_twin"]
    paths = []
    for index, fields in enumerate(scene["scenery"]):
        key = "BimanTable" if fields["role"] == "surface" else f"TwinScenery_{index}"
        asset, _ = object_cfg(fields, key, env.backend)
        if key == "BimanTable":
            asset.spawn = with_support_material(asset.spawn, support_material)
        objects["table" if key == "BimanTable" else key] = asset
        paths.append(f"{{ENV_REGEX_NS}}/{key}")
    env.backdrop(stage, background, env.light)
    return paths


def prim_pose(obj, positions, quaternions):
    """Convert view-body wxyz poses to prim-origin wxyz poses for mesh-bound geometry (``obj``: a twin SceneObject)."""
    body = obj.twin.body_offset
    if body is None or obj.is_articulation:
        return positions, quaternions
    t, q = body
    rotation = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]]) * Rotation.from_quat(q).inv()
    offset = np.asarray(obj.twin.spec.scale) * np.asarray(t)
    return positions - rotation.apply(np.tile(offset, (len(positions), 1))), rotation.as_quat()[:, [3, 0, 1, 2]]
