"""A separate, black SimReady mounting desk below the fixed DROID arm."""
from __future__ import annotations

from functools import lru_cache

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone
from pxr import Usd, UsdPhysics

from realm.assets.catalog import expand_path
from realm.assets.contact_material import object_material
from realm.assets.usd_inspect import inspect_stage
from realm.sim.background_plan import background_of
from realm.sim.objects import collider_rules_spawner, object_cfg, spawn_usd_with_material
from realm.sim.scene_plan import mounting_desk_spec
from realm.sim.spawn_rules import SIMREADY_VARIANTS

#: Matte black finish (PreviewSurface) so the desk does not read as a task surface.
DESK_MATERIAL = dict(diffuse_color=(0.018, 0.018, 0.022), roughness=0.55, metallic=0.15)


@lru_cache(maxsize=32)
def _proxy_floor(path):
    facts = inspect_stage(path)
    return facts["origin_offset"][2] - facts["extent"][2] / 2


def _spawn_static_desk(prim_path, cfg, translation=None, orientation=None, **kwargs):
    # Rebind the material first (it makes the instance editable): an earlier rigid-body fragment lets the desk fall.
    prim = spawn_usd_with_material(prim_path, cfg, translation, orientation, **kwargs)
    for part in Usd.PrimRange(prim):
        if part.HasAPI(UsdPhysics.RigidBodyAPI):
            # Static on PhysX; Newton frees a disabled body, so spawn_normalize.disabled_bodies_kinematic authors kinematic.
            UsdPhysics.RigidBodyAPI(part).CreateRigidBodyEnabledAttr(False)
    return prim


def support_cfg(env_spec, definition, preset, catalog):
    floor_z = float(env_spec.robot.position[2])
    panorama = env_spec.extras.get("panorama") or {}
    if panorama.get("proxy") and background_of(env_spec) == panorama.get("background"):
        floor_z = float(panorama["centre"][2]) + _proxy_floor(expand_path(panorama["proxy"]))
    support = definition.support
    package = support["package"]
    spec = mounting_desk_spec(env_spec.robot, definition.base_height, catalog.get(package), package, floor_z)
    cfg, _ = object_cfg(spec, "{ENV_REGEX_NS}/DroidMountingDesk", preset, catalog)
    # Isaac Lab 3.0.0 sim/utils/prims.py:652 (clone): author static bodies before replication.
    cfg.spawn = sim_utils.UsdFileCfg(
        usd_path=catalog.resolve_usd(package), scale=tuple(spec.scale),
        variants=dict(SIMREADY_VARIANTS[preset.physics_family]),
        func=collider_rules_spawner(clone(_spawn_static_desk), precise=False,
                                   newton=preset.physics_family == "newton",
                                   support=support, material=object_material(spec, catalog)),
        visual_material=sim_utils.PreviewSurfaceCfg(**DESK_MATERIAL))
    print(f"DROID mounting desk: {package}, top {spec.position[2] + spec.bounding_box[2] / 2:.6f} m, "
          f"floor {floor_z:.6f} m; separate scene asset", flush=True)
    return cfg
