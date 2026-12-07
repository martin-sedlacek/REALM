"Object assets: spec entry -> Isaac Lab spawn config."

from __future__ import annotations

import hashlib

import isaaclab.sim as sim_utils
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from realm.assets.contact_material import shared_material
from realm.assets.registry_fetch import ensure_object_asset
from realm.paths import DATA_ROOT as ROOT
from realm.assets.registry import registry, stand_in_shape
from realm.assets.wrappers import extent, is_built
from realm.sim.wrapper_usd import wrapper_file
from realm.environments.task_specs import asset_key
from realm.geometry import quat_to_matrix_wxyz
from realm.robots.definition import expand_asset_path
from realm.sim.articulation import fixed_root_spawner
from realm.sim.scene_constants import DEFAULT_OBJECT_BOX

GENERATED = ROOT / "tmp" / "generated_usd"

DENSITY = 450.0  # kg/m^3 for solid stand-ins (a 5 cm cube: 56 g)
WALL = 0.006  # open-box wall thickness, m
OPEN_BOX_MASS = 0.25  # kg
OPEN_BOX_ROUGHNESS = 0.7
#: A flanged part's flanges: length along y and thickness (m).
FLANGE_LENGTH, FLANGE_THICKNESS = 0.050, 0.010
CONTACT_OFFSET = 0.004  # m, every object collider (rest offset 0)
STAND_IN_ROUGHNESS = 0.5
SOLVER_POSITION_ITERATIONS, SOLVER_VELOCITY_ITERATIONS = 16, 1


def _color(name):
    h = hashlib.md5(name.encode()).digest()
    return tuple(0.35 + 0.5 * b / 255 for b in h[:3])


def _rigid(fixed=False):
    return sim_utils.RigidBodyPropertiesCfg(
        kinematic_enabled=fixed, max_depenetration_velocity=1.0,
        solver_position_iteration_count=SOLVER_POSITION_ITERATIONS,
        solver_velocity_iteration_count=SOLVER_VELOCITY_ITERATIONS)


def _collision(**extra):
    return sim_utils.CollisionPropertiesCfg(contact_offset=CONTACT_OFFSET, rest_offset=0.0, **extra)


#: The physics material baked into a generated open box's file (kept so the cached files stay valid); every spawn
#: binds its class's material over it (``realm.assets.contact_material``, ``finish_spawn``).
MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8, restitution=0.0)


def open_box_usd(size, wall=WALL, name="open_box", rgba=(0.6, 0.6, 0.62), opening=None):
    sx, sy, sz = (round(float(v), 4) for v in size)
    col = tuple(round(float(c), 3) for c in rgba[:3])
    tag = "" if opening is None else f"_o{round(float(opening[0]), 4)}x{round(float(opening[1]), 4)}"
    path = GENERATED / f"{name}_{sx}x{sy}x{sz}_w{wall}_c{col[0]}-{col[1]}-{col[2]}{tag}_v4.usda"
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/box")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim())
    mat = UsdShade.Material.Define(st, "/box/Looks/mat")
    sh = UsdShade.Shader.Define(st, "/box/Looks/mat/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(OPEN_BOX_ROUGHNESS)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    phys = UsdShade.Material.Define(st, "/box/Looks/physics")  # the objects' friction (MATERIAL), not 0.5
    pm = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
    pm.CreateStaticFrictionAttr(MATERIAL.static_friction)
    pm.CreateDynamicFrictionAttr(MATERIAL.dynamic_friction)
    pm.CreateRestitutionAttr(0.0)
    parts = {
        "floor": ((0, 0, -sz / 2 + wall / 2), (sx, sy, wall)),
        "wall_xn": ((-sx / 2 + wall / 2, 0, 0), (wall, sy, sz)),
        "wall_xp": ((sx / 2 - wall / 2, 0, 0), (wall, sy, sz)),
        "wall_yn": ((0, -sy / 2 + wall / 2, 0), (sx, wall, sz)),
        "wall_yp": ((0, sy / 2 - wall / 2, 0), (sx, wall, sz)),
    }
    if name == "flanged_part":  # a solid body with horizontal flanges at both y ends, flush with its top
        fy, ft = FLANGE_LENGTH, FLANGE_THICKNESS
        parts = {
            "body": ((0, 0, 0), (sx, sy - 2 * fy, sz)),
            "flange_yn": ((0, -(sy / 2 - fy / 2), sz / 2 - ft / 2), (sx, fy, ft)),
            "flange_yp": ((0, sy / 2 - fy / 2, sz / 2 - ft / 2), (sx, fy, ft)),
        }
    if opening is not None:  # the top: two plates beside the opening, two across its ends
        ox, oy = (float(v) for v in opening)
        zt = sz / 2 - wall / 2
        parts.update({
            "top_yn": ((0, -(oy / 2 + (sy - oy) / 4), zt), (sx, (sy - oy) / 2, wall)),
            "top_yp": ((0, oy / 2 + (sy - oy) / 4, zt), (sx, (sy - oy) / 2, wall)),
            "top_xn": ((-(ox / 2 + (sx - ox) / 4), 0, zt), ((sx - ox) / 2, oy, wall)),
            "top_xp": ((ox / 2 + (sx - ox) / 4, 0, zt), ((sx - ox) / 2, oy, wall)),
        })
    for nm, (c, s) in parts.items():
        cube = UsdGeom.Cube.Define(st, f"/box/{nm}")
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.XformCommonAPI(cube)
        xf.SetTranslate(Gf.Vec3d(*c))
        xf.SetScale(Gf.Vec3f(*s))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")
    st.GetRootLayer().Save()
    return str(path)


def spawn_cfg(o, knobs):
    "A spec object's (Isaac Lab spawn cfg, info dict): its registered asset, or a primitive stand-in."
    a = o["asset"]
    bbox = [float(v) for v in (o.get("bounding_box") or DEFAULT_OBJECT_BOX)]
    half = [v / 2 for v in bbox]
    fixed = bool(o.get("fixed_base"))
    reg = registry()
    key = asset_key(a)
    if key and key in reg:
        r = reg[key]
        if is_built(r):
            ensure_object_asset(key, r)
            usd = wrapper_file(key, r, bbox, a)    # built from its row at this size; a missing source is refused here
        else:
            usd = expand_asset_path(r["usd"])
        native = extent(r, bbox)
        scale = tuple(b / n for b, n in zip(bbox, native)) if native else None
        # Only a task's curated `mass` is authored here; the mass rule at spawn treats it as authored.
        mass = sim_utils.MassPropertiesCfg(mass=float(a["mass"])) if a.get("mass") else None
        if r.get("articulated"):
            R = quat_to_matrix_wxyz(r["articulated"].get("root_quat", (1.0, 0.0, 0.0, 0.0)))
            scale = tuple(float(v) for v in np.abs(R.T) @ np.asarray(scale or (1.0, 1.0, 1.0), float))
            spawn = sim_utils.UsdFileCfg(
                **({"func": fixed_root_spawner()} if fixed else {}),
                usd_path=usd, scale=scale, rigid_props=_rigid(False), mass_props=mass,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    fix_root_link=None if fixed else False, enabled_self_collisions=False,
                    solver_position_iteration_count=SOLVER_POSITION_ITERATIONS,
                    solver_velocity_iteration_count=SOLVER_VELOCITY_ITERATIONS),
                collision_props=_collision(), activate_contact_sensors=True)
            return spawn, dict(half_extents=half, centre_offset=(0.0, 0.0, 0.0), kind="articulation",
                               placeholder=False, asset_key=key, native_extent=native,
                               articulated=r["articulated"], scale=scale)
        spawn = sim_utils.UsdFileCfg(usd_path=usd, scale=scale, rigid_props=_rigid(fixed), mass_props=mass,
                                     collision_props=_collision(), activate_contact_sensors=True)
        return spawn, dict(half_extents=half, centre_offset=tuple(r.get("centre_offset", (0, 0, 0))), kind="usd",
                           placeholder=False, asset_key=key, native_extent=native,
                           vessel=r.get("vessel"))

    category = a.get("category")
    rgba = a.get("rgba")
    color = tuple(rgba[:3]) if rgba else _color(category or o["name"])
    visual = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=STAND_IN_ROUGHNESS)
    tor = knobs.torsion  # torsional-friction patch radius (m); sweep knob
    coll = _collision(**({"torsional_patch_radius": tor, "min_torsional_patch_radius": tor / 2} if tor > 0 else {}))
    common = dict(rigid_props=_rigid(fixed), collision_props=coll,
                  physics_material=sim_utils.RigidBodyMaterialCfg(**shared_material(o)), visual_material=visual,
                  activate_contact_sensors=True)
    placeholder = a["source"] not in ("primitive", "generated")
    shape = stand_in_shape(a, category, bbox)
    if shape == "OpenBox":
        spawn = sim_utils.UsdFileCfg(
            usd_path=open_box_usd(bbox, rgba=color, opening=a.get("opening"),
                                  name="flanged_part" if a.get("kind") == "flanged_part" else "open_box"),
            rigid_props=_rigid(fixed), mass_props=sim_utils.MassPropertiesCfg(mass=OPEN_BOX_MASS),
            activate_contact_sensors=True)
    elif shape == "Cylinder":
        spawn = sim_utils.CylinderCfg(radius=min(bbox[0], bbox[1]) / 2, height=bbox[2], axis="Z",
                                      mass_props=sim_utils.MassPropertiesCfg(density=DENSITY), **common)
    elif shape == "Sphere":
        spawn = sim_utils.SphereCfg(radius=bbox[0] / 2, mass_props=sim_utils.MassPropertiesCfg(density=DENSITY),
                                    **common)
    else:
        # a primitive's own `mass` (kg) where its source gives one, else the stand-in density
        spawn = sim_utils.CuboidCfg(
            size=tuple(bbox),
            mass_props=(sim_utils.MassPropertiesCfg(mass=float(a["mass"])) if a.get("mass")
                        else sim_utils.MassPropertiesCfg(density=DENSITY)),
            **common)
    return spawn, dict(half_extents=half, centre_offset=(0.0, 0.0, 0.0), kind=shape.lower(), placeholder=placeholder,
                       asset_key=key)
