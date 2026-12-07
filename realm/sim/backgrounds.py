"""Visual room / HDRI backgrounds for the DROID scene builder (container only): light and backdrop cfgs, work light."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim
import numpy as np
from isaaclab.assets import AssetBaseCfg
from pxr import Usd

from realm.assets.registry_fetch import ensure_hdri_asset, ensure_room_asset, find_hdri
from realm.environments.spec import LightSpec
from realm.sim.arrays import lab_q
from realm.sim.background_plan import (
    DEFAULT_BACKGROUND,
    DOME_PATH,
    DROID_WALLS,
    HDRI_PREFIX,
    KEY_LIGHT_PATH,
    PANORAMA_PRIM_PATH,
    ROOM_PREFIX,
    STUDIO_FLOOR_SIZE,
    STUDIO_FLOOR_Z,
    STUDIO_LOOK,
    WORK_LIGHT,
    WORK_LIGHT_KEY,
    WORK_LIGHT_LEAF,
    hdri_intensity,
    is_hdr,
    room_key,
    room_pose,
    room_work_point,
    validate_background,
    wall_layout,
)
from realm.sim.background_usd import panorama_sphere_usd, room_local_lights
from realm.sim.scene_constants import (STUDIO_DOME, STUDIO_FLOOR, STUDIO_KEY,
                                        STUDIO_KEY_QUAT_WXYZ, STUDIO_TABLE)
from realm.sim.rooms import ROOMS
from realm.sim.lights import WHITE, light_draw


#: Spawned prim paths that Newton's USD import skips (:func:`newton_visual_only`).
_NEWTON_VISUAL_ONLY: set = set()


def newton_visual_only(spawn):
    """A purely visual USD payload's spawn config on Newton: kept on the stage, left out of the model."""
    # V-BG room colliders inside instance proxies cannot be disabled; their negative-scale meshes fail Newton's export.
    from isaaclab.sim.utils import clone

    newton_import_filter()
    base = spawn.func

    def spawn_fn(prim_path, spawn_cfg, *args, **kwargs):
        from isaaclab.sim.utils.queries import find_matching_prim_paths

        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        _NEWTON_VISUAL_ONLY.update(find_matching_prim_paths(str(prim_path)) or [str(prim.GetPath())])
        return prim

    return spawn.replace(func=clone(spawn_fn) if not hasattr(base, "__wrapped__") else spawn_fn)


def newton_import_filter():
    """Make Newton's USD import skip the :func:`newton_visual_only` prims; installed once per process."""
    # Isaac Lab has no per-asset exclusion (isaaclab_newton cloner/newton_clone_utils.py build_source_builders).
    import newton

    add_usd = newton.ModelBuilder.add_usd
    if getattr(add_usd, "_realm_filtered", False):
        return

    def add_usd_filtered(self, source, *args, ignore_paths=None, **kwargs):
        root = str(kwargs.get("root_path") or "/").rstrip("/") + "/"
        skipped = sorted(p for p in _NEWTON_VISUAL_ONLY if (p + "/").startswith(root))
        if skipped:
            ignore_paths = [*(ignore_paths or ()), *skipped]
        return add_usd(self, source, *args, ignore_paths=ignore_paths, **kwargs)

    add_usd_filtered._realm_filtered = True
    newton.ModelBuilder.add_usd = add_usd_filtered


def dome_light_cfg(texture, visible, light=None):
    """The background's dome at its nominal intensity, times the plan's light draw ``light`` (V-LIGHT scale and colour)."""
    # Isaac Lab 3.0.0: spawners/lights/lights_cfg.py:41 DomeLightCfg (intensity, color, texture_file).
    scale, tint = light_draw(light)
    drawn = dict(color=tint) if light else {}     # without a draw the cfg keeps its own default colour
    return sim.DomeLightCfg(intensity=hdri_intensity(texture) * scale,
                            texture_file=str(texture), visible_in_primary_ray=visible, **drawn)


# LightSpec -> Isaac Lab 3.0.0 light spawners (sim/spawners/lights/lights_cfg.py) in an AssetBaseCfg placing the prim.

DEFAULT_AREA_LIGHT_RADIUS_M = 0.5
DEFAULT_LIGHT_POSITION = (0.0, 0.0, 2.0)
IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)


def light_spawner(light: LightSpec):
    common = dict(intensity=float(light.intensity), color=tuple(float(c) for c in light.color))
    radius = float(light.radius) if light.radius else DEFAULT_AREA_LIGHT_RADIUS_M
    if light.kind == "dome":
        return sim.DomeLightCfg(**common)
    if light.kind == "disk":
        return sim.DiskLightCfg(**common, radius=radius)
    if light.kind == "sphere":
        return sim.SphereLightCfg(**common, radius=radius)
    if light.kind == "distant":
        return sim.DistantLightCfg(**common)
    raise ValueError(f"light {light.name}: unknown kind {light.kind!r}")


def light_asset_cfg(light: LightSpec, prim_path: str):
    """AssetBaseCfg for one light prototype; ``prim_path`` is ``{ENV_REGEX_NS}/<key>`` or global."""
    pos = tuple(float(v) for v in (light.position or DEFAULT_LIGHT_POSITION))
    rot = tuple(float(v) for v in (light.orientation or IDENTITY_XYZW))
    return AssetBaseCfg(prim_path=prim_path, spawn=light_spawner(light),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot))


def panorama_entities(texture, centre, prim_path=PANORAMA_PRIM_PATH, newton=False, proxy=None, light=None):
    """Dome light (lighting only) plus the panorama sphere or room ``proxy`` at ``centre`` (world, metres)."""
    spawn = sim.UsdFileCfg(usd_path=str(proxy or panorama_sphere_usd(texture)),
                           collision_props=sim.CollisionPropertiesCfg(collision_enabled=False),
                           rigid_props=sim.RigidBodyPropertiesCfg(rigid_body_enabled=False))
    if newton:
        spawn = newton_visual_only(spawn)
    return {
        "light": AssetBaseCfg(prim_path=DOME_PATH, spawn=dome_light_cfg(texture, False, light)),
        "panorama": AssetBaseCfg(prim_path=prim_path, spawn=spawn,
                                 init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(float(v) for v in centre))),
    }


def hdri_entities(key, centre=None, *, newton=False, proxy=None, prim_path=PANORAMA_PRIM_PATH, light=None):
    """``hdri:<key>``: an HDR dome the cameras see, or for a room panorama the dome plus sphere / proxy at ``centre``."""
    # Isaac Lab 3.0.0: spawners/from_files/from_files_cfg.py:31; lights_cfg.py:41.
    # VERIFY-IN-CONTAINER: both renderers, room framing and non-colliding scene payloads.
    ensure_hdri_asset(key)
    tex = find_hdri(key)
    if tex is None:
        raise FileNotFoundError(f"HDRI {key}: run scripts/prepare_assets.sh (or python -m realm.assets.install_hdri) before evaluation")
    if centre is not None and not is_hdr(tex):
        return panorama_entities(tex, centre, prim_path=prim_path, newton=newton, proxy=proxy, light=light)
    return {"light": AssetBaseCfg(prim_path=DOME_PATH, spawn=dome_light_cfg(tex, True, light))}


def studio_lights(scale=1.0, real=False):
    """The studio dome and key light (``light`` / ``key_light``); ``scale``: a room's light_scale, ``real`` drops tints."""
    # Isaac Lab 3.0.0: spawners/lights/lights_cfg.py DomeLightCfg / DistantLightCfg(angle).
    return {
        "light": AssetBaseCfg(prim_path=DOME_PATH, spawn=sim.DomeLightCfg(
            intensity=STUDIO_DOME["intensity"] * scale, color=WHITE if real else STUDIO_DOME["color"])),
        "key_light": AssetBaseCfg(
            prim_path=KEY_LIGHT_PATH,
            spawn=sim.DistantLightCfg(intensity=STUDIO_KEY["intensity"] * scale, angle=STUDIO_KEY["angle"],
                                      color=WHITE if real else STUDIO_KEY["color"]),
            init_state=AssetBaseCfg.InitialStateCfg(rot=lab_q(STUDIO_KEY_QUAT_WXYZ))),
    }


def studio_look_entities():
    """DROID's opt-in studio look: the shared engine's studio lights plus a flat floor."""
    # Isaac Lab 3.0.0: shapes_cfg.py:75 CuboidCfg without collision_props spawns no collider (a visual floor).
    return {
        **studio_lights(),
        "studio_floor": AssetBaseCfg(prim_path="/World/StudioFloor",
                                     spawn=sim.CuboidCfg(size=STUDIO_FLOOR_SIZE,
                                                         visual_material=sim.PreviewSurfaceCfg(**STUDIO_FLOOR)),
                                     init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, STUDIO_FLOOR_Z))),
    }


def studio_table_material():
    return sim.PreviewSurfaceCfg(**STUDIO_TABLE)


def room_walls(front_x, side_x, floor_z=0.0, color=DROID_WALLS["color"], roughness=None):
    """``room``: three visual walls per env (:func:`wall_layout`)."""
    material = sim.PreviewSurfaceCfg(diffuse_color=tuple(color),
                                     **({} if roughness is None else dict(roughness=roughness)))
    return {name: AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}",
                               spawn=sim.CuboidCfg(size=size, visual_material=material),
                               init_state=AssetBaseCfg.InitialStateCfg(pos=pos))
            for name, pos, size in wall_layout(front_x, side_x, floor_z)}


def room_entity(name, floor_z=0.0, *, newton=False, visible=True, disabled_body=False):
    """Isaac Sim room ``name`` around one env at ``{ENV_REGEX_NS}/Room_<name>``, visual only, robot spot on the base."""
    room = ROOMS[name]
    if not Path(room["usd"]).is_file():
        ensure_room_asset(room["usd"])
    if not Path(room["usd"]).is_file():
        raise FileNotFoundError(f"{room['usd']}: prepare the scene assets before evaluation")
    # Isaac Lab 3.0.0 from_files_cfg.py:31; from_files.py:340 creates RigidBodyAPI for a bare rigid_props fragment.
    spawn = sim.UsdFileCfg(usd_path=str(room["usd"]), visible=visible,
                           collision_props=sim.CollisionPropertiesCfg(collision_enabled=False),
                           rigid_props=sim.RigidBodyPropertiesCfg(rigid_body_enabled=False) if disabled_body else None)
    if newton:
        spawn = newton_visual_only(spawn)
    pos, rot = room_pose(name, floor_z)
    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + room_key(name), spawn=spawn,
                        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot))


#: Samples per side of the grid a rect / disk light is integrated over in :func:`light_irradiance`.
IRRADIANCE_GRID = 16


def light_irradiance(kind, radiance, point, position, axis=(0.0, 0.0, -1.0), width=0.0, height=0.0, radius=0.0,
                     length=0.0):
    """Direct irradiance at upward-facing ``point`` from one local light, occlusion ignored (radiance: intensity * 2**exposure)."""
    n = IRRADIANCE_GRID
    point, position, axis = (np.asarray(v, float) for v in (point, position, axis))
    axis = axis / np.linalg.norm(axis)
    if kind in ("rect", "disk"):
        # the light's local x / y in the world: any pair orthogonal to the axis (the grid is symmetric)
        u = np.cross(axis, (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        steps = (np.arange(n) + 0.5) / n - 0.5
        a, b = np.meshgrid(steps, steps, indexing="ij")
        if kind == "rect":
            a, b, cell = a * width, b * height, width * height / n ** 2
        else:
            a, b, cell = a * 2 * radius, b * 2 * radius, (2 * radius) ** 2 / n ** 2
            inside = a ** 2 + b ** 2 <= radius ** 2
            a, b = a[inside], b[inside]
            cell *= np.pi / 4 * n ** 2 / inside.sum()  # the samples cover exactly the disk's area
        samples = position + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
        d = point - samples
        dist = np.linalg.norm(d, axis=1)
        cos_light = np.clip(d @ axis / dist, 0.0, None)
        cos_surface = np.clip(-d[:, 2] / dist, 0.0, None)
        return float(radiance * cell * np.sum(cos_light * cos_surface / dist ** 2))
    d = point - position
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return 0.0
    cos_surface = max(0.0, -float(d[2]) / dist)
    if kind == "sphere":
        return radiance * np.pi * radius ** 2 * cos_surface / dist ** 2
    if kind == "cylinder":
        return radiance * 2.0 * radius * length * cos_surface / dist ** 2
    raise ValueError(f"no irradiance for a {kind!r} light")


_room_irradiance = {}


def room_irradiance(name):
    """Direct irradiance at :func:`room_work_point` from room ``name``'s local lights that are on (once per process)."""
    if name not in _room_irradiance:
        stage = Usd.Stage.Open(str(ROOMS[name]["usd"]))
        point = room_work_point(name)
        _room_irradiance[name] = sum(light_irradiance(point=point, **light) for light in room_local_lights(stage))
    return _room_irradiance[name]


def work_light_radiance(room_irradiance, work=WORK_LIGHT):
    """Radiance the work light must add to reach ``irradiance`` at the work centre; 0 when the room has enough."""
    missing = float(work["irradiance"]) - float(room_irradiance)
    if missing <= 0.0:
        return 0.0
    unit = light_irradiance("disk", 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, float(work["above"])), radius=float(work["radius"]))
    return missing / unit


def work_light_entity(name, work_centre, light=None, work=WORK_LIGHT):
    """The work light of room ``name`` (a downward disk per env over ``work_centre``), or None when it needs none."""
    radiance = work_light_radiance(room_irradiance(name), work)
    print(f"room {name}: own local lights give the work area {room_irradiance(name):.0f} of {work['irradiance']:.0f}; "
          f"work light radiance {radiance:.0f}" + (f" x V-LIGHT {light}" if light and radiance > 0 else ""), flush=True)
    if radiance <= 0.0:
        return None
    scale, color = light_draw(light)
    # Isaac Lab 3.0.0: spawners/lights/lights_cfg.py DiskLightCfg(radius); a disk light emits along its -z.
    spawn = sim.DiskLightCfg(intensity=radiance * scale, color=color, radius=float(work["radius"]))
    x, y, z = (float(v) for v in work_centre)
    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + WORK_LIGHT_LEAF, spawn=spawn,
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, z + float(work["above"]))))


def drop_room_prims(stage, env_paths, room_names):
    """Deactivate each room's own table / ground plane in every env's copy after cloning (absent prims skipped)."""
    for env_path in env_paths:
        for name in room_names:
            room = stage.GetPrimAtPath(f"{env_path}/{room_key(name)}")
            if not room or not room.IsValid():
                continue
            for child in ROOMS[name]["drop"]:
                prim = room.GetChild(child)
                if prim and prim.IsValid() and prim.IsActive():
                    prim.SetActive(False)


def entities(name, floor_z=0, newton=False, centre=None, proxy=None, prim_path=PANORAMA_PRIM_PATH, light=None,
             work_centre=None):
    """DROID's background entities for the wave's background (room, panorama or HDRI, with dome and work light)."""
    validate_background(name, droid=True)
    if name == DEFAULT_BACKGROUND:
        return {}
    if name == STUDIO_LOOK:
        return studio_look_entities()
    if name == "room":
        return room_walls(floor_z=floor_z, **DROID_WALLS)
    if name.startswith(HDRI_PREFIX):
        return hdri_entities(name[len(HDRI_PREFIX):], centre, newton=newton, proxy=proxy, prim_path=prim_path,
                             light=light)
    room = name[len(ROOM_PREFIX):]
    out = {room_key(room): room_entity(room, floor_z, newton=newton, disabled_body=True)}
    work = None if work_centre is None else work_light_entity(room, work_centre, light)
    if work is not None:
        out[WORK_LIGHT_KEY] = work
    return out
