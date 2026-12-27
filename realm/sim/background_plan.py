"""Visual room / HDRI backgrounds as plain values; :mod:`realm.sim.backgrounds` builds the cfgs."""
from __future__ import annotations

import math

import numpy as np

from realm.sim.arrays import lab_q
from realm.sim.rooms import ROOMS

#: Opt-in studio look around the unchanged DROID scene: studio lights and a flat floor (visual only).
STUDIO_LOOK = "studio_look"

DEFAULT_BACKGROUND = "studio"

#: Background name prefixes: ``room:<name>`` (an Isaac Sim room) and ``hdri:<key>`` (a dome / panorama).
ROOM_PREFIX, HDRI_PREFIX = "room:", "hdri:"

#: Texture suffixes that are high dynamic range (a dome light the cameras see); others are 8-bit panoramas.
HDR_SUFFIXES = (".hdr", ".exr")

PANORAMA_PRIM_PATH = "/World/RealmPanorama"


def background_of(spec) -> str:
    "An env spec's background name (:data:`DEFAULT_BACKGROUND` when it names none)."
    return spec.extras.get("background", DEFAULT_BACKGROUND)


def validate_background(name, droid=False):
    if name in (DEFAULT_BACKGROUND, "room") or (name.startswith(ROOM_PREFIX) and name[len(ROOM_PREFIX):] in ROOMS):
        return
    if droid and name == STUDIO_LOOK:
        return
    key = name[len(HDRI_PREFIX):]
    if name.startswith(HDRI_PREFIX) and key and all(c.isalnum() or c in "_-" for c in key):
        return
    extra = f", {STUDIO_LOOK} (DROID)" if droid else ""
    raise ValueError(f"unknown background {name!r}; use studio, room, room:{'|'.join(ROOMS)}{extra} or hdri:NAME")

#: Dome intensity per texture: HDR files carry their own range; an 8-bit panorama needs more light.
HDRI_INTENSITY, LDR_PANORAMA_INTENSITY = 900.0, 1400.0

#: Farthest a room proxy reaches when the captured room gives no wall in a direction (m).
ROOM_PROXY_MAX_RANGE_M = 12.0


def is_hdr(path) -> bool:
    return str(path).lower().endswith(HDR_SUFFIXES)


def hdri_intensity(path):
    return HDRI_INTENSITY if is_hdr(path) else LDR_PANORAMA_INTENSITY

#: Radius (m) of the panorama sphere: drawn about the table, the room gets parallax a dome cannot give.
PANORAMA_SPHERE_RADIUS = 4.0


def room_ray_depth(direction, room):
    """Distance from the panorama's capture point along unit ``direction`` (x ahead, y left, z up) to the room proxy."""
    dx, dy, dz = (float(v) for v in direction)
    h = float(room["capture_height"])
    t = float(room.get("max_range", ROOM_PROXY_MAX_RANGE_M))
    if dz < -1e-6:
        t = min(t, h / -dz)
    if dz > 1e-6 and room.get("ceiling_height"):
        t = min(t, (float(room["ceiling_height"]) - h) / dz)
    horizontal = math.hypot(dx, dy)
    walls = room.get("wall_distance")
    if walls and horizontal > 1e-6:
        step = float(room.get("azimuth_step_deg", 360.0 / len(walls)))
        a = (math.degrees(math.atan2(dy, dx)) % 360.0) / step
        k = int(a) % len(walls)
        w = (1 - (a - int(a))) * walls[k] + (a - int(a)) * walls[(k + 1) % len(walls)]
        t = min(t, float(w) / horizontal)
    return t

#: The background's dome and the studio key light, both engines; DROID's background dome replaces the stage dome.
DOME_PATH, KEY_LIGHT_PATH = "/World/light", "/World/key_light"

#: DROID's studio-look floor: a large thin visual slab whose top sits 1 mm above the collision ground plane.
STUDIO_FLOOR_SIZE = (200.0, 200.0, 0.02)
STUDIO_FLOOR_Z = -0.009

# The studio look: light intensities before a room's light_scale; the key light's rotation is wxyz.
STUDIO_DOME = dict(intensity=700.0, color=(0.97, 0.97, 1.0))
STUDIO_KEY = dict(intensity=1500.0, angle=12.0, color=(1.0, 0.97, 0.92))
STUDIO_KEY_QUAT_WXYZ = (0.9763, 0.1531, 0.1531, 0.0)
STUDIO_FLOOR = dict(diffuse_color=(0.42, 0.41, 0.40), roughness=0.85)
STUDIO_TABLE = dict(diffuse_color=(0.62, 0.47, 0.33), roughness=0.6)

#: The plain ``room`` backdrop per engine: front wall x, side walls' centre x (m ahead of the base), surface.
DROID_WALLS = dict(front_x=1.8, side_x=0.6, color=(0.8, 0.8, 0.76), roughness=None)

SHARED_WALLS = dict(front_x=1.6, side_x=0.3, color=(0.80, 0.79, 0.76), roughness=0.9)

#: ``room`` wall geometry (m): height, thickness, front wall width, side wall length, side walls' half spacing.
WALL_HEIGHT, WALL_THICKNESS, FRONT_WALL_WIDTH, SIDE_WALL_LENGTH, SIDE_WALL_Y = 2.6, 0.05, 3.0, 2.6, 1.45


def wall_layout(front_x, side_x, floor_z=0.0):
    "[(name, centre xyz, full size)] of the ``room`` walls: front, left, right; 2.6 m high, 2.9 m apart."
    z = floor_z + WALL_HEIGHT / 2
    side = (SIDE_WALL_LENGTH, WALL_THICKNESS, WALL_HEIGHT)
    return [("wall_front", (float(front_x), 0.0, z), (WALL_THICKNESS, FRONT_WALL_WIDTH, WALL_HEIGHT)),
            ("wall_left", (float(side_x), SIDE_WALL_Y, z), side),
            ("wall_right", (float(side_x), -SIDE_WALL_Y, z), side)]


def room_key(name):
    "Scene entity key, and prim leaf under each env, of room ``name``."
    return f"Room_{name}"


def room_pose(name, floor_z=0.0):
    """(position, xyzw quaternion) of room ``name`` in the env frame: robot spot on the base, floor at ``floor_z``."""
    room = ROOMS[name]
    yaw = np.radians(room["robot_yaw"])
    c, s = np.cos(yaw), np.sin(yaw)
    xy = -np.array([[c, s], [-s, c]]) @ np.asarray(room["robot_xy"], float)   # turned by -yaw
    return ((float(xy[0]), float(xy[1]), float(floor_z - room["floor_z"])),
            lab_q((np.cos(-yaw / 2), 0.0, 0.0, np.sin(-yaw / 2))))


#: Work light of a ceilinged room (no dome reaches the table): a downward disk tops up irradiance below this;
#: ``irradiance`` is just below what the self-lit rooms give their work areas, so those rooms are unchanged.
WORK_LIGHT = dict(irradiance=2000.0, radius=1.0, above=1.6)

WORK_LIGHT_LEAF = WORK_LIGHT_KEY = "RoomWorkLight"

#: Where a room's work area is: this far ahead of its robot spot and this high above its floor (m).
WORK_POINT_AHEAD_M, WORK_POINT_HEIGHT_M = 0.6, 0.8


def room_work_point(name):
    "The work area in room ``name``'s own frame (metres): :data:`WORK_POINT_AHEAD_M` / :data:`WORK_POINT_HEIGHT_M`."
    room = ROOMS[name]
    yaw = np.radians(room["robot_yaw"])
    x, y = room["robot_xy"]
    return (x + WORK_POINT_AHEAD_M * np.cos(yaw), y + WORK_POINT_AHEAD_M * np.sin(yaw),
            room["floor_z"] + WORK_POINT_HEIGHT_M)
