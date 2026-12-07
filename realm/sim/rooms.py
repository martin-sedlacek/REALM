"Rooms around the robot's table: NVIDIA's Isaac Sim environments (fetched by realm/assets/isaac.py), visual only."

from __future__ import annotations

from realm.paths import DATA_ROOT as ROOT
from realm.config.shared import BACKGROUND_ROOMS

ISAAC = ROOT / "assets/third_party/isaac/Isaac/Environments"
#: V-BG's nominal room (the background when a V-BG run names none).
DEFAULT_ROOM = "simple_room"

ROOMS = {
    "simple_room": dict(
        usd=ISAAC / "Simple_Room/simple_room.usd",
        floor_z=-0.77,
        robot_xy=(-1.6, -0.4),
        robot_yaw=0.0,
        drop=("table_low_327", "GroundPlane"),
        extent=10.0,
        light_scale=0.4,
    ),
    "warehouse": dict(
        usd=ISAAC / "Simple_Warehouse/full_warehouse.usd",
        floor_z=0.0,
        robot_xy=(-13.8, 5.75),
        robot_yaw=90.0,
        drop=(),
        extent=76.0,
        light_scale=0.5,
    ),
    "office": dict(
        usd=ISAAC / "Office/office.usd",
        floor_z=0.0,
        robot_xy=(-3.0, 6.0),
        robot_yaw=90.0,
        drop=(),
        extent=88.0,
        light_scale=0.5,
    ),
    "hospital": dict(
        usd=ISAAC / "Hospital/hospital.usd",
        floor_z=0.0,
        robot_xy=(-11.75, 2.75),
        robot_yaw=90.0,
        drop=(),
        extent=76.0,
        light_scale=0.5,
    ),
}
# The planners index BACKGROUND_ROOMS by RNG draw; this table must cover exactly those rooms, in order.
assert tuple(ROOMS) == BACKGROUND_ROOMS, (tuple(ROOMS), BACKGROUND_ROOMS)


def room_extent(name):
    return ROOMS[name]["extent"]


def _named_room(background):
    "The room a ``room:<name>`` background names, else None."
    return background.split(":", 1)[1] if background.startswith("room:") else None


def rooms_for_plan(plan, background):
    """The rooms a wave spawns: the ``room:`` background's, or under V-BG each episode's drawn room."""
    # Never hidden per env: a USD visibility edit after the build does not reach OVRTX on Newton.
    if plan["perturbation"] == "V-BG":
        return list(dict.fromkeys(episode["room"] for episode in plan["episodes"]))
    room = _named_room(background)
    return [] if room is None else [room]


def wave_background(kind: str, background: str) -> str:
    "The background a wave shows: V-BG without a ``room:`` background shows DEFAULT_ROOM's."
    if kind == "V-BG" and not background.startswith("room:"):
        return "room:" + DEFAULT_ROOM
    return background


def room_spacing(env_spacing: float, kind: str, room_names) -> float:
    """Env spacing (m): the room's extent plus 2 m (under V-BG the largest room, one grid), else ``env_spacing``."""
    if not room_names:
        return env_spacing
    return max(env_spacing, max(room_extent(r) for r in (ROOMS if kind == "V-BG" else room_names)) + 2.0)


def light_scale(plan, background):
    """Studio light dimming: the ``room:`` background's ``light_scale``; under V-BG always the nominal room's."""
    room = _named_room(background)
    if room is not None:
        return ROOMS[room]["light_scale"]
    return ROOMS[DEFAULT_ROOM]["light_scale"] if plan["perturbation"] == "V-BG" else 1.0
