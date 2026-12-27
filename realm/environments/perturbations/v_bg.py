"""V-BG: choose a visual Isaac room at plan time; serialized waves avoid global stage mixing."""

from __future__ import annotations

from realm.config.shared import BACKGROUND_ROOMS as ROOMS


def draw_room(rng):
    "One V-BG room, one draw (both engines' planners)."
    return ROOMS[int(rng.integers(len(ROOMS)))]


def v_bg(spec, rng, ctx):
    room = draw_room(rng)
    spec.extras["background"] = "room:" + room
    spec.notes.append(f"V-BG: {room}")
