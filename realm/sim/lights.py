"""Scene lights on plain values: the plan's light draw and Kit RTX's ambient term that follows it."""
from __future__ import annotations

from typing import NamedTuple, Optional

from realm.sim.render_products import RebindRefused

DOME_LIGHT_PATH = "/World/DomeLight"
WHITE = (1.0, 1.0, 1.0)


def light_draw(light) -> tuple:
    """(intensity scale, colour tint) of a light draw ``light`` (``extras['light']``, V-LIGHT), or (1, white) without one."""
    if not light:
        return 1.0, WHITE
    return float(light["scale"]), tuple(float(c) for c in light["color"])


#: Kit RTX's constant ambient term (intensity x colour): a large share of a twin's image, so a light draw scales it too.
AMBIENT_INTENSITY, AMBIENT_COLOR = "/rtx/sceneDb/ambientLightIntensity", "/rtx/sceneDb/ambientLightColor"
#: Kit's defaults when the setting is unset.
KIT_AMBIENT_INTENSITY, KIT_AMBIENT_COLOR = 1.0, (0.1, 0.1, 0.1)
_ambient_nominal = None      # (intensity, colour) Kit had before the first light draw of this process


def apply_ambient_light(light, renderer: str) -> None:
    """Scale and tint Kit RTX's global ambient term by the light draw, or restore it; untouched until a draw changes it."""
    global _ambient_nominal
    if renderer != "isaacsim_rtx" or (not light and _ambient_nominal is None):
        return
    import carb

    settings = carb.settings.get_settings()
    if _ambient_nominal is None:
        intensity, color = settings.get(AMBIENT_INTENSITY), settings.get(AMBIENT_COLOR)
        _ambient_nominal = (KIT_AMBIENT_INTENSITY if intensity is None else float(intensity),
                            tuple(float(c) for c in (color or KIT_AMBIENT_COLOR)))
    intensity, color = _ambient_nominal
    scale, tint = light_draw(light)
    settings.set(AMBIENT_INTENSITY, intensity * scale)
    settings.set(AMBIENT_COLOR, [c * t for c, t in zip(color, tint)])


# ----- a light draw on a kept scene (V-LIGHT in place): what the build would author, as attribute writes -----------

#: Light cfg fields a light draw changes; any other difference between two builds' lights needs a new scene.
DRAWN_FIELDS = ("intensity", "color")
ENV_REGEX_NS = "{ENV_REGEX_NS}"


class LightRefused(RebindRefused):
    "Two light draws whose scenes differ in more than a light's intensity, colour or turn: the wave builds fresh."


def light_rebinds(built, new, in_place: bool) -> bool:
    """Whether a scene built under light draw ``built`` can take draw ``new``: the same draw, or, on a preset that takes
    a draw in place (``in_place``: ``SimPreset.light_in_place``), a draw on both (V-LIGHT). Without a draw a light
    keeps its own nominal colour, which a draw overwrites."""
    return built == new or (in_place and bool(built and new))


def is_light(entity) -> bool:
    "A scene entity that spawns a light (Isaac Lab ``*LightCfg``: dome, distant, disk, sphere, rect)."
    spawn = getattr(entity, "spawn", None)
    return spawn is not None and type(spawn).__name__.endswith("LightCfg")


def light_entities(entities: dict) -> dict:
    "{key: entity} of the scene entities that spawn a light."
    return {key: entity for key, entity in entities.items() if is_light(entity)}


def _fields(cfg) -> dict:
    return dict(vars(cfg)) if cfg is not None else {}


def _close(a, b) -> bool:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)))
    return a == b


class LightWrite(NamedTuple):
    "One light prim's drawn attributes: intensity, colour and (xyzw) turn, None when the turn is unchanged."

    path: str
    intensity: float
    color: tuple
    rot: Optional[tuple] = None
    pos: tuple = (0.0, 0.0, 0.0)    # the prim's own translation (its parent's frame), for a turn written as a matrix


def expand_paths(prim_path: str, num_envs: int, env_root: str = "/World/envs/env_") -> list:
    "A light entity's prim paths: one per env under ``{ENV_REGEX_NS}``, else the one global path."
    if ENV_REGEX_NS not in prim_path:
        return [prim_path]
    return [prim_path.replace(ENV_REGEX_NS, f"{env_root}{i}") for i in range(num_envs)]


def light_writes(built: dict, new: dict, num_envs: int) -> list:
    """The writes that turn the lights a scene was built with (``built``: {key: light entity}) into the ones a fresh
    build would author (``new``), one :class:`LightWrite` per prim whose intensity, colour or turn differs. Raises
    :class:`LightRefused` when the two differ in anything else (a light added or removed, its kind, texture, radius,
    position or prim path)."""
    if set(built) != set(new):
        raise LightRefused(f"the light entities differ: {sorted(set(built) ^ set(new))}")
    writes = []
    for key in sorted(built):
        a, b = built[key], new[key]
        if type(a.spawn).__name__ != type(b.spawn).__name__ or a.prim_path != b.prim_path:
            raise LightRefused(f"light {key!r}: another kind or prim path")
        spawn_a, spawn_b = _fields(a.spawn), _fields(b.spawn)
        other = {name for name in set(spawn_a) | set(spawn_b) if name not in DRAWN_FIELDS
                 and not _close(spawn_a.get(name), spawn_b.get(name))}
        state_a, state_b = _fields(getattr(a, "init_state", None)), _fields(getattr(b, "init_state", None))
        other |= {f"init_state.{name}" for name in set(state_a) | set(state_b)
                  if name != "rot" and not _close(state_a.get(name), state_b.get(name))}
        if other:
            raise LightRefused(f"light {key!r}: {sorted(other)} differ")
        if None in (spawn_a.get("color"), spawn_b.get("color")) and spawn_a.get("color") != spawn_b.get("color"):
            raise LightRefused(f"light {key!r}: a nominal colour the cfg does not state")
        turned = not _close(state_a.get("rot"), state_b.get("rot"))
        if turned or not all(_close(spawn_a.get(name), spawn_b.get(name)) for name in DRAWN_FIELDS):
            color = spawn_b.get("color") or WHITE
            rot = tuple(float(q) for q in state_b["rot"]) if turned else None
            pos = tuple(float(v) for v in (state_b.get("pos") or (0.0, 0.0, 0.0)))
            writes += [LightWrite(path, float(spawn_b["intensity"]), tuple(float(c) for c in color), rot, pos)
                       for path in expand_paths(b.prim_path, num_envs)]
    return writes
