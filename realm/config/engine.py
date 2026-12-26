"""Engine settings, read from the environment at call time, never at import (standard library only).

The field defaults ARE the benchmark values; benchmark runs leave every variable unset (the twin tooling and operators
set them for comparison runs, and a run's log records any that are set).
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Optional
from collections.abc import Mapping

#: MuJoCo-Warp substeps per physics tick, both engines: 120 Hz ticks x 4 solve at 480 Hz (a mounted gripper may ask more).
NEWTON_SUBSTEPS = 4
#: Time constant [s] of every finger-coupling equality row on Newton: DROID's Robotiq linkage, the Dex1 mimic, a
#: swappable gripper's jaws (one value; at MuJoCo's 0.02 s the Robotiq linkage lags > 0.1 rad).
NEWTON_EQ_SOLREF = 0.004

#: Deepest penetration the MuJoCo solver is given [m] (realm/sim/newton_patches.py).
DEPTH_CAP = 0.002

#: Prefixes / names of the engine knobs; a set variable among them that no field owns is still recorded.
ENGINE_PREFIXES = ("REALM_NEWTON_", "REALM_COLLIDER_", "REALM_MJWARP_", "REALM_PHYSX_")
ENGINE_NAMES = ("REALM_OVRTX_SETTINGS", "REALM_SHIPPED_ASSETS")

def parse_overrides(raw: str) -> dict:
    "``\"cone=elliptic,impratio=3\"`` -> ``{\"cone\": \"elliptic\", \"impratio\": 3}`` (ints, floats, bools, else text)."
    raw = raw.strip()
    if not raw:
        return {}
    out = {}
    for item in raw.split(","):
        key, _, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if value.lower() in ("true", "false"):
            out[key] = value.lower() == "true"
        else:
            try:
                out[key] = int(value) if value.lstrip("-").isdigit() else float(value)
            except ValueError:
                out[key] = value
    return out


def _contact_gap(raw: str):
    if raw.lower() in ("authored", "off", "none", ""):
        return None
    gap = float(raw)
    if gap < 0.0:
        raise ValueError(f"contact gap must be >= 0, got {gap}")
    return gap


def _knob(env: str, parse=None):
    "Field metadata: the variable a field is read from and how (``parse(raw)``; None keeps the text)."
    return dict(env=env, parse=parse)


def _from_env(cls, env: Optional[Mapping[str, str]]):
    "An instance of the settings class ``cls`` from ``env`` (default ``os.environ``); unset variables keep the defaults."
    env = os.environ if env is None else env
    values = {}
    for f in dataclasses.fields(cls):
        raw = env.get(f.metadata["env"])
        if raw is not None:
            parse = f.metadata["parse"]
            values[f.name] = parse(raw) if parse else raw
    return cls(**values)


@dataclass(frozen=True)
class EngineSettings:
    #: ``MJWarpSolverCfg`` fields on top of the preset, as (name, value) pairs (``REALM_MJWARP_OVERRIDES``).
    mjwarp_overrides: tuple = field(default=(), metadata=_knob(
        "REALM_MJWARP_OVERRIDES", lambda raw: tuple(parse_overrides(raw).items())))
    #: Contact refresh rate [Hz] of both engines.
    newton_collide_hz: float = field(default=240.0, metadata=_knob("REALM_NEWTON_COLLIDE_HZ", float))
    #: Detection gap [m] written on every shape; None keeps the authored per-asset values (``authored``).
    newton_contact_gap: Optional[float] = field(default=0.002, metadata=_knob("REALM_NEWTON_CONTACT_GAP", _contact_gap))
    #: DROID's MuJoCo-Warp substeps (``NEWTON_SUBSTEPS``).
    newton_substeps: int = field(default=NEWTON_SUBSTEPS, metadata=_knob("REALM_NEWTON_SUBSTEPS", int))
    #: ``auto`` / ``off`` text as set (realm/assets/shipped.py ``shipped_mode`` interprets it).
    shipped_assets: str = field(default="auto", metadata=_knob("REALM_SHIPPED_ASSETS", lambda raw: raw.strip().lower()))
    #: Extra RenderProduct settings, ``type name=value`` items separated by ``;`` (parsed where they are applied).
    ovrtx_settings: str = field(default="", metadata=_knob("REALM_OVRTX_SETTINGS"))
    # DROID Newton tuning after reset (realm/sim/newton_setup.py), as text: "off"/"none" disables
    newton_eq_solref: Optional[str] = field(default=None, metadata=_knob("REALM_NEWTON_EQ_SOLREF"))
    newton_geom_solref: Optional[str] = field(default=None, metadata=_knob("REALM_NEWTON_GEOM_SOLREF"))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> EngineSettings:
        return _from_env(cls, env)

    def non_defaults(self) -> dict:
        "``{variable: value}`` of every field that differs from its default."
        return non_defaults(self)

    @staticmethod
    def unowned(env: Optional[Mapping[str, str]] = None) -> dict:
        "Set engine variables (``ENGINE_PREFIXES`` / ``ENGINE_NAMES``) that no field reads, as text."
        env = os.environ if env is None else env
        owned = {f.metadata["env"] for f in dataclasses.fields(EngineSettings)}
        return {k: env[k] for k in sorted(env) if k not in owned
                and (k.startswith(ENGINE_PREFIXES) or k in ENGINE_NAMES)}

    def record(self, env: Optional[Mapping[str, str]] = None, extra=()) -> dict:
        """What a run's log / manifest records: the non-default fields (then those of the knob settings ``extra``: a
        solver's, ``realm.sim.solvers.settings``) and the other set engine variables."""
        changed = self.non_defaults()
        for settings in extra:
            changed.update(non_defaults(settings))
        return dict(non_default=changed, other=self.unowned(env))

def non_defaults(settings) -> dict:
    "``{variable: value}`` of every field of a knob dataclass (``_knob`` metadata) that differs from its default."
    default = type(settings)()
    return {f.metadata["env"]: getattr(settings, f.name) for f in dataclasses.fields(settings)
            if getattr(settings, f.name) != getattr(default, f.name)}


def settings_or_env(settings: Optional[EngineSettings]) -> EngineSettings:
    "``settings``, or the environment's when None (read now, at the call)."
    return EngineSettings.from_env() if settings is None else settings


#: The removed render-scale knob; :meth:`RenderSettings.from_env` refuses a run that still sets it.
REMOVED_RENDER_SCALE = "REALM_RENDER_SCALE"


@dataclass(frozen=True)
class RenderSettings:
    """Camera settings: none is a knob; :meth:`from_env` only refuses the removed ``REALM_RENDER_SCALE``."""

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> RenderSettings:
        "The settings of ``env`` (default ``os.environ``); ``REALM_RENDER_SCALE`` is refused."
        if REMOVED_RENDER_SCALE in (os.environ if env is None else env):
            raise ValueError("REALM_RENDER_SCALE was removed; use the fixed defaults, --res-2x or --full-res")
        return _from_env(cls, env)


#: ``--full-res`` / ``--res-2x`` for a caller of ``evaluate()`` that passes no ``full_res`` (exported as ``1`` / ``2x``).
FULL_RES_VARIABLE = "REALM_FULL_RES"
#: ``full_res`` value of ``--res-2x``: cameras at twice the default width and height.
RES_2X = "2x"


def full_res_or_env(full_res: bool | str | None, env: Optional[Mapping[str, str]] = None) -> bool | str:
    """The camera size setting: False (small default), ``"2x"`` or True (native). ``full_res`` when given, else
    ``REALM_FULL_RES`` in ``env`` (default ``os.environ``): ``1`` is True, ``2x`` is ``"2x"``, the rest False."""
    if full_res is None:
        exported = (os.environ if env is None else env).get(FULL_RES_VARIABLE)
        return RES_2X if exported == RES_2X else exported == "1"
    if isinstance(full_res, str) and full_res != RES_2X:
        raise ValueError(f"full_res must be True, False or {RES_2X!r}, got {full_res!r}")
    return full_res if full_res == RES_2X else bool(full_res)


def _collider_rules(raw: str) -> str:
    value = raw.strip().lower()
    return "off" if value in ("off", "0", "none") else "legacy" if value == "legacy" else "auto"


def _stripped_int(raw: str):
    return int(raw.strip()) if raw.strip() else None


@dataclass(frozen=True)
class ColliderSettings:
    "The collider ladder's switches; not :class:`EngineSettings` fields, so a run records them as other variables."
    #: ``auto`` (the ladder), ``legacy`` (the earlier rules) or ``off`` (every asset as shipped).
    collider_rules: str = field(default="auto", metadata=_knob("REALM_COLLIDER_RULES", _collider_rules))
    #: Cap on Newton's hull vertex count; None keeps the full hull.
    newton_hull_vertices: Optional[int] = field(default=None, metadata=_knob("REALM_NEWTON_HULL_VERTICES", _stripped_int))
    #: Disk cache of collider metrics and Newton's convex pieces (``~`` expanded where it is used); the first Newton
    #: build fills it, later builds reuse it, an empty directory regenerates (Containers.md#coacd-pins).
    collider_cache: str = field(default="~/.cache/realm/colliders", metadata=_knob("REALM_COLLIDER_CACHE"))
    #: One-thread CoACD child processes run at once; None: the CPUs this process may run on.
    collider_coacd_workers: Optional[int] = field(default=None, metadata=_knob("REALM_COLLIDER_COACD_WORKERS",
                                                                               _stripped_int))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> ColliderSettings:
        return _from_env(cls, env)


def collider_settings_or_env(settings: Optional[ColliderSettings]) -> ColliderSettings:
    "``settings``, or the environment's when None (read now, at the call)."
    return ColliderSettings.from_env() if settings is None else settings
