"""Engine probe knobs, read from the environment at call time, never at import (standard library only).

The field defaults ARE the benchmark values; every knob is an A/B probe left unset in benchmark runs.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Mapping, Optional

#: MuJoCo-Warp substeps per physics tick, both engines: 120 Hz ticks x 4 solve at 480 Hz (a mounted gripper may ask more).
NEWTON_SUBSTEPS = 4
#: Time constant [s] of every finger-coupling equality row on Newton: DROID's Robotiq linkage, the Dex1 mimic, a
#: swappable gripper's jaws (one value; at MuJoCo's 0.02 s the Robotiq linkage lags > 0.1 rad).
NEWTON_EQ_SOLREF = 0.004

#: Deepest penetration the MuJoCo solver is given [m] (realm/sim/newton_depth_cap.py).
DEPTH_CAP = 0.002

#: How the Newton velocity limit caps a mimic group (realm/sim/newton_velocity_limit.py); ``leader`` is the default.
MIMIC_MODES = ("leader", "exempt", "group")
MIMIC_MODE = "leader"


#: How the swappable grippers' jaws are driven on PhysX (realm/robots/grippers.py ``physx_jaw_mode``).
PHYSX_JAW_MODES = ("split", "free", "mimic")

#: Prefixes / names of the engine knobs; a set variable among them that no field owns is still recorded.
ENGINE_PREFIXES = ("REALM_NEWTON_", "REALM_COLLIDER_", "REALM_GRIPPER_", "REALM_MJWARP_", "REALM_PHYSX_")
ENGINE_NAMES = ("REALM_OVRTX_SETTINGS", "REALM_SHIPPED_ASSETS")

_OFF = ("off", "0", "none")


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


def _depth_cap(raw: str):
    raw = raw.strip().lower()
    if raw in _OFF:
        return None
    return float(raw) if raw else DEPTH_CAP


def _contact_gap(raw: str):
    if raw.lower() in ("authored", "off", "none", ""):
        return None
    gap = float(raw)
    if gap < 0.0:
        raise ValueError(f"contact gap must be >= 0, got {gap}")
    return gap


def _limit_solref(raw: str):
    return None if raw.lower() in ("off", "none", "") else float(raw)


def _mimic_mode(raw: str) -> str:
    value = raw.strip().lower()
    if value not in MIMIC_MODES:
        raise ValueError(f"REALM_NEWTON_VLIMIT_MIMIC must be one of {MIMIC_MODES}, got {value!r}")
    return value


def _jaw_mode(raw: str) -> str:
    if raw not in PHYSX_JAW_MODES:
        raise ValueError(f"REALM_GRIPPER_PHYSX={raw!r}: expected one of {PHYSX_JAW_MODES}")
    return raw


def _enabled(raw: str) -> bool:
    return raw.strip().lower() not in _OFF


def _optional_text(raw: str):
    return raw or None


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
    #: DROID's MuJoCo-Warp substeps (``NEWTON_SUBSTEPS``; the shared engine's probe is its own BIMAN_ knob).
    newton_substeps: int = field(default=NEWTON_SUBSTEPS, metadata=_knob("REALM_NEWTON_SUBSTEPS", int))
    newton_depth_cap: Optional[float] = field(default=DEPTH_CAP, metadata=_knob("REALM_NEWTON_DEPTH_CAP", _depth_cap))
    newton_pad_friction: bool = field(default=True, metadata=_knob("REALM_NEWTON_PAD_FRICTION", _enabled))
    newton_pad_solimp: bool = field(default=False, metadata=_knob("REALM_NEWTON_PAD_SOLIMP", _enabled))
    newton_vlimit_mimic: str = field(default=MIMIC_MODE, metadata=_knob("REALM_NEWTON_VLIMIT_MIMIC", _mimic_mode))
    newton_uniform_worlds: bool = field(default=True, metadata=_knob("REALM_NEWTON_UNIFORM_WORLDS", lambda raw: raw != "0"))
    #: Task-object joint-limit time constant [s] (realm/sim/articulation.py); None keeps Newton's mapping.
    newton_limit_solref: Optional[float] = field(default=0.004, metadata=_knob("REALM_NEWTON_LIMIT_SOLREF", _limit_solref))
    physx_self_copy: bool = field(default=False, metadata=_knob("REALM_PHYSX_SELF_COPY", lambda raw: raw == "1"))
    #: ``auto`` / ``off`` text as set (realm/assets/shipped.py ``shipped_mode`` interprets it).
    shipped_assets: str = field(default="auto", metadata=_knob("REALM_SHIPPED_ASSETS", lambda raw: raw.strip().lower()))
    #: Extra RenderProduct settings, ``type name=value`` items separated by ``;`` (parsed where they are applied).
    ovrtx_settings: str = field(default="", metadata=_knob("REALM_OVRTX_SETTINGS"))
    gripper_physx: str = field(default="split", metadata=_knob("REALM_GRIPPER_PHYSX", _jaw_mode))
    gripper_servo: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_SERVO", _optional_text))
    gripper_motor: str = field(default="dc", metadata=_knob("REALM_GRIPPER_MOTOR"))
    #: Pad contact margin [m] as text (None: the gripper's ``pad_margin``).
    gripper_pad_margin: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_PAD_MARGIN", _optional_text))
    gripper_mimic: bool = field(default=True, metadata=_knob("REALM_GRIPPER_MIMIC", lambda raw: raw != "0"))
    # run a swappable gripper on Newton although it is parked there (an experiment; realm.environments.availability)
    #: PhysX rate [Hz] of a robot with a mounted gripper (None: the gripper's ``physx_hz``).
    gripper_physx_hz: Optional[int] = field(default=None, metadata=_knob("REALM_GRIPPER_PHYSX_HZ", int))
    #: The shared-engine robots' physics tick on Newton [Hz] (probe); None keeps the profile's (120 Hz, as DROID).
    newton_physics_hz: Optional[int] = field(default=None, metadata=_knob("REALM_NEWTON_PHYSICS_HZ", int))
    #: Shared-engine pad contact time constant / friction as text (None: the gripper's own; realm/sim/newton_setup.py).
    gripper_pad_solref: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_PAD_SOLREF"))
    gripper_pad_friction: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_PAD_FRICTION"))
    #: PhysX friction combine of a mounted gripper's materials (average, min, multiply, max; None: its ``friction_combine``).
    gripper_friction_combine: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_FRICTION_COMBINE", _optional_text))
    #: PhysX compliant pad contact of a mounted gripper: spring stiffness [N/m] and damping [N s/m] as text
    #: (None: its ``pad_stiffness`` / ``pad_damping``; stiffness 0 turns it off).
    gripper_pad_stiffness: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_PAD_STIFFNESS", _optional_text))
    gripper_pad_damping: Optional[str] = field(default=None, metadata=_knob("REALM_GRIPPER_PAD_DAMPING", _optional_text))
    # DROID Newton tuning after reset (realm/sim/newton_setup.py), as text: "off"/"none" disables
    newton_eq_solref: Optional[str] = field(default=None, metadata=_knob("REALM_NEWTON_EQ_SOLREF"))
    newton_geom_solref: Optional[str] = field(default=None, metadata=_knob("REALM_NEWTON_GEOM_SOLREF"))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "EngineSettings":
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

    def require_defaults(self, diagnostic: bool, env: Optional[Mapping[str, str]] = None, extra=()) -> None:
        "Refuse a run with any engine knob set (``extra``: as :meth:`record`) unless it is a ``diagnostic`` run."
        record = self.record(env, extra)
        if not diagnostic and (record["non_default"] or record["other"]):
            raise ValueError(f"engine probe knobs set outside a diagnostic run: {record}")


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


def _optional_int(raw: str):
    return int(raw) if raw else None


@dataclass(frozen=True)
class RenderSettings:
    """Camera knobs of both engines (realm/sim/camera_rules.py, realm/sim/camera_stream.py, realm/sim/render_cfg.py)."""
    #: The gripper fisheyes' lens falloff and auto-exposure (``0`` turns them off).
    camera_photometry: bool = field(default=True, metadata=_knob("REALM_CAMERA_PHOTOMETRY", lambda raw: raw != "0"))
    #: JPEG quality of a round trip added to every gripper fisheye; None: none.
    camera_jpeg: Optional[int] = field(default=None, metadata=_knob("REALM_CAMERA_JPEG", _optional_int))
    #: Each camera's own clock and latency (``0``: live views).
    camera_stream: bool = field(default=True, metadata=_knob("REALM_CAMERA_STREAM", lambda raw: raw != "0"))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "RenderSettings":
        "The settings of ``env`` (default ``os.environ``); ``REALM_RENDER_SCALE`` is refused."
        if REMOVED_RENDER_SCALE in (os.environ if env is None else env):
            raise ValueError("REALM_RENDER_SCALE was removed; use the fixed defaults or --full-res")
        return _from_env(cls, env)


#: ``--full-res`` for a caller of ``evaluate()`` that passes no ``full_res`` (exported as ``1``).
FULL_RES_VARIABLE = "REALM_FULL_RES"


def full_res_or_env(full_res: Optional[bool], env: Optional[Mapping[str, str]] = None) -> bool:
    "``full_res`` when given, else whether ``REALM_FULL_RES`` is ``1`` in ``env`` (default ``os.environ``)."
    if full_res is not None:
        return bool(full_res)
    return (os.environ if env is None else env).get(FULL_RES_VARIABLE) == "1"


def render_settings_or_env(settings: Optional[RenderSettings]) -> RenderSettings:
    "``settings``, or the environment's when None (read now, at the call)."
    return RenderSettings.from_env() if settings is None else settings


def _collider_rules(raw: str) -> str:
    value = raw.strip().lower()
    return "off" if value in ("off", "0", "none") else "legacy" if value == "legacy" else "auto"


def _stripped_float(raw: str):
    return float(raw.strip()) if raw.strip() else None


def _stripped_int(raw: str):
    return int(raw.strip()) if raw.strip() else None


@dataclass(frozen=True)
class ColliderSettings:
    "The collider ladder's switches; not :class:`EngineSettings` fields, so a run records them as other variables."
    #: ``auto`` (the ladder), ``legacy`` (the earlier rules) or ``off`` (every asset as shipped).
    collider_rules: str = field(default="auto", metadata=_knob("REALM_COLLIDER_RULES", _collider_rules))
    #: Newton's hull / decomposition switch [m]; None: the ladder's ``NEWTON_PRECISE_MIN_DEPTH_M``.
    newton_precise_min_depth: Optional[float] = field(default=None, metadata=_knob(
        "REALM_NEWTON_PRECISE_MIN_DEPTH_M", _stripped_float))
    #: Cap on Newton's hull vertex count; None keeps the full hull.
    newton_hull_vertices: Optional[int] = field(default=None, metadata=_knob("REALM_NEWTON_HULL_VERTICES", _stripped_int))
    #: Disk cache of collider metrics and Newton's convex pieces (``~`` expanded where it is used); the first Newton
    #: build fills it, later builds reuse it, an empty directory regenerates (Containers.md#coacd-pins).
    collider_cache: str = field(default="~/.cache/realm/colliders", metadata=_knob("REALM_COLLIDER_CACHE"))
    #: One-thread CoACD child processes run at once; None: the CPUs this process may run on.
    collider_coacd_workers: Optional[int] = field(default=None, metadata=_knob("REALM_COLLIDER_COACD_WORKERS",
                                                                               _stripped_int))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ColliderSettings":
        return _from_env(cls, env)


def collider_settings_or_env(settings: Optional[ColliderSettings]) -> ColliderSettings:
    "``settings``, or the environment's when None (read now, at the call)."
    return ColliderSettings.from_env() if settings is None else settings


@dataclass(frozen=True)
class SharedEngineSettings:
    """Probe knobs of the shared engine's Newton scene (realm/sim/shared_backend.py, realm/sim/shared_scene.py)."""
    #: MuJoCo-Warp substeps instead of the robot's own; None keeps them.
    newton_substeps: Optional[int] = field(default=None, metadata=_knob("BIMAN_NEWTON_SUBSTEPS", int))
    #: One ground collider shared by every world on Newton (``BIMAN_GROUND=shared``) instead of one per env.
    shared_ground: bool = field(default=False, metadata=_knob("BIMAN_GROUND", lambda raw: raw == "shared"))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "SharedEngineSettings":
        return _from_env(cls, env)
