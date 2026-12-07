"""Shared-engine ``BIMAN_<FIELD>`` overrides in four frozen groups; defaults preserve the recorded rigs.

Snapshot once (``from_env``) and pass the object down; ``BimanualKnobs`` is an instance of every group.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from typing import Optional, get_type_hints

from realm.config.engine import NEWTON_EQ_SOLREF

#: Fields given as comma-separated floats in the environment, normalized to tuples.
_TUPLES = ("head_k", "look_gain_head", "look_gain_wrist")
#: Knobs whose code is gone (d2b, A47.2): kept as fields only because every shared plan records its ``configuration``
#: (dropping them would move every plan hash and refuse recorded plans); never read from the environment, so they stay
#: at their defaults, and not documented as variables.
RETIRED = ("grasp_trace", "phys_audit")


class _Knobs:
    def __post_init__(self):
        for name in _TUPLES:
            value = getattr(self, name, None)
            if value is not None:
                object.__setattr__(self, name, tuple(value))

    @classmethod
    def from_env(cls, environ=None):
        "This group's knobs from ``BIMAN_<FIELD>`` variables (``os.environ`` by default); unset or empty: default."
        environ = os.environ if environ is None else environ
        types = get_type_hints(cls)
        csv = lambda value: tuple(float(v) for v in value.split(","))
        parsers = {bool: lambda v: v == "1", tuple: csv, Optional[tuple]: csv,
                   Optional[float]: float}
        values = {}
        for field in fields(cls):
            if field.name in RETIRED:
                continue
            value = environ.get("BIMAN_" + field.name.upper())
            if value:
                kind = types[field.name]
                values[field.name] = parsers.get(kind, kind)(value)
        return cls(**values)

    def as_dict(self):
        return {key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()}

    def _group(self, group):
        return group(**{f.name: getattr(self, f.name) for f in fields(group)})


@dataclass(frozen=True)
class PlanKnobs(_Knobs):
    "What the planner reads: they change the task's objects, and so the plan (recorded in its ``configuration``)."
    asset_swap: str = ""
    artic_scale: str = "uniform"
    object_scale: str = ""
    block_size: Optional[float] = None


@dataclass(frozen=True)
class RobotKnobs(_Knobs):
    "The rig, its contacts and the scene physics."
    finger_overdrive: float = 0.005
    finger_mimic: bool = True
    finger_effort: float = 40.0
    #: Newton: keep the Dex1 mimic joints as equality rows with time constant [s]; off, the pair slides 2-4 cm.
    newton_finger_mimic: bool = True
    newton_eq_solref: float = NEWTON_EQ_SOLREF   # the one coupling time constant (realm.config.engine)
    #: Newton: also drive the mimic follower with the leader's PD (False: the PhysX arrangement, less chatter).
    newton_driven_followers: bool = False
    #: Newton: Dex1 finger drive damping [N s/m] in place of the PhysX-fitted 94, for experiments (None: 94).
    newton_finger_kd: Optional[float] = None
    #: "nominal" (armature, no friction), "g1d_sysid" (g1_spec.G1D_SYSID; G1: shared joints) or "g1d_sysid_all".
    arm_dynamics: str = "nominal"
    torso_pitch: float = 0.0
    self_collide: bool = False
    table_z: Optional[float] = None
    friction_corr: float = 0.00625
    bounce: float = 0.01
    contact_last: bool = True
    torsion: float = 0.0
    belt_speed: Optional[float] = None
    pad_compliant: float = 0.0
    pad_combine: float = 3.0
    pad_damping: float = 50.0
    hinge_friction: Optional[float] = None
    #: Unread; recorded in plans; removed with the next all-plan change. This and the next four are the scripted
    #: expert's drive knobs (branch wip-experts); every plan records ``knobs.as_dict()``.
    expert_speed: float = 1.0
    expert_close: float = 0.0
    expert_teleop: str = ""
    expert_teleop_fallback: bool = False
    expert_rest: str = ""


@dataclass(frozen=True)
class RenderKnobs(_Knobs):
    "Cameras and the look."
    head_k: Optional[tuple] = None
    cam_crop: bool = False
    head_stereo: bool = False
    look: str = ""
    look_gain_head: tuple = (0.755, 0.786, 0.820)
    look_gain_wrist: tuple = (0.676, 0.671, 0.670)
    rendermode: str = ""
    aa: str = ""


@dataclass(frozen=True)
class DebugKnobs(_Knobs):
    "Traces, audits and asset downloads."
    auto_download: bool = True
    grasp_trace: int = 0       # retired (RETIRED)
    phys_audit: bool = False   # retired (RETIRED)
    rubric_trace: int = 0


@dataclass(frozen=True)
class BimanualKnobs(DebugKnobs, RenderKnobs, RobotKnobs, PlanKnobs):
    "Every knob group, flat: the snapshot a robot carries and a plan records as ``configuration``."

    @property
    def plan(self) -> PlanKnobs:
        return self._group(PlanKnobs)

    @property
    def robot(self) -> RobotKnobs:
        return self._group(RobotKnobs)

    @property
    def render(self) -> RenderKnobs:
        return self._group(RenderKnobs)

    @property
    def debug(self) -> DebugKnobs:
        return self._group(DebugKnobs)


@dataclass(frozen=True)
class ClientSettings:
    "Policy-client diagnostics and A/B overrides; not part of a plan's ``configuration``."
    a0_ready_x: Optional[float] = None  # REALM_A0_READY_X [m]: AIRoA-0's ready pose ahead of the root (None: READY_X)
    a0_ready_y: Optional[float] = None  # REALM_A0_READY_Y [m]: its tips' |y| (None: READY_TIP_Y)
    a0_trace: bool = False  # REALM_A0_TRACE: print each AIRoA-0 chunk's request and IK error
    unifolm_dump: str = ""  # UNIFOLM_DUMP: path env 0's UnifoLM queries are saved to ("": none)
    yubi_contrast: Optional[float] = None  # REALM_YUBI_CONTRAST: YUBI-Real2Sim image contrast (None: per checkpoint)
    yubi_ik_step: Optional[float] = None  # REALM_YUBI_IK_STEP [rad]: joint motion cap per 10 Hz row (None: none)
    yubi_position_first: bool = True  # REALM_YUBI_IK_POSITION_FIRST=0: no position-first IK fallback
    yubi_ready_x: Optional[float] = None  # REALM_YUBI_READY_X [m]: the start ahead of the torso (None: the task's)
    yubi_dump: str = ""  # REALM_YUBI_DUMP: directory the first queries' policy images and state go to ("": none)
    yubi_trace: bool = False  # REALM_YUBI_TRACE: one line per query (hands, targets, IK error, jaws)
    # REALM_ABC_PROMPT: the prompt ABC-DiT is sent instead of each episode's ("": the episode's). ABC's single-task
    # sim finetunes train under a prompt of their own (abc_sim/README.md: ``sim put the plastic bottles in the bin``).
    abc_prompt: str = ""
    abc_dump: str = ""  # REALM_ABC_DUMP: directory env 0's first ABC-DiT query views are saved to ("": none)

    @classmethod
    def from_env(cls, environ=None):
        "The settings from their environment variables (``os.environ`` by default)."
        environ = os.environ if environ is None else environ
        x, y = environ.get("REALM_A0_READY_X"), environ.get("REALM_A0_READY_Y")
        def number(name):
            value = environ.get(name)
            return None if value in (None, "") else float(value)

        return cls(a0_ready_x=None if x is None else float(x), a0_ready_y=None if y is None else float(y),
                   a0_trace=bool(environ.get("REALM_A0_TRACE")), unifolm_dump=environ.get("UNIFOLM_DUMP", ""),
                   yubi_contrast=number("REALM_YUBI_CONTRAST"), yubi_ik_step=number("REALM_YUBI_IK_STEP"),
                   yubi_position_first=environ.get("REALM_YUBI_IK_POSITION_FIRST", "1") != "0",
                   yubi_ready_x=number("REALM_YUBI_READY_X"), yubi_dump=environ.get("REALM_YUBI_DUMP", ""),
                   yubi_trace=bool(environ.get("REALM_YUBI_TRACE")),
                   abc_prompt=environ.get("REALM_ABC_PROMPT", ""), abc_dump=environ.get("REALM_ABC_DUMP", ""))


#: Scene overrides the command line takes as flags and exports as ``BIMAN_<NAME>`` (plan-affecting: a plan records
#: them in its ``configuration``).
SCENE_OVERRIDES = ("table_z", "torso_pitch", "block_size", "object_scale", "head_k")


def export_scene_overrides(values: dict, environ=None) -> None:
    "Export each override of ``values`` that is not None as ``BIMAN_<NAME>`` (``os.environ`` by default)."
    environ = os.environ if environ is None else environ
    for name in SCENE_OVERRIDES:
        if values.get(name) is not None:
            environ["BIMAN_" + name.upper()] = str(values[name])
