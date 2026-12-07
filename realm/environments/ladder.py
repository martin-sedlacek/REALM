"""The one scoring ladder of both engines: the stage checks, the per-env reference and the ladder walk.

A stage check reads three things: the step's inputs from an engine's adapter (:class:`Inputs`; DROID's Franka
gripper: ``realm.environments.scoring.DroidInputs``, the G1 / G1D / Unitree / YAM hands:
``realm.environments.shared_scoring.LinkContactInputs``), the env's :class:`Reference` and the task's :class:`Rules`.
Positions are in one frame per engine, quaternions xyzw. The stage table is ``config/tasks/task_progressions.yaml``.
A wave is scored by one :class:`WaveScorer` (``scoring.droid_scorer``, ``bimanual.rubric.shared_scorer``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from realm.config.io import load_yaml
from realm.config.shared import (
    CONTAINER_RIM_MARGIN,
    CONTAINER_WALL_MARGIN,
    EITHER_WAY_JOINT_TASK_TYPES,
    JOINT_MOVE_TASK_TYPES,
    JOINT_MOVE_THRESHOLD,
    JOINT_STAGE_THRESHOLDS,
    LIFT_LARGE_THRESHOLDS,
    LIFT_SLIGHT_THRESHOLDS,
    MOVE_CLOSE_DISTANCE,
    MOVE_JOINT_THRESHOLDS,
    ON_TOP_Z_TOL,
    POUR_MIN_TILT_DEG,
    PUSH_LIFTED_THRESHOLDS,
    PUSH_THRESHOLDS,
    REACH_BY_TOUCH_TASK_TYPES,
    REST_SPEED_MPS,
    SUPPORT_TOL_FRACTION,
    SUPPORT_TOL_MAX,
    SUPPORT_TOL_MIN,
    UPRIGHT_MAX_TILT_DEG,
)
from realm.environments import predicates as P
from realm.environments.utils import TASK_PROGRESSIONS_PATH
from realm.geometry import quat_to_matrix_xyzw
from realm.performance import Timings

POUR_LIFT_THRESHOLD = 0.09
#: MOVE_CLOSE_XY and POUR: the main object's centre within this table-plane distance (m) of the target's.
POUR_MOVE_CLOSE_XY_DIST = 0.125
POUR_MIN_PARTICLES = 15  # REALM's POUR_LIQUID_MIN_PARTICLES
POUR_MIN_FRACTION = 0.10
#: HUNG: the main object's bottom must be this far (m) above the table top.
HUNG_CLEARANCE_M = 0.025
#: PYRAMID tolerances (m): top block's seat below the bottom tops, its centre offset, the bottom blocks' spread.
PYRAMID_SEAT_M = 0.03
PYRAMID_CENTRE_M = 0.06
PYRAMID_SPREAD_M = 0.15
#: CAPPED: cap position tolerance (m; ``rubric.cap_tol`` overrides) and long-axis tilt (deg).
CAP_TOL_M = 0.012
CAP_MAX_TILT_DEG = 15
#: Stages that test where an object rests (``placed``: the geometry before the stage's hold completes).
PLACEMENT_STAGES = ("PLACE_INTO", "PLACE_ONTO", "ON_TARGET", "PLACE_ALL", "PYRAMID", "ARRANGED")
#: LIFT_* stage -> (distance moved, height gained) for predicates.lifted_off.
LIFT_THRESHOLDS = {
    "LIFT_SLIGHT": LIFT_SLIGHT_THRESHOLDS,
    "LIFT_LARGE": LIFT_LARGE_THRESHOLDS,
    "LIFT_POUR": (0.05, POUR_LIFT_THRESHOLD),
}

#: ``check(stage, pending) -> (N,) bool`` for the whole wave; only the ``pending`` rows are read.
StageCheck = Callable[[str, np.ndarray], np.ndarray]


@functools.lru_cache(maxsize=None)
def stage_lists() -> dict:
    "task_type -> stage names of the one stage table, read on first use; callers copy before mutating."
    return load_yaml(Path(TASK_PROGRESSIONS_PATH).read_text())


class StageLadder:
    """Hold counters, the first-incomplete rule and the done matrix for N envs and K stages."""

    def __init__(self, stage_names: Sequence[str], holds: Mapping[str, int] | None = None,
                 lift_requires_grasp: bool = False):
        self.stage_names = tuple(stage_names)
        holds = holds or {}
        self.holds = tuple(holds.get(stage, 1) for stage in self.stage_names)
        self.needs_grasp = tuple(lift_requires_grasp and stage.startswith("LIFT") for stage in self.stage_names)
        self.reset(0)

    def reset(self, num_envs: int) -> None:
        shape = (num_envs, len(self.stage_names))
        self.done = np.zeros(shape, bool)
        self.hold = np.zeros(shape, int)

    def advance(self, check: StageCheck, grasped: Callable[[], np.ndarray] | None = None) -> np.ndarray:
        """One update of each env's pending stages in order (``grasped`` gates LIFT_*); a copy of the done matrix."""
        active = np.ones(len(self.done), bool)
        first = int(np.cumprod(self.done.all(axis=0)).sum())
        for k in range(first, len(self.stage_names)):
            stage = self.stage_names[k]
            pending = active & ~self.done[:, k]
            if pending.any():
                ok = check(stage, pending)
                if self.needs_grasp[k]:
                    ok = ok & grasped()
                self.hold[pending, k] = np.where(ok[pending], self.hold[pending, k] + 1, 0)
                self.done[pending, k] = self.hold[pending, k] >= self.holds[k]
            active &= self.done[:, k]
            if not active.any():
                break
        return self.done.copy()

    def completed(self) -> np.ndarray:
        "(N,) stages done before the first incomplete one."
        return np.cumprod(self.done, axis=1).sum(axis=1)

    def progress(self) -> np.ndarray:
        "(N,) completed stages / K: exactly 1.0 once the last stage is done."
        return self.completed() / len(self.stage_names)

    def first_incomplete(self, env: int) -> str | None:
        return next((stage for stage, done in zip(self.stage_names, self.done[env]) if not done), None)

    def complete(self, rows: np.ndarray) -> None:
        "Every stage of ``rows`` done: a task-level success (:class:`TaskSuccess`) completes the ladder."
        self.done[rows] = True


class Inputs:
    """What one control step of N envs gives the checks; an engine's adapter implements what its robot reads.

    ``PROVIDES`` names the input groups an adapter can give (see :data:`STAGE_INPUTS`); a method outside them
    raises. ``name`` defaults to the main object."""

    PROVIDES: frozenset = frozenset()
    num_envs: int
    main_name: str | None = None
    target_name: str | None = None

    def _absent(self, what):
        raise NotImplementedError(f"{type(self).__name__} reads no {what}")

    def touching(self, name=None) -> np.ndarray:
        "(N,) some robot link in contact with ``name`` (group ``contact``)."
        self._absent("contact")

    def grasped(self, name=None) -> np.ndarray:
        "(N,) ``name`` held by some hand (group ``contact``)."
        self._absent("contact")

    def hand_grasps(self, name=None) -> np.ndarray:
        "(N, H) ``name`` held, per hand (group ``hands``)."
        self._absent("hands")

    def finger_points(self) -> np.ndarray:
        "(N, K, 3) the points REACH measures from (group ``fingers``)."
        self._absent("fingers")

    def main_position(self) -> np.ndarray:
        "(N, 3) the main object's position (group ``main``)."
        self._absent("main")

    def main_quat(self) -> np.ndarray:
        "(N, 4) the main object's orientation, xyzw (group ``main``)."
        self._absent("main")

    def target_position(self) -> np.ndarray | None:
        "(N, 3) the target's position, None without a target (group ``target``)."
        self._absent("target")

    def main_box(self) -> np.ndarray:
        """(N, 2, 3) the main object's box, (min, max): the world box of its geometry (both engines; the planned
        extent turned with the body only where no geometry is read), so its bottom is the real lowest point
        (group ``boxes``)."""
        self._absent("boxes")

    def main_centre(self) -> np.ndarray:
        "(N, 3) the middle of the main object's box (group ``boxes``)."
        box = self.main_box()
        return (box[..., 0, :] + box[..., 1, :]) / 2

    def main_bottom(self) -> np.ndarray | None:
        "(N,) the main object's box bottom when these inputs read its box (the LIFT_* reference), else None."
        return None

    def target_box(self) -> np.ndarray:
        "(N, 2, 3) the target's box (group ``boxes``)."
        self._absent("boxes")

    def position(self, name) -> np.ndarray:
        "(N, 3) any task object's position (group ``named``)."
        self._absent("named")

    def rotation(self, name) -> np.ndarray:
        "(N, 3, 3) any task object's rotation matrix (group ``named``)."
        self._absent("named")

    def box(self, name) -> np.ndarray:
        "(N, 2, 3) any task object's box (group ``named``)."
        self._absent("named")

    def finger_touching(self, name) -> np.ndarray:
        "(N,) some finger link of some hand in contact with ``name`` (group ``contact``)."
        self._absent("contact")

    def supported(self) -> np.ndarray:
        "(N,) the main object's own sensor touches the target (group ``support``)."
        self._absent("support")

    def touches_target(self, name) -> np.ndarray:
        "(N,) object ``name``'s own sensor touches its ``rubric.success`` target (group ``support``)."
        self._absent("support")

    def table_height(self) -> np.ndarray:
        "(N,) the table top under each env, in the boxes' frame (group ``table``)."
        self._absent("table")

    def openness(self) -> np.ndarray:
        "(N,) the articulated object's openness, 0 closed, 1 open (group ``openness``)."
        self._absent("openness")

    def target_frame(self) -> tuple:
        "((N, 3) the target's box centre, (N, 4) its box frame's orientation xyzw) (group ``frame``)."
        self._absent("frame")

    def target_interior(self) -> tuple:
        "The target's ``interior.stack``: (N, 3) extents, (N, n, n) heights, (N,) measured (group ``frame``)."
        self._absent("frame")

    def target_rest(self) -> np.ndarray:
        """(N, 4) the frame the target's interior is read in, in its body frame (xyzw; ``interior.rests``): the
        identity unless the plan lays the target on its side. Inputs that read no rest frame keep the body frame."""
        return np.tile([0.0, 0.0, 0.0, 1.0], (len(self.target_interior()[0]), 1))

    def switch(self) -> tuple:
        "(value (N,), threshold, below): the switch reads on past ``threshold`` (group ``switch``)."
        self._absent("switch")

    def fluid(self) -> tuple:
        "((N,) particles in the target, (N,) in the source) (group ``fluid``)."
        self._absent("fluid")

    def pour_need(self) -> float:
        "Particles the target must hold (group ``fluid``)."
        self._absent("fluid")

    def reads_openness(self) -> bool:
        "Whether :meth:`openness` reads a joint on these inputs (the reference keeps it)."
        return "openness" in self.PROVIDES


@dataclass
class Reference:
    """Per-env ladder memory: the main's reference pose (xyzw) and openness, the pour source count, PUSH's flag.

    An openness of NaN is unknown (DROID: the planner gave none and no joint was read), and a check that needs it
    refuses, unless ``nan_openness_read`` says a NaN is a reading (it then fails every comparison)."""

    pos0: np.ndarray | None
    quat0: np.ndarray | None
    openness0: np.ndarray | None
    captured: np.ndarray
    was_lifted: np.ndarray
    source0: np.ndarray | None = None
    nan_openness_read: bool = False
    #: (N,) the main object's box bottom (LIFT_*); None when the inputs read no main box.
    bottom0: np.ndarray | None = None
    #: (N, 3) the main object's position at the last ladder update, in its target's frame, and (N,) its speed relative
    #: to the target since the one before (m/s; NaN until two updates were seen, ``Scorer.advance``): the placements'
    #: at-rest term.
    last_pos: np.ndarray | None = None
    speed: np.ndarray | None = None

    @classmethod
    def blank(cls, planned_openness: np.ndarray) -> "Reference":
        n = len(planned_openness)
        return cls(pos0=np.zeros((n, 3)), quat0=np.zeros((n, 4)), openness0=np.array(planned_openness, float),
                   captured=np.zeros(n, bool), was_lifted=np.zeros(n, bool), bottom0=np.zeros(n),
                   last_pos=np.full((n, 3), np.nan), speed=np.full(n, np.nan))

    @classmethod
    def read(cls, x: Inputs) -> "Reference":
        "Every env's reference as ``x`` reads it (the shared robots, at reset): a NaN openness is a reading."
        main, n = x.main_name is not None, x.num_envs
        return cls(pos0=x.main_position() if main else None, quat0=x.main_quat() if main else None,
                   openness0=x.openness() if x.reads_openness() else None, captured=np.ones(n, bool),
                   was_lifted=np.zeros(n, bool), source0=x.fluid()[1] if "fluid" in x.PROVIDES else None,
                   nan_openness_read=True, bottom0=x.main_bottom() if main else None,
                   last_pos=np.full((n, 3), np.nan), speed=np.full(n, np.nan))

    def require(self, pending: np.ndarray) -> "Reference":
        if not self.captured[pending].all():
            raise ValueError("reference pose not captured: capture_reference() or update() first")
        return self

    def bottoms(self, pending: np.ndarray) -> np.ndarray:
        "(N,) the main object's reference box bottom (LIFT_*)."
        if self.bottom0 is None or not self.captured[pending].all():
            raise ValueError("reference box bottom not captured: the inputs read no main box at reset")
        return self.bottom0

    def initial_openness(self, pending: np.ndarray) -> np.ndarray:
        if not self.nan_openness_read and np.isnan(self.openness0[pending]).any():
            raise ValueError("drawer initial openness unknown: reset() with a state first")
        return self.openness0


@dataclass(frozen=True)
class Rules:
    """A task's scoring rules: its type and stages, its ``rubric:`` options, holds and the LIFT grasp gate."""

    task_type: str
    stages: tuple
    opts: Mapping = field(default_factory=dict)
    holds: Mapping = field(default_factory=dict)
    lift_requires_grasp: bool = False
    #: The control rate (Hz) the ladder is updated at (the at-rest speed); 0: unknown.
    control_hz: float = 0.0


#: The holds of every robot, in seconds: the final stage, HUNG. A task's ``rubric:`` overrides either
#: (``stage_hold_steps: {stage: steps}``, ``hang_hold_steps``), in steps at HOLD_STEPS_HZ.
FINAL_HOLD_S = 0.5
HANG_HOLD_S = 3.0
HOLD_STEPS_HZ = 30
#: Sim time (s) an env's views may stay blank (every view, or one while the others render) before the env ends
#: BLANK_FRAMES (``realm.sim.camera_rules.check_blank``; at least two captures in a row).
BLANK_FRAMES_S = 2.0


def hold_steps(seconds: float, control_hz: float) -> int:
    "Control steps a hold of ``seconds`` takes at ``control_hz``: ceil(seconds x rate), at least 1 (15 Hz: 0.5 s is 8)."
    return max(1, math.ceil(round(seconds * control_hz, 9)))


def task_rules(task_type: str, stages: Sequence[str], opts: Mapping | None, control_hz: float) -> Rules:
    """A task's :class:`Rules` from the one hold table and its ``rubric:`` options; the LIFT grasp gate is on unless
    ``rubric.lift_requires_grasp`` is false. A ``rubric.success`` (:class:`TaskSuccess`) scores the last stage at one
    instant: no hold."""
    opts = dict(opts or {})
    seconds = {stage: steps / HOLD_STEPS_HZ for stage, steps in (opts.get("stage_hold_steps") or {}).items()}
    seconds.setdefault(stages[-1], FINAL_HOLD_S)
    if "HUNG" in stages:
        seconds["HUNG"] = opts["hang_hold_steps"] / HOLD_STEPS_HZ if "hang_hold_steps" in opts else HANG_HOLD_S
    if opts.get("success"):
        seconds[stages[-1]] = 0.0
    holds = {stage: hold_steps(value, control_hz) for stage, value in seconds.items()}
    return Rules(task_type, tuple(stages), opts, holds, bool(opts.get("lift_requires_grasp", True)), float(control_hz))


#: ``check(inputs, reference, rules, pending) -> (N,) bool``.
Check = Callable[[Inputs, Reference, Rules, np.ndarray], np.ndarray]


def _held(x: Inputs, name=None):
    return np.asarray(x.grasped(name))


def _reach(x, ref, r, pending):
    touch = x.touching()
    if r.task_type in REACH_BY_TOUCH_TASK_TYPES:
        return touch
    return P.reach(x.finger_points(), x.main_position(), touch)


def _grasp_both(x, ref, r, pending):
    "Both hands hold the main object (each with both fingers in contact): a two-handed grasp."
    hands = x.hand_grasps()
    return (hands.shape[-1] == 2) & hands.all(axis=-1)


def _lift(stage):
    thresholds = LIFT_THRESHOLDS[stage]

    def check(x, ref, r, pending):
        ref = ref.require(pending)
        return P.lifted_off(x.main_box()[..., 0, 2], ref.bottoms(pending), x.main_position(), ref.pos0, *thresholds)
    return check


def _rotated(x, ref, r, pending):
    "ROTATED: the table-plane heading change (predicates.heading_delta)."
    return P.rotated(x.main_quat(), ref.require(pending).quat0)


def _push(x, ref, r, pending):
    """Moved without being lifted since the reference: a lift poisons PUSH for the episode."""
    pos0 = ref.require(pending).pos0
    position = x.main_position()
    push = P.lift_and_distance(position, pos0, *PUSH_THRESHOLDS)
    lifted = P.lift_and_distance(position, pos0, *PUSH_LIFTED_THRESHOLDS)
    ref.was_lifted |= lifted & pending
    return push & x.touching() & ~ref.was_lifted


def _target_position(x, r):
    target = x.target_position()
    if target is None:
        raise ValueError(f"{r.task_type}: MOVE_CLOSE needs a target object")
    return target


def _move_close(x, ref, r, pending):
    p = x.main_position()
    if r.opts.get("move_close_to") == "aabb":  # distance to the target's box, not its origin
        box = x.target_box()
        return P.within(p, np.clip(p, box[..., 0, :], box[..., 1, :]), MOVE_CLOSE_DISTANCE)
    return P.within(p, _target_position(x, r), MOVE_CLOSE_DISTANCE)


def _move_close_xy(x, ref, r, pending):
    return P.within(x.main_position()[..., :2], _target_position(x, r)[..., :2], POUR_MOVE_CLOSE_XY_DIST)


def _placement_where(stage, x, r):
    """Where PLACE_INTO / PLACE_ONTO find the main object, before support and release: PLACE_INTO in the target's own
    frame (:func:`_in_target`) unless ``rubric.place_check: on``; PLACE_ONTO (and ``on``) on the target's box top, except
    on a target whose box top is not its surface (a measured dish, or one the plan lays on its side): there on its
    surface, :func:`_on_surface` in the rest frame."""
    mode = r.opts.get("place_check")
    if stage == "PLACE_INTO" and mode != "on":
        return _in_target(x)
    tbox, mbox = x.target_box(), x.main_box()
    wall = CONTAINER_WALL_MARGIN if stage == "PLACE_INTO" else 0.0
    on = P.on_top_aabb(mbox[..., 0, :], x.main_centre(), tbox[..., 0, :], tbox[..., 1, :], margin=wall)
    if stage == "PLACE_ONTO":
        surface = _surface_targets(x)
        if surface.any():
            centre, quat = _rest_frame(x)
            on = np.where(surface, _on_surface(x, centre, quat) & P.upright(quat, UPRIGHT_MAX_TILT_DEG), on)
    return on & x.supported() if mode == "on" else on


def _rest_frame(x):
    """((N, 3) centre, (N, 4) xyzw) the target's frame its interior is read in: its body frame turned by
    ``Inputs.target_rest`` (``interior.rest_rotation``); bit-identical to ``target_frame`` for an identity rest."""
    centre, quat = x.target_frame()
    rest = np.asarray(x.target_rest(), float)
    identity = np.all(rest == np.array([0.0, 0.0, 0.0, 1.0]), axis=-1)
    if identity.all():
        return centre, quat
    turned = (Rotation.from_quat(np.asarray(quat, float).reshape(-1, 4)) * Rotation.from_quat(rest)).as_quat()
    return centre, np.where(identity[:, None], quat, turned)


def _surface_targets(x) -> np.ndarray:
    """(N,) a target whose box top is not where things rest on it: laid on its side by the plan
    (``interior.rest_rotation``), or measured. Measured is data, not a list here: ``interior.interior_of`` marks a
    target measured when its profile key has a ``containers`` row in ``config/objects/top_profiles.yaml`` (written by
    ``tooling/placement/top_profiles.py``: a basin at least ``min_basin_depth_m`` deep over ``min_basin_area`` of the
    footprint) and its planned scale is at least CONTAINER_SCALE_MARGIN x that row's ``open_above_scale``."""
    rest = np.asarray(x.target_rest(), float)
    return np.asarray(x.target_interior()[2], bool) | ~np.all(rest == np.array([0.0, 0.0, 0.0, 1.0]), axis=-1)


def _on_surface(x, centre, quat):
    """On the target's surface (PLACE_INTO's "on its top", P8 S1): the whole footprint over its plan view, the surface
    under it flat (within the support tolerance of the object) and the bottom level with it (ON_TOP_Z_TOL)."""
    extent, heights, _ = x.target_interior()
    mbox = x.main_box()
    feet = P.footprint(mbox)
    low, high = P.surface_under(feet, centre, quat, extent, heights)
    height = mbox[:, 1, 2] - mbox[:, 0, 2]
    flat = (high - low) <= np.clip(SUPPORT_TOL_FRACTION * height, SUPPORT_TOL_MIN, SUPPORT_TOL_MAX)
    return (P.covered(feet, centre, quat, extent, heights) & flat
            & P.resting_on(mbox[:, 0, 2], (high, high), 0.0, fraction=0.0, low=ON_TOP_Z_TOL, high=ON_TOP_Z_TOL))


def _in_target(x):
    """PLACE_INTO's containment (P8 S1): inside the target's cavity (its measured interior, else its own box), or on
    its top (:func:`_on_surface`), so an object hanging over a rim is neither; both in the target's rest frame (its
    own frame unless the plan lays it on its side), the target upright (UPRIGHT_MAX_TILT_DEG)."""
    centre, quat = _rest_frame(x)
    extent, heights, measured = x.target_interior()
    point = x.main_centre()
    on = _on_surface(x, centre, quat)
    return (P.in_cavity(point, centre, quat, extent, heights, measured) | on) & P.upright(quat, UPRIGHT_MAX_TILT_DEG)


def _supported(x):
    """Support by the target (P8 S2): the main object's own sensor touches the target (where an engine reads it), or
    its bottom rests on the target's surface under it within a tolerance scaled to its height, the target upright,
    both in its rest frame. An unmeasured target (its own box) has two such surfaces: its top and, open as PLACE_INTO
    reads it, its floor."""
    centre, quat = _rest_frame(x)
    extent, heights, measured = x.target_interior()
    mbox = x.main_box()
    bottom, height = mbox[:, 0, 2], mbox[:, 1, 2] - mbox[:, 0, 2]
    level = P.resting_on(bottom, P.surface_under(P.footprint(mbox), centre, quat, extent, heights), height)
    floor = np.asarray(centre, float)[:, 2] - _up_z(quat) * np.asarray(extent, float)[:, 2] / 2
    level = level | (~np.asarray(measured, bool) & P.resting_on(bottom, (floor, floor), height))
    touch = np.asarray(x.supported(), bool) if "support" in x.PROVIDES else False
    return (level & P.upright(quat, UPRIGHT_MAX_TILT_DEG)) | touch


def _up_z(quat_xyzw):
    "(N,) the z component of the body z axis (xyzw)."
    q = np.asarray(quat_xyzw, float)
    return 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)


def _at_rest(ref):
    """At rest (placements): the main object's centre moved slower than REST_SPEED_MPS relative to its target since the
    last ladder update; a speed not measured (the first update after a reset, a single snapshot) does not refuse."""
    speed = None if ref is None else ref.speed
    if speed is None:
        return True
    with np.errstate(invalid="ignore"):
        return ~(np.asarray(speed, float) > REST_SPEED_MPS)


#: PLACE_INTO / PLACE_ONTO without the release: ``(inputs, rules) -> (N,)`` what ``WaveScorer.placed`` reads.
PLACEMENT_GEOMETRY = {stage: (lambda x, r, stage=stage: _placement_where(stage, x, r) & _supported(x))
                      for stage in ("PLACE_INTO", "PLACE_ONTO")}


def _placement(stage):
    """PLACE_INTO / PLACE_ONTO: where the object is (:func:`_placement_where`; ``rubric.place_check`` varies it),
    supported by the target (:func:`_supported`) and released: no robot link in contact with it
    (``predicates.released``), not merely "not grasped". The stage's hold counts consecutive such steps, so the final
    hold runs from the release: placement credit requires the object to be free of the robot and supported by the
    target for the whole hold."""
    def check(x, ref, r, pending):
        return _placement_where(stage, x, r) & _supported(x) & P.released(x.touching()) & _at_rest(ref)
    return check


def _upright(x, ref, r, pending):
    return P.upright(x.main_quat()) & ~_held(x)


def _on_target(x, ref, r, pending):
    """push_to / place_on_mark: main origin over the target footprint (+ ``rubric.target_margin`` m), released."""
    box = x.target_box()
    grow = float(r.opts.get("target_margin", 0.0))
    return P.in_footprint(x.main_position(), box[..., 0, :], box[..., 1, :], margin=-grow) & ~_held(x)


def placed_named(x: Inputs, rules: Rules, placement) -> np.ndarray:
    """One ``rubric.placements`` entry [object, target(, inside | on)], released: ``on`` on top, else sunk into."""
    obj, target = placement[0], placement[1]
    mode = placement[2] if len(placement) > 2 else rules.opts.get("place_check", "inside")
    tbox, obox = x.box(target), x.box(obj)
    lo, hi, olo = tbox[..., 0, :], tbox[..., 1, :], obox[..., 0, :]
    centre = (olo + obox[..., 1, :]) / 2
    if mode == "on":
        placed = P.on_top_aabb(olo, centre, lo, hi)
    else:
        placed = P.sunk_into(olo, centre, lo, hi, rim=float(rules.opts.get("rim_margin", CONTAINER_RIM_MARGIN)))
    return P.placed_into(False, placed, _held(x, obj))


def _place_all(x, ref, r, pending):
    "PLACE_ALL and ARRANGED: every ``rubric.placements`` entry holds."
    placed = np.ones(x.num_envs, bool)
    for placement in r.opts["placements"]:
        placed &= placed_named(x, r, placement)
    return placed


def _yubi_eval(x, ref, r, pending):
    """YUBI_EVAL: YUBI-Real2Sim's headline success (airoa-org/yubi-real2sim c1d5d41 robosuite_env/tasks/success),
    ``rubric.yubi`` with the geometry scripts/build_yubi_real2sim_assets.py measures with YUBI-Real2Sim's own code.

    cup_on_plate (cup_on_plate.py ``resting_on_plate``): the cup touches the plate (the main object's contact sensor
    on the target), its middle (box centre) lies over the plate disc (``plate_radius`` + ``slack`` from the plate's
    axis), and its lowest point is not below the plate's floor (``plate_floor`` - ``plane_tol``, along the plate's
    normal; the Flat release's ``cup_above_plate_test: lowest``). Any orientation; no release.
    box_pack (box_pack.py, ``into_box``): the object's origin inside the box's cavity (``cavity`` lo / hi in the box
    frame, the plan ``margin`` inside its walls) with no robot link touching it; latched by the ladder, as
    YUBI-Real2Sim latches the first release in the box. Its box-left-the-table failure is not checked."""
    yubi = r.opts["yubi"]
    main, target = x.main_name, x.target_name
    if yubi["kind"] == "cup_on_plate":
        R, p = x.rotation(target), x.position(target)
        n = R[:, :, 2]
        box = x.box(main)
        centre = (box[:, 0] + box[:, 1]) / 2
        offset = centre - p
        planar = offset - np.einsum("ni,ni->n", offset, n)[:, None] * n
        over = np.linalg.norm(planar, axis=1) <= yubi["plate_radius"] + yubi.get("slack", 0.003)
        corners = np.stack([np.stack([box[:, i, 0], box[:, j, 1], box[:, k, 2]], axis=1)
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)], axis=1)
        lowest = np.einsum("nki,ni->nk", corners - p[:, None], n).min(axis=1)
        above = lowest >= yubi["plate_floor"] - yubi.get("plane_tol", 0.002)
        return np.asarray(x.supported(), bool) & over & above
    if yubi["kind"] == "box_pack":
        R, p = x.rotation(target), x.position(target)
        local = np.einsum("nji,nj->ni", R, x.position(main) - p)
        lo, hi, margin = np.asarray(yubi["cavity"][0]), np.asarray(yubi["cavity"][1]), yubi.get("margin", 0.005)
        plan = np.all((local[:, :2] >= lo[:2] + margin) & (local[:, :2] <= hi[:2] - margin), axis=1)
        height = (local[:, 2] >= lo[2]) & (local[:, 2] <= hi[2])
        return plan & height & ~np.asarray(x.touching(main), bool)
    raise ValueError(f"rubric.yubi: unknown kind {yubi['kind']!r}")


def _pyramid(x, ref, r, pending):
    spec = r.opts["pyramid"]
    top, bottom = spec["top"], list(spec["bottom"])
    pt, low = x.position(top), np.stack([x.position(n) for n in bottom])
    tops = np.min([x.box(n)[:, 1, 2] for n in bottom], axis=0)
    # the bottom layer stays together: every pair within PYRAMID_SPREAD_M (two bottoms: their distance)
    spread = np.max([np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
                     for k, a in enumerate(low) for b in low[k + 1:]], axis=0)
    return ((x.box(top)[:, 0, 2] > tops - PYRAMID_SEAT_M)
            & (np.linalg.norm(pt[:, :2] - low[..., :2].mean(axis=0), axis=1) < PYRAMID_CENTRE_M)
            & (spread < PYRAMID_SPREAD_M))


def _capped(x, ref, r, pending):
    "cap_the_pen: the cap where it sits on the pen (``rubric.cap_offset`` in the pen's frame; CAP_TOL_M, CAP_MAX_TILT_DEG)."
    pen, cap = x.main_name, x.target_name
    pp, cp = x.position(pen), x.position(cap)
    rp, rc = x.rotation(pen), x.rotation(cap)
    goal = pp + (rp @ np.asarray(r.opts["cap_offset"], float)[..., None])[..., 0]
    return ((np.linalg.norm(cp - goal, axis=1) < float(r.opts.get("cap_tol", CAP_TOL_M)))
            & (np.abs((rp[:, :, 1] * rc[:, :, 1]).sum(axis=1)) > np.cos(np.radians(CAP_MAX_TILT_DEG))))


def _hung(x, ref, r, pending):
    return (~_held(x) & x.supported()
            & (x.main_box()[:, 0, 2] > x.table_height() + HUNG_CLEARANCE_M))


def _poured_proxy(x, ref, r, pending):
    in_target, in_source = x.fluid()
    return (in_target >= x.pour_need()) & (in_source < ref.source0)


def _pour(x, ref, r, pending):
    """POUR: the held main object tilted past POUR_MIN_TILT_DEG with its centre over the target's (table plane)."""
    over = P.within(x.main_position()[..., :2], _target_position(x, r)[..., :2], POUR_MOVE_CLOSE_XY_DIST)
    return P.tilted(x.main_quat(), POUR_MIN_TILT_DEG) & over & _held(x)


def _joint(stage):
    def check(x, ref, r, pending):
        return P.joint_stage(stage, x.openness())
    return check


def _touch_and_moved_joint(x, ref, r, pending):
    """Touched, and the joint moved from its reset openness: by direction for the drawers, either way for
    turn_faucet (by more than JOINT_MOVE_THRESHOLD)."""
    initial = ref.initial_openness(pending)
    if r.task_type in EITHER_WAY_JOINT_TASK_TYPES:
        return np.asarray(x.touching(), bool) & P.joint_moved(x.openness(), initial, JOINT_MOVE_THRESHOLD)
    return P.touched_and_moved_joint(x.touching(), x.openness(), initial, r.task_type)


def _moved_joint(stage):
    fraction = MOVE_JOINT_THRESHOLDS[stage]

    def check(x, ref, r, pending):
        initial = ref.initial_openness(pending)
        return P.joint_moved(x.openness(), initial, fraction)
    return check


def _toggled(x, ref, r, pending):
    value, threshold, below = x.switch()
    return P.toggled(value, threshold, below=below)


#: Stage name -> check: the one implementation both engines score with.
STAGE_CHECKS: dict[str, Check] = {
    "REACH": _reach,
    "GRASP": lambda x, ref, r, pending: x.grasped(),
    "TOUCH": lambda x, ref, r, pending: x.touching(),
    "GRASP_BOTH": _grasp_both,
    **{stage: _lift(stage) for stage in LIFT_THRESHOLDS},
    "ROTATED": _rotated,
    "PUSH": _push,
    "MOVE_CLOSE": _move_close,
    "MOVE_CLOSE_XY": _move_close_xy,
    "PLACE_INTO": _placement("PLACE_INTO"),
    "PLACE_ONTO": _placement("PLACE_ONTO"),
    "UPRIGHT": _upright,
    "ON_TARGET": _on_target,
    "PYRAMID": _pyramid,
    "PLACE_ALL": _place_all,
    "YUBI_EVAL": _yubi_eval,
    "ARRANGED": _place_all,
    "CAPPED": _capped,
    "HUNG": _hung,
    "POURED_PROXY": _poured_proxy,
    "POUR": _pour,
    "TOUCH_AND_MOVE_JOINT": _touch_and_moved_joint,
    **{stage: _joint(stage) for stage in JOINT_STAGE_THRESHOLDS},
    **{stage: _moved_joint(stage) for stage in MOVE_JOINT_THRESHOLDS},
    "TOGGLED_ON": _toggled,
}
#: Stages whose check keeps memory per pending row: evaluated on every ladder call, not once per step.
PENDING_STAGES = frozenset({"PUSH"})
_JOINT = frozenset({"openness"})
#: Stage -> the input groups (:attr:`Inputs.PROVIDES`) its check reads.
STAGE_INPUTS: dict[str, frozenset] = {
    "REACH": frozenset({"contact", "fingers", "main"}),
    "GRASP": frozenset({"contact", "closure"}),      # the hand's closure: DROID's drive joint, the shared fingers
    "TOUCH": frozenset({"contact"}),
    "GRASP_BOTH": frozenset({"hands"}),
    **{stage: frozenset({"main", "boxes"}) for stage in LIFT_THRESHOLDS},
    "ROTATED": frozenset({"main"}),
    "PUSH": frozenset({"main", "contact"}),
    "MOVE_CLOSE": frozenset({"main", "target"}),
    "MOVE_CLOSE_XY": frozenset({"main", "target"}),
    "PLACE_INTO": frozenset({"boxes", "contact", "frame"}),   # + "support" under place_check: on
    "PLACE_ONTO": frozenset({"boxes", "contact", "frame"}),
    "UPRIGHT": frozenset({"main", "contact"}),
    "ON_TARGET": frozenset({"main", "boxes", "contact"}),
    "PYRAMID": frozenset({"named"}),
    "PLACE_ALL": frozenset({"named", "contact"}),
    "YUBI_EVAL": frozenset({"main", "target", "boxes", "contact", "support"}),
    "ARRANGED": frozenset({"named", "contact"}),
    "CAPPED": frozenset({"named"}),
    "HUNG": frozenset({"boxes", "contact", "support", "table"}),
    "POURED_PROXY": frozenset({"fluid"}),
    "POUR": frozenset({"main", "target", "contact"}),
    "TOUCH_AND_MOVE_JOINT": frozenset({"contact", "openness"}),
    **{stage: _JOINT for stage in JOINT_STAGE_THRESHOLDS},
    **{stage: _JOINT for stage in MOVE_JOINT_THRESHOLDS},
    "TOGGLED_ON": frozenset({"switch"}),
}


def unexecutable(task_type: str, stages: Sequence[str], provides) -> list:
    """The stages of ``task_type`` no check can score from inputs ``provides``, in ladder order."""
    def executable(stage):
        if stage not in STAGE_CHECKS or not STAGE_INPUTS[stage] <= provides:
            return False
        return stage != "TOUCH_AND_MOVE_JOINT" or task_type in JOINT_MOVE_TASK_TYPES
    return [stage for stage in stages if not executable(stage)]


def _frame_matrix(frame: Mapping) -> tuple:
    "A region ``frame`` (``position``, ``orientation_xyzw``) as (R, t): target-frame point = R @ region point + t."
    q = frame.get("orientation_xyzw", (0.0, 0.0, 0.0, 1.0))
    return quat_to_matrix_xyzw(np.asarray(q, float)), np.asarray(frame.get("position", (0, 0, 0)), float)


class TaskSuccess:
    """``rubric.success``: a task's own success test in place of its ladder's last stage, as a benchmark's evaluator
    scores it (``scripts/build_abc_scene.py`` writes abc_sim's for the ABC tasks).

    ``all`` holds one entry per object. The task succeeds at the first control step at which every entry holds at
    once: no release, no hold, and the whole ladder is complete from then on. An entry tests ``object``'s ``point``
    (in its frame, m; default its origin) and orientation:

    - ``inside``: the point in a region of ``target``, in the target's frame moved by ``frame`` (``position``,
      ``orientation_xyzw``; default none): ``frustum`` (along coordinate ``axis``: ``bottom``, ``top``, ``radius``
      [bottom, top], ``above_top``; :func:`predicates.in_frustum`), ``box`` ([lo, hi]) or ``cylinder`` (vertical
      through the frame point ``axis``: ``radius``, ``z`` [lo, hi] above the target's origin);
    - ``tilt``: the world-up component of the body axis ``axis`` at least ``min``, or at most ``abs_max`` in magnitude;
    - ``rise``: the point at most this (m) above its height at reset;
    - ``target_contact``: the object's own sensor touches the target; ``no_finger_contact``: no finger link touches it.
    """

    def __init__(self, spec: Mapping):
        self.entries = tuple(spec["all"])
        self.rest_z = {}

    @classmethod
    def of(cls, opts: Mapping) -> TaskSuccess | None:
        "A task's ``rubric:`` options' success test, None without one."
        return cls(opts["success"]) if opts.get("success") else None

    @property
    def names(self) -> list:
        "The objects and targets whose poses the entries read, in entry order."
        return list(dict.fromkeys(n for e in self.entries for n in (e["object"], (e.get("inside") or {}).get("target"))
                                  if n))

    @property
    def inputs(self) -> frozenset:
        "The input groups (:attr:`Inputs.PROVIDES`) the entries read."
        return frozenset({"named", *(["contact"] if any(e.get("no_finger_contact") for e in self.entries) else []),
                          *(["support"] if any(e.get("target_contact") for e in self.entries) else [])})

    def contacts(self) -> dict:
        "{object: target} of the entries that need the object's own sensor on its target (``target_contact``)."
        return {e["object"]: e["inside"]["target"] for e in self.entries if e.get("target_contact")}

    def _point(self, x: Inputs, entry) -> np.ndarray:
        name = entry["object"]
        point = np.asarray(entry.get("point", (0.0, 0.0, 0.0)), float)
        return x.position(name) + x.rotation(name) @ point

    def reset(self, x: Inputs) -> None:
        "Each ``rise`` entry's point height at reset (an episode's start: ``x`` is the reset state)."
        self.rest_z = {e["object"]: self._point(x, e)[:, 2].copy() for e in self.entries if "rise" in e}

    def _inside(self, x: Inputs, region, point) -> np.ndarray:
        target = region["target"]
        position, rotation = x.position(target), x.rotation(target)
        R, t = _frame_matrix(region.get("frame") or {})
        if "cylinder" in region:
            c = region["cylinder"]
            axis = position + rotation @ (R @ np.asarray(c["axis"], float) + t)
            z = position[:, 2]
            return P.in_vertical_cylinder(point, axis, float(c["radius"]), z + c["z"][0], z + c["z"][1])
        local = (np.einsum("nji,nj->ni", rotation, point - position) - t) @ R   # region frame: R^T (target - t)
        if "frustum" in region:
            f = region["frustum"]
            return P.in_frustum(local, int(f["axis"]), f["bottom"], f["top"], *f["radius"], f.get("above_top", 0.0))
        return P.in_box(local, *region["box"])

    def entry(self, x: Inputs, entry) -> np.ndarray:
        "(N,) whether ``entry`` holds on ``x``."
        name, point = entry["object"], self._point(x, entry)
        ok = np.ones(x.num_envs, bool)
        if "inside" in entry:
            ok &= self._inside(x, entry["inside"], point)
        if "tilt" in entry:
            tilt = entry["tilt"]
            up = P.up_component(x.rotation(name), np.asarray(tilt["axis"], float))
            if "min" in tilt:
                ok &= up >= tilt["min"]
            if "abs_max" in tilt:
                ok &= np.abs(up) <= tilt["abs_max"]
        if "rise" in entry:
            ok &= point[:, 2] <= self.rest_z[name] + entry["rise"]
        if entry.get("target_contact"):
            ok &= np.asarray(x.touches_target(name), bool)
        if entry.get("no_finger_contact"):
            ok &= ~np.asarray(x.finger_touching(name), bool)
        return ok

    def holds(self, x: Inputs) -> np.ndarray:
        "(N, E) each entry on ``x``."
        return np.stack([self.entry(x, e) for e in self.entries], axis=1)


class Scorer:
    """One task type's ladder for N envs: the :data:`STAGE_CHECKS` on an engine's inputs, values once per step.

    A ``rubric.success`` (:class:`TaskSuccess`) scores the last stage instead of its stage check, on every step for
    every env, and its first pass completes the ladder."""

    def __init__(self, rules: Rules, reference: Reference | None):
        self.rules = rules
        self.ladder = StageLadder(rules.stages, rules.holds, rules.lift_requires_grasp)
        self.reference = reference
        self.task_success = TaskSuccess.of(rules.opts)
        self.inputs, self._values = None, {}

    def bind(self, inputs: Inputs | None) -> None:
        "This step's inputs; cached stage values expire."
        self.inputs, self._values = inputs, {}

    def evaluate(self, stage: str, inputs: Inputs, pending: np.ndarray | None = None) -> np.ndarray:
        "(N,) ``stage`` on ``inputs``; only ``pending`` rows (default: all) update stage memory."
        if self.task_success is not None and stage == self.rules.stages[-1]:
            return self.task_success.holds(inputs).all(axis=1)
        fn = STAGE_CHECKS.get(stage)
        if fn is None:
            raise KeyError(f"rubric stage {stage!r} has no checker in STAGE_CHECKS")
        if pending is None:
            pending = np.ones(inputs.num_envs, bool)
        return fn(inputs, self.reference, self.rules, pending)

    def value(self, stage: str) -> np.ndarray:
        "(N,) ``stage`` on the bound inputs, evaluated once per step."
        if stage not in self._values:
            self._values[stage] = self.evaluate(stage, self.inputs)
        return self._values[stage]

    def _ladder_check(self, stage: str, pending: np.ndarray) -> np.ndarray:
        if stage in PENDING_STAGES:
            return self.evaluate(stage, self.inputs, pending)
        return self.value(stage)

    def advance(self) -> np.ndarray:
        "One ladder update on the bound inputs (the main object's speed since the last one first); the (N, K) done matrix."
        self._track_motion()
        done = self.ladder.advance(self._ladder_check, self.inputs.grasped)
        if self.task_success is None:
            return done
        self.ladder.complete(self.value(self.rules.stages[-1]))
        return self.ladder.done.copy()

    def _track_motion(self) -> None:
        """The main object's speed relative to its target since the previous update (``Reference.speed``; NaN without
        one or a control rate): its centre in the target's own frame, so a box riding a belt or turning on a turntable
        carries a resting object at zero speed (the target's velocity at the object, rotation included)."""
        ref, x = self.reference, self.inputs
        if (ref is None or ref.last_pos is None or x.main_name is None
                or not {"PLACE_INTO", "PLACE_ONTO"} & set(self.rules.stages)):
            return
        position = np.asarray(x.main_position(), float)
        if x.target_name is not None:
            centre, quat = x.target_frame()
            position = P.to_frame(position, centre, quat)
        rate = self.rules.control_hz or np.nan
        ref.speed = np.linalg.norm(position - ref.last_pos, axis=-1) * rate
        ref.last_pos = position.copy()


class WaveScorer:
    """A wave's ladders. Its rows are grouped by ``keys`` (fixed at construction, one task per group); each group is
    one :class:`Scorer` (``rules_of(key)``) on what the robot's adapter ``inputs_of(key, part)`` makes of the group's
    part of a snapshot (``part(snapshot, rows, key)``; a one-group wave reads the snapshot whole). Results are in env
    order. With ``planned`` (DROID: the planner's openness per env) the references are captured into per-env rows, at
    reset or on the first update after it; without it (the shared robots) the reset snapshot is the reference as read
    (:meth:`Reference.read`). ``facts``: what the robot's reader reads for this wave (``bimanual.rubric.WaveFacts``)."""

    unsupported: list = []   # stages no check can score: the factories refuse such a wave

    def __init__(self, keys: Sequence, rules_of: Callable, inputs_of: Callable, *, part: Callable | None = None,
                 planned: Sequence | None = None, facts=None, timings: Timings | None = None, trace: int = 0):
        self.num_envs, self.inputs_of, self.part, self.facts = len(keys), inputs_of, part, facts
        self.timings, self.trace = timings or Timings(), trace
        self.planned = None if planned is None else np.array([np.nan if o is None else o for o in planned], float)
        self.groups, self.where = [], [None] * self.num_envs
        for key in dict.fromkeys(keys):
            rows = np.array([i for i, k in enumerate(keys) if k == key], dtype=int)
            for local, env in enumerate(rows):
                self.where[env] = (len(self.groups), local)
            self.groups.append((rows, key, Scorer(rules_of(key), None)))
        self.snapshot = self._split_of = None
        self.reset()

    def _parts(self, snapshot) -> list:
        "Each group's part of ``snapshot``, split once per snapshot."
        if len(self.groups) == 1 or snapshot is None:
            return [snapshot] * len(self.groups)
        if snapshot is not self._split_of:
            self._split_of, self._split = snapshot, [self.part(snapshot, rows, key) for rows, key, _ in self.groups]
        return self._split

    def reset(self, snapshot=None, clear: bool = True) -> None:
        """A new episode: ladders and memory cleared (unless not ``clear``), then the references captured from
        ``snapshot``."""
        for (group, key, scorer), part in zip(self.groups, self._parts(snapshot)):
            if self.planned is None:
                self.snapshot = None
                scorer.ladder.reset(len(group))
                scorer.reference = None if part is None else Reference.read(self.inputs_of(key, part))
                if scorer.task_success is not None and part is not None:
                    scorer.task_success.reset(self.inputs_of(key, part))
                scorer.bind(None)
                continue
            if clear:
                scorer.ladder.reset(len(group))
                scorer.reference = Reference.blank(self.planned[group])
            scorer._values = {}
            if part is not None:
                self._capture(scorer, self.inputs_of(key, part), slice(None))

    @staticmethod
    def _capture(scorer: Scorer, x: Inputs, rows) -> None:
        "The main's pose, box bottom (and openness) on ``x`` become the reference of ``rows``."
        ref = scorer.reference
        ref.pos0[rows] = x.main_position()[rows]
        ref.quat0[rows] = x.main_quat()[rows]
        ref.bottom0[rows] = x.main_bottom()[rows]
        if x.reads_openness():
            ref.openness0[rows] = x.openness()[rows]
        ref.captured[rows] = True
        scorer._values = {}

    def observe(self, snapshot) -> None:
        "Bind ``snapshot`` as this step's inputs; cached stage values expire."
        self.snapshot = snapshot
        for (_, key, scorer), part in zip(self.groups, self._parts(snapshot)):
            scorer.bind(None if part is None else self.inputs_of(key, part))

    def update(self, snapshot) -> np.ndarray:
        """One ladder update of every env on ``snapshot`` (capturing missing references first); (N,) completed
        stages / K. ``trace``: then env 0's evaluated stages every ``trace`` steps (``snapshot.t``)."""
        if snapshot is not self.snapshot:
            self.observe(snapshot)
        progress = np.zeros(self.num_envs)
        with self.timings.measure("score_predicates"):
            for rows, _, scorer in self.groups:
                if self.planned is not None and not scorer.reference.captured.all():
                    self._capture(scorer, scorer.inputs, ~scorer.reference.captured)
                before = scorer.ladder.done[0].copy() if self.trace else None
                scorer.advance()
                progress[rows] = scorer.ladder.progress()
                if self.trace and snapshot.t % self.trace == 0:
                    self._print_trace(scorer, before, snapshot.t)
        return progress

    @staticmethod
    def _print_trace(scorer: Scorer, before: np.ndarray, t: int) -> None:
        "``trace``: env 0's stages evaluated this update, up to its first failing one."
        x, ladder, grasps = scorer.inputs, scorer.ladder, scorer.inputs.grasps.get(scorer.inputs.main_name)
        grasp = None if grasps is None else bool(grasps[0].any())
        dz = round(float(x.main_position()[0][2] - scorer.reference.pos0[0][2]), 3) if x.main_name else None
        for k, stage in enumerate(ladder.stage_names):
            if before[k]:
                continue
            print(f"RUBRIC t={t} stage {stage} ok={bool(ladder.hold[0, k] > 0)} grasp={grasp} dz={dz}", flush=True)
            if not ladder.done[0, k]:
                break

    def flags(self) -> tuple:
        """(stage names in first-seen order over the groups, (N, K) bool passed, a copy); False where an env's task
        lacks the stage. One group: its stages and done matrix."""
        names = tuple(dict.fromkeys(stage for _, _, scorer in self.groups for stage in scorer.ladder.stage_names))
        done = np.zeros((self.num_envs, len(names)), bool)
        for rows, _, scorer in self.groups:
            ladder = scorer.ladder
            done[np.ix_(rows, [names.index(stage) for stage in ladder.stage_names])] = ladder.done
        return names, done

    @property
    def one(self) -> Scorer:
        "The first group's scorer: what the members below read (one-group waves: the shared robots')."
        return self.groups[0][2]

    @property
    def stages(self) -> list:
        return list(self.one.rules.stages)

    @property
    def done(self) -> np.ndarray:
        "(N, K) stages done, sticky until reset."
        return self.one.ladder.done

    @property
    def hold(self) -> np.ndarray:
        "(N, K) consecutive updates each pending stage has passed."
        return self.one.ladder.hold

    @property
    def fingers(self):
        "{side: [(N, 3) per tracked finger link]} of the last update (the first two links of each hand)."
        return self.one.inputs.fingers

    def success(self) -> np.ndarray:
        return self.done[:, -1].copy()

    def grasped(self) -> np.ndarray:
        "(N,) whether each env currently holds the main object (False without a main object)."
        x = self.one.inputs
        return x.grasped() if x.main_name else np.zeros(self.num_envs, bool)

    def placed(self) -> np.ndarray:
        """(N,) current placement geometry, before the stage's hold interval completes; PLACE_INTO / PLACE_ONTO: where
        the object is and its support, not the release (read on a release, for the drop count)."""
        stages = [s for s in self.stages if s in PLACEMENT_STAGES]
        if not stages:
            return np.zeros(self.num_envs, bool)
        one = self.one
        return np.logical_or.reduce([PLACEMENT_GEOMETRY[s](one.inputs, one.rules) if s in PLACEMENT_GEOMETRY
                                     else one.value(s) for s in stages])

    def placed_fraction(self) -> np.ndarray:
        """put_all / arrange: fraction of the placements done, per env (partial credit for multi-object sorts); with a
        ``rubric.success``, the fraction of its entries that hold."""
        if self.one.task_success is not None:
            return self.one.task_success.holds(self.one.inputs).mean(axis=1)
        placements = self.one.rules.opts.get("placements")
        if not placements:
            return self.success().astype(float)
        return np.mean([placed_named(self.one.inputs, self.one.rules, p) for p in placements], axis=0)
