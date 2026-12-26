"""The one scoring ladder: the stage checks, the per-env reference and the ladder walk.

A stage check reads three things: the step's inputs from the robot's adapter (:class:`Inputs`; DROID's Franka
gripper: ``realm.environments.scoring.DroidInputs``), the env's :class:`Reference` and the task's :class:`Rules`.
Positions are in the env frame, quaternions xyzw. The stage table is ``config/tasks/task_progressions.yaml``.
A wave is scored by one :class:`WaveScorer` (``scoring.droid_scorer``).
"""

from __future__ import annotations

import functools
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from realm.config.io import load_yaml
from realm.config.shared import (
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

#: POUR: the main object's centre within this table-plane distance (m) of the target's.
POUR_MOVE_CLOSE_XY_DIST = 0.125
#: LIFT_* stage -> (distance moved, height gained) for predicates.lifted_off.
LIFT_THRESHOLDS = {
    "LIFT_SLIGHT": LIFT_SLIGHT_THRESHOLDS,
    "LIFT_LARGE": LIFT_LARGE_THRESHOLDS,
}

#: ``check(stage, pending) -> (N,) bool`` for the whole wave; only the ``pending`` rows are read.
StageCheck = Callable[[str, np.ndarray], np.ndarray]


TASK_PROGRESSIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "../config/tasks/task_progressions.yaml")


@functools.cache
def stage_lists() -> dict:
    "task_type -> stage names of the one stage table, read on first use; callers copy before mutating."
    with open(TASK_PROGRESSIONS_PATH) as f:
        return load_yaml(f)


def load_task_progressions() -> dict:
    """task_type -> OrderedDict(stage -> False), one fresh ladder per call."""
    with open(TASK_PROGRESSIONS_PATH) as f:
        data = load_yaml(f)
    return {task: OrderedDict((stage, False) for stage in stages) for task, stages in data.items()}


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


class Inputs:
    """What one control step of N envs gives the checks; an engine's adapter implements what its robot reads.

    ``PROVIDES`` names the input groups an adapter can give (see :data:`STAGE_INPUTS`); a method outside them
    raises."""

    PROVIDES: frozenset = frozenset()
    num_envs: int
    main_name: str | None = None
    target_name: str | None = None

    def _absent(self, what):
        raise NotImplementedError(f"{type(self).__name__} reads no {what}")

    def touching(self) -> np.ndarray:
        "(N,) some robot link in contact with the main object (group ``contact``)."
        self._absent("contact")

    def grasped(self) -> np.ndarray:
        "(N,) the main object held by some hand (group ``contact``)."
        self._absent("contact")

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
        """(N, 2, 3) the main object's box, (min, max): the world box of its geometry, so its bottom is the real
        lowest point (group ``boxes``)."""
        self._absent("boxes")

    def main_centre(self) -> np.ndarray:
        "(N, 3) the middle of the main object's box (group ``boxes``)."
        box = self.main_box()
        return (box[..., 0, :] + box[..., 1, :]) / 2

    def main_bottom(self) -> np.ndarray:
        "(N,) the main object's box bottom: the LIFT_* reference (group ``boxes``)."
        self._absent("boxes")

    def target_box(self) -> np.ndarray:
        "(N, 2, 3) the target's box (group ``boxes``)."
        self._absent("boxes")

    def openness(self) -> np.ndarray:
        "(N,) the articulated object's openness, 0 closed, 1 open (group ``openness``)."
        self._absent("openness")

    def reads_openness(self) -> bool:
        "Whether :meth:`openness` reads a joint on these inputs (the reference keeps it)."
        return "openness" in self.PROVIDES

    def target_frame(self) -> tuple:
        "((N, 3) the target's box centre, (N, 4) its box frame's orientation xyzw) (group ``frame``)."
        self._absent("frame")

    def target_interior(self) -> tuple:
        "The target's ``interior.stack``: (N, 3) extents, (N, n, n) heights, (N,) measured (group ``frame``)."
        self._absent("frame")

    def target_rest(self) -> np.ndarray:
        """(N, 4) the frame the target's interior is read in, in its body frame (xyzw; ``interior.rests``): the
        identity unless the plan lays the target on its side (group ``frame``)."""
        self._absent("frame")

    def switch(self) -> tuple:
        "(value (N,), threshold, below): the switch reads on past ``threshold`` (group ``switch``)."
        self._absent("switch")


@dataclass
class Reference:
    """Per-env ladder memory: the main's reference pose (xyzw), box bottom and openness, and PUSH's flag.

    An openness of NaN is unknown (the planner gave none and no joint was read): a check that needs it refuses."""

    pos0: np.ndarray | None
    quat0: np.ndarray | None
    openness0: np.ndarray | None
    captured: np.ndarray
    was_lifted: np.ndarray
    #: (N,) the main object's box bottom (LIFT_*).
    bottom0: np.ndarray | None = None
    #: (N, 3) the main object's position at the last ladder update, in its target's frame, and (N,) its speed relative
    #: to the target since the one before (m/s; NaN until two updates were seen): the placements' at-rest term.
    last_pos: np.ndarray | None = None
    speed: np.ndarray | None = None

    @classmethod
    def blank(cls, planned_openness: np.ndarray) -> Reference:
        n = len(planned_openness)
        return cls(pos0=np.zeros((n, 3)), quat0=np.zeros((n, 4)), openness0=np.array(planned_openness, float),
                   captured=np.zeros(n, bool), was_lifted=np.zeros(n, bool), bottom0=np.zeros(n),
                   last_pos=np.full((n, 3), np.nan), speed=np.full(n, np.nan))

    def require(self, pending: np.ndarray) -> Reference:
        if not self.captured[pending].all():
            raise ValueError("reference pose not captured: capture_reference() or update() first")
        return self

    def bottoms(self, pending: np.ndarray) -> np.ndarray:
        "(N,) the main object's reference box bottom (LIFT_*)."
        if self.bottom0 is None or not self.captured[pending].all():
            raise ValueError("reference box bottom not captured: the inputs read no main box at reset")
        return self.bottom0

    def initial_openness(self, pending: np.ndarray) -> np.ndarray:
        if np.isnan(self.openness0[pending]).any():
            raise ValueError("drawer initial openness unknown: reset() with a state first")
        return self.openness0


@dataclass(frozen=True)
class Rules:
    """A task's scoring rules: its type and stages, the hold of each stage (default 1) and the LIFT grasp gate."""

    task_type: str
    stages: tuple
    holds: Mapping = field(default_factory=dict)
    lift_requires_grasp: bool = False
    #: The control rate (Hz) the ladder is updated at (the at-rest speed); 0: unknown.
    control_hz: float = 0.0


#: The hold of the final stage, in seconds, for every robot.
FINAL_HOLD_S = 0.5
#: Sim time (s) an env's views may stay blank (every view, or one while the others render) before the env ends
#: BLANK_FRAMES (``realm.sim.camera_rules.check_blank``; at least two captures in a row).
BLANK_FRAMES_S = 2.0


def hold_steps(seconds: float, control_hz: float) -> int:
    "Control steps a hold of ``seconds`` takes at ``control_hz``: ceil(seconds x rate), at least 1 (15 Hz: 0.5 s is 8)."
    return max(1, math.ceil(round(seconds * control_hz, 9)))


def task_rules(task_type: str, stages: Sequence[str], control_hz: float) -> Rules:
    """A task's :class:`Rules`: the final stage held FINAL_HOLD_S, the others one update, LIFT_* gated on a grasp."""
    holds = {stages[-1]: hold_steps(FINAL_HOLD_S, control_hz)}
    return Rules(task_type, tuple(stages), holds, lift_requires_grasp=True, control_hz=float(control_hz))


#: ``check(inputs, reference, rules, pending) -> (N,) bool``.
Check = Callable[[Inputs, Reference, Rules, np.ndarray], np.ndarray]


def _reach(x, ref, r, pending):
    touch = x.touching()
    if r.task_type in REACH_BY_TOUCH_TASK_TYPES:
        return touch
    return P.reach(x.finger_points(), x.main_position(), touch)


def _lift(stage):
    thresholds = LIFT_THRESHOLDS[stage]

    def check(x, ref, r, pending):
        ref = ref.require(pending)
        return P.lifted_off(x.main_box()[..., 0, 2], ref.bottoms(pending), x.main_position(), ref.pos0, *thresholds)
    return check


def _rotated(x, ref, r, pending):
    """ROTATED: the table-plane heading changed (predicates.heading_delta), the object not tipped since the reset
    (predicates.kept_upright) and released (no robot link touching it), so the final hold scores a turned object
    left standing, not one knocked over or still being turned."""
    quat, quat0 = x.main_quat(), ref.require(pending).quat0
    return P.rotated(quat, quat0) & P.kept_upright(quat0, quat) & P.released(x.touching())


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


#: Task types whose MOVE_CLOSE measures to the target's box, not its origin: a container wider than
#: MOVE_CLOSE_DISTANCE could hold the object out of reach of its origin, and the ladder then never reads PLACE_INTO.
MOVE_CLOSE_TO_BOX_TASK_TYPES = frozenset({"put"})


def _move_close(x, ref, r, pending):
    position = x.main_position()
    if r.task_type in MOVE_CLOSE_TO_BOX_TASK_TYPES:
        box = x.target_box()
        return P.within(position, np.clip(position, box[..., 0, :], box[..., 1, :]), MOVE_CLOSE_DISTANCE)
    return P.within(position, _target_position(x, r), MOVE_CLOSE_DISTANCE)


def _placement_where(stage, x, r):
    """Where PLACE_INTO / PLACE_ONTO find the main object, before support and release: PLACE_INTO in the target's own
    frame (:func:`_in_target`); PLACE_ONTO on the target's box top, except on a target whose box top is not its
    surface (a measured dish, or one the plan lays on its side): there on its surface, in the rest frame."""
    if stage == "PLACE_INTO":
        return _in_target(x)
    tbox, mbox = x.target_box(), x.main_box()
    on = P.on_top_aabb(mbox[..., 0, :], x.main_centre(), tbox[..., 0, :], tbox[..., 1, :])
    surface = _surface_targets(x)
    if surface.any():
        centre, quat = _rest_frame(x)
        on = np.where(surface, _on_surface(x, centre, quat) & P.upright(quat, UPRIGHT_MAX_TILT_DEG), on)
    return on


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
    """On the target's surface (PLACE_INTO's "on its top"): the whole footprint over its plan view, the surface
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
    """PLACE_INTO's containment: inside the target's cavity (its measured interior, else its own box), or on
    its top (:func:`_on_surface`), so an object hanging over a rim is neither; both in the target's rest frame (its
    own frame unless the plan lays it on its side), the target upright (UPRIGHT_MAX_TILT_DEG)."""
    centre, quat = _rest_frame(x)
    extent, heights, measured = x.target_interior()
    point = x.main_centre()
    on = _on_surface(x, centre, quat)
    return (P.in_cavity(point, centre, quat, extent, heights, measured) | on) & P.upright(quat, UPRIGHT_MAX_TILT_DEG)


def _supported(x):
    """Support by the target: the main object's bottom rests on the target's surface under it within a tolerance
    scaled to its height, the target upright, both in its rest frame. An unmeasured target (its own box) has two such
    surfaces: its top and, open as PLACE_INTO reads it, its floor."""
    centre, quat = _rest_frame(x)
    extent, heights, measured = x.target_interior()
    mbox = x.main_box()
    bottom, height = mbox[:, 0, 2], mbox[:, 1, 2] - mbox[:, 0, 2]
    level = P.resting_on(bottom, P.surface_under(P.footprint(mbox), centre, quat, extent, heights), height)
    floor = np.asarray(centre, float)[:, 2] - _up_z(quat) * np.asarray(extent, float)[:, 2] / 2
    level = level | (~np.asarray(measured, bool) & P.resting_on(bottom, (floor, floor), height))
    return level & P.upright(quat, UPRIGHT_MAX_TILT_DEG)


def _up_z(quat_xyzw):
    "(N,) the z component of the body z axis (xyzw)."
    q = np.asarray(quat_xyzw, float)
    return 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)


def _at_rest(ref):
    """At rest (placements): the main object's centre moved slower than REST_SPEED_MPS relative to its target since the
    last ladder update; a speed not measured (the first update after a reset, a single snapshot) does not refuse."""
    if ref is None or ref.speed is None:
        return True
    with np.errstate(invalid="ignore"):
        return ~(np.asarray(ref.speed, float) > REST_SPEED_MPS)


#: PLACE_INTO / PLACE_ONTO without the release: ``(inputs, rules) -> (N,)`` what ``WaveScorer.placed`` reads.
PLACEMENT_GEOMETRY = {stage: (lambda x, r, stage=stage: _placement_where(stage, x, r) & _supported(x))
                      for stage in ("PLACE_INTO", "PLACE_ONTO")}

def _placement(stage):
    """PLACE_INTO / PLACE_ONTO: where the object is (:func:`_placement_where`), supported by the target (:func:`_supported`) and released: no robot link in contact with it
    (``predicates.released``), not merely "not grasped". The stage's hold counts consecutive such steps, so the final
    hold runs from the release: placement credit requires the object to be free of the robot and supported by the
    target for the whole hold."""
    def check(x, ref, r, pending):
        return _placement_where(stage, x, r) & _supported(x) & P.released(x.touching()) & _at_rest(ref)
    return check


def _pour(x, ref, r, pending):
    """POUR: the held main object tilted past POUR_MIN_TILT_DEG with its centre over the target's (table plane)."""
    over = P.within(x.main_position()[..., :2], _target_position(x, r)[..., :2], POUR_MOVE_CLOSE_XY_DIST)
    return P.tilted(x.main_quat(), POUR_MIN_TILT_DEG) & over & np.asarray(x.grasped())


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
    **{stage: _lift(stage) for stage in LIFT_THRESHOLDS},
    "ROTATED": _rotated,
    "PUSH": _push,
    "MOVE_CLOSE": _move_close,
    "PLACE_INTO": _placement("PLACE_INTO"),
    "PLACE_ONTO": _placement("PLACE_ONTO"),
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
    **{stage: frozenset({"main", "boxes"}) for stage in LIFT_THRESHOLDS},
    "ROTATED": frozenset({"main", "contact"}),
    "PUSH": frozenset({"main", "contact"}),
    "MOVE_CLOSE": frozenset({"main", "target", "boxes"}),
    "PLACE_INTO": frozenset({"boxes", "contact", "frame"}),
    "PLACE_ONTO": frozenset({"boxes", "contact", "frame"}),
    "POUR": frozenset({"main", "target", "contact"}),
    "TOUCH_AND_MOVE_JOINT": frozenset({"contact", "openness"}),
    **dict.fromkeys(JOINT_STAGE_THRESHOLDS, _JOINT),
    **dict.fromkeys(MOVE_JOINT_THRESHOLDS, _JOINT),
    "TOGGLED_ON": frozenset({"switch"}),
}


def unexecutable(task_type: str, stages: Sequence[str], provides) -> list:
    """The stages of ``task_type`` no check can score from inputs ``provides``, in ladder order."""
    def executable(stage):
        if stage not in STAGE_CHECKS or not STAGE_INPUTS[stage] <= provides:
            return False
        return stage != "TOUCH_AND_MOVE_JOINT" or task_type in JOINT_MOVE_TASK_TYPES
    return [stage for stage in stages if not executable(stage)]


class Scorer:
    """One task type's ladder for N envs: the :data:`STAGE_CHECKS` on an engine's inputs, values once per step."""

    def __init__(self, rules: Rules, reference: Reference | None):
        self.rules = rules
        self.ladder = StageLadder(rules.stages, rules.holds, rules.lift_requires_grasp)
        self.reference = reference
        self.inputs = None
        self._values = {}

    def bind(self, inputs: Inputs | None) -> None:
        "This step's inputs; cached stage values expire."
        self.inputs = inputs
        self._values = {}

    def evaluate(self, stage: str, inputs: Inputs, pending: np.ndarray | None = None) -> np.ndarray:
        "(N,) ``stage`` on ``inputs``; only ``pending`` rows (default: all) update stage memory."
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
        return self.ladder.advance(self._ladder_check, self.inputs.grasped)

    def _track_motion(self) -> None:
        """The main object's speed relative to its target since the previous update (``Reference.speed``; NaN without
        one or a control rate): its centre in the target's own frame, so a box riding a belt or turning on a turntable
        carries a resting object at zero speed (the target's velocity at the object, rotation included)."""
        ref, x = self.reference, self.inputs
        if (ref is None or ref.last_pos is None or x.main_name is None
                or not any(stage in PLACEMENT_GEOMETRY for stage in self.rules.stages)):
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
    order. ``planned``: each env's planned openness (None: unknown); the references are captured into per-env rows at
    reset or on the first update after it."""

    def __init__(self, keys: Sequence, rules_of: Callable, inputs_of: Callable, *, part: Callable,
                 planned: Sequence):
        self.num_envs = len(keys)
        self.inputs_of = inputs_of
        self.part = part
        self.planned = np.array([np.nan if o is None else o for o in planned], float)
        self.groups = []
        self.where = [None] * self.num_envs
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
            self._split_of = snapshot
            self._split = [self.part(snapshot, rows, key) for rows, key, _ in self.groups]
        return self._split

    def reset(self, snapshot=None, clear: bool = True) -> None:
        """A new episode: ladders and memory cleared (unless not ``clear``), then the references captured from
        ``snapshot``."""
        for (group, key, scorer), part in zip(self.groups, self._parts(snapshot)):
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
        "One ladder update of every env on ``snapshot`` (capturing missing references first); (N,) completed stages / K."
        if snapshot is not self.snapshot:
            self.observe(snapshot)
        progress = np.zeros(self.num_envs)
        for rows, _, scorer in self.groups:
            if not scorer.reference.captured.all():
                self._capture(scorer, scorer.inputs, ~scorer.reference.captured)
            scorer.advance()
            progress[rows] = scorer.ladder.progress()
        return progress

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
        "The first group's scorer: what the members below read."
        return self.groups[0][2]

    @property
    def stages(self) -> list:
        return list(self.one.rules.stages)

    @property
    def done(self) -> np.ndarray:
        "(N, K) stages done, sticky until reset."
        return self.one.ladder.done

    def success(self) -> np.ndarray:
        return self.done[:, -1].copy()

    def placed(self) -> np.ndarray:
        """(N,) current placement geometry, before the stage's hold interval completes; PLACE_INTO / PLACE_ONTO: where
        the object is and its support, not the release."""
        stages = [s for s in self.stages if s in PLACEMENT_GEOMETRY]
        if not stages:
            return np.zeros(self.num_envs, bool)
        one = self.one
        return np.logical_or.reduce([PLACEMENT_GEOMETRY[s](one.inputs, one.rules) for s in stages])
