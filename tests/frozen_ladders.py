"""FROZEN: the two scorers of main 056dcf5, the reference for tests/test_one_ladder.py and the equality sweeps.

Copied verbatim when the one scoring ladder replaced them (track P6s2a): ``realm/environments/scoring.py`` (the
DROID ladder: StageLadder, Snapshot, DROID_STAGES, DroidScorer, DroidWaveScorer) and
``realm/environments/shared_scoring.py`` (the shared engine's Rubric). DO NOT EDIT: a change here changes what
"equal to the scorers it replaced" means. Only the import block differs: the two modules' imports merged, and the
rubric's ``from realm.environments.scoring import StageLadder`` dropped (the copy above is used). It calls the live
``realm.environments.predicates``, to which P6s2a only added functions (``tilted``, ``joint_moved``).

Not counted by the quality ratchet or coverage: both measure realm/ only.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from realm.config.io import load_yaml
from realm.config.shared import (
    CONTAINER_RIM_MARGIN,
    CONTAINER_WALL_MARGIN,
    DRAWER_TASK_TYPES,
    GRIPPER_CLOSED_QPOS,
    GRIPPER_OPEN_QPOS,
    JOINT_STAGE_THRESHOLDS,
    LIFT_LARGE_THRESHOLDS,
    LIFT_SLIGHT_THRESHOLDS,
    MOVE_CLOSE_DISTANCE,
    PUSH_LIFTED_THRESHOLDS,
    PUSH_THRESHOLDS,
    REACH_BY_TOUCH_TASK_TYPES,
    SWITCH_TOGGLE_FRACTION,
)
from realm.environments import predicates as P
from realm.environments.spec import EnvState
from realm.environments.utils import TASK_PROGRESSIONS_PATH
from realm.geometry import quat_to_matrix_wxyz
from realm.performance import Timings

#: ``check(stage, pending) -> (N,) bool`` for the whole wave; only the ``pending`` rows are read.
StageCheck = Callable[[str, np.ndarray], np.ndarray]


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

    def first_incomplete(self, env: int) -> str | None:
        return next((stage for stage, done in zip(self.stage_names, self.done[env]) if not done), None)


@dataclass(frozen=True)
class Body:
    """One task object across N envs: AABB centre (N, 3), xyzw (N, 4), corners, joint position and limits."""

    name: str
    position: np.ndarray
    orientation: np.ndarray
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    joint_pos: np.ndarray | None = None
    joint_limits: np.ndarray | None = None

    def openness(self) -> np.ndarray:
        "(N,) :func:`predicates.joint_fraction` over the joint limits (0 at the lower limit)."
        if self.joint_pos is None or self.joint_limits is None:
            raise ValueError(f"{self.name}: no joint state recorded")
        lower, upper = self.joint_limits[:, 0], self.joint_limits[:, 1]
        if np.any(upper - lower == 0):
            raise ValueError(f"{self.name}: degenerate joint limits {self.joint_limits.tolist()}")
        return P.joint_fraction(self.joint_pos, lower, upper)

    @classmethod
    def from_objects(cls, name: str, objects) -> "Body":
        "One row per ``spec.ObjectState`` (one per env)."
        joints = [o.joint_pos for o in objects]
        limits = [o.joint_limits for o in objects]
        return cls(name=name, position=np.array([o.position for o in objects], float),
                   orientation=np.array([o.orientation for o in objects], float),
                   aabb_min=np.array([o.aabb_min for o in objects], float),
                   aabb_max=np.array([o.aabb_max for o in objects], float),
                   joint_pos=np.array(joints, float) if all(j is not None for j in joints) else None,
                   joint_limits=np.array(limits, float) if all(lim is not None for lim in limits) else None)


@dataclass(frozen=True)
class Snapshot:
    """One DROID control step of N envs, env frame; forces are filtered normal-force magnitudes on the main."""

    main: Body
    target: Body | None
    finger_points: np.ndarray
    finger_force: np.ndarray
    main_force: np.ndarray
    target_force: np.ndarray | None
    gripper_q: np.ndarray
    ee_position: np.ndarray
    ee_orientation: np.ndarray
    joint_pos: np.ndarray
    env_contact: np.ndarray
    self_contact: np.ndarray

    @property
    def num_envs(self) -> int:
        return len(self.gripper_q)

    def take(self, rows: np.ndarray, with_target: bool = True) -> "Snapshot":
        "The envs ``rows`` of this snapshot (no target body unless ``with_target``)."
        def pick(value):
            return None if value is None else value[rows]
        bodies = {}
        for role in ("main", "target"):
            body = getattr(self, role)
            if body is not None and (role == "main" or with_target):
                bodies[role] = replace(body, **{name: pick(getattr(body, name)) for name in
                                                ("position", "orientation", "aabb_min", "aabb_max",
                                                 "joint_pos", "joint_limits")})
        return replace(self, main=bodies["main"], target=bodies.get("target"),
                       **{name: pick(getattr(self, name)) for name in
                          ("finger_points", "finger_force", "main_force", "target_force", "gripper_q",
                           "ee_position", "ee_orientation", "joint_pos", "env_contact", "self_contact")})

    @classmethod
    def from_states(cls, states: Sequence[EnvState], main: str, target: str | None = None) -> "Snapshot":
        """Stack one ``EnvState`` per env; ``target`` is None (no target body) when absent from any of them."""
        has_target = target is not None and all(target in s.objects for s in states)
        target_forces = [s.robot_contact_force.get(target) for s in states] if has_target else [None]
        return cls(
            main=Body.from_objects(main, [s.obj(main) for s in states]),
            target=Body.from_objects(target, [s.obj(target) for s in states]) if has_target else None,
            finger_points=np.array([np.asarray(s.finger_positions, float).reshape(-1, 3) for s in states]),
            finger_force=np.array([s.finger_contact_force.get(main, (0.0, 0.0)) for s in states], float),
            main_force=np.array([s.robot_contact_force.get(main, 0.0) for s in states], float),
            target_force=(np.array(target_forces, float) if all(f is not None for f in target_forces)
                          else None),
            gripper_q=np.array([s.gripper_joint_pos for s in states], float),
            ee_position=np.array([s.ee_position for s in states], float),
            ee_orientation=np.array([s.ee_orientation for s in states], float),
            joint_pos=np.array([s.joint_pos for s in states], float),
            env_contact=np.array([s.robot_env_contact for s in states], bool),
            self_contact=np.array([s.robot_self_contact for s in states], bool))


@dataclass(frozen=True)
class DroidOptions:
    task_type: str
    gripper_open: float = GRIPPER_OPEN_QPOS
    gripper_closed: float = GRIPPER_CLOSED_QPOS


@dataclass
class Reference:
    """Per-env DROID ladder memory: the main's reference pose and openness (NaN unknown), PUSH's lift flag."""

    pos0: np.ndarray
    quat0: np.ndarray
    openness0: np.ndarray
    captured: np.ndarray
    was_lifted: np.ndarray

    @classmethod
    def blank(cls, planned_openness: np.ndarray) -> "Reference":
        n = len(planned_openness)
        return cls(pos0=np.zeros((n, 3)), quat0=np.zeros((n, 4)), openness0=np.array(planned_openness, float),
                   captured=np.zeros(n, bool), was_lifted=np.zeros(n, bool))

    def require(self, pending: np.ndarray) -> "Reference":
        if not self.captured[pending].all():
            raise ValueError("reference pose not captured: capture_reference() or update() first")
        return self


DroidStage = Callable[[Snapshot, Reference, DroidOptions, np.ndarray], np.ndarray]


def _touching(s: Snapshot):
    return P.contact(s.main_force)


def _grasping(s: Snapshot, o: DroidOptions):
    return P.grasping(P.contact(s.finger_force), _touching(s),
                      P.finger_closure(s.gripper_q, o.gripper_open, o.gripper_closed))


def _target(s: Snapshot) -> Body:
    if s.target is None:
        raise KeyError("target")
    return s.target


def _reach(s, ref, o, pending):
    return P.reach(s.finger_points, s.main.position, _touching(s),
                   touch_only=o.task_type in REACH_BY_TOUCH_TASK_TYPES)


def _lift(thresholds):
    def stage(s, ref, o, pending):
        return P.lift_and_distance(s.main.position, ref.require(pending).pos0, *thresholds)
    return stage


def _rotated(s, ref, o, pending):
    return P.rotated(s.main.orientation, ref.require(pending).quat0)


def _push(s, ref, o, pending):
    """Moved without being lifted since the reference: a lift poisons PUSH for the episode."""
    pos0 = ref.require(pending).pos0
    push = P.lift_and_distance(s.main.position, pos0, *PUSH_THRESHOLDS)
    lifted = P.lift_and_distance(s.main.position, pos0, *PUSH_LIFTED_THRESHOLDS)
    ref.was_lifted |= lifted & pending
    return push & _touching(s) & ~ref.was_lifted


def _move_close(s, ref, o, pending):
    if s.target is None:
        raise ValueError(f"{o.task_type}: MOVE_CLOSE needs a target object")
    return P.within(s.main.position, s.target.position, MOVE_CLOSE_DISTANCE)


def _on_top(s):
    target = _target(s)
    return P.on_top_aabb(s.main.aabb_min, s.main.position, target.aabb_min, target.aabb_max)


def _place_into(s, ref, o, pending):
    target = _target(s)
    inside = P.inside_aabb(s.main.aabb_min, s.main.position, target.aabb_min, target.aabb_max)
    return P.placed_into(_on_top(s), inside, _grasping(s, o))


def _place_onto(s, ref, o, pending):
    return P.placed_into(_on_top(s), False, _grasping(s, o))


def _touch_and_moved_joint(s, ref, o, pending):
    if np.isnan(ref.openness0[pending]).any():
        raise ValueError("drawer initial openness unknown: reset() with a state first")
    return P.touched_and_moved_joint(_touching(s), s.main.openness(), ref.openness0, o.task_type)


def _joint(stage):
    def check(s, ref, o, pending):
        return P.joint_stage(stage, s.main.openness())
    return check


def _moved_joint(size):
    close, open_ = _joint(f"CLOSE_JOINT_{size}"), _joint(f"OPEN_JOINT_{size}")

    def check(s, ref, o, pending):
        return close(s, ref, o, pending) | open_(s, ref, o, pending)
    return check


#: Stage name -> check. MOVE_JOINT_FULL is the _LARGE pair on purpose: tightening it is a scoring change.
DROID_STAGES: dict[str, DroidStage] = {
    "REACH": _reach,
    "GRASP": lambda s, ref, o, pending: _grasping(s, o),
    "TOUCH": lambda s, ref, o, pending: _touching(s),
    "LIFT_SLIGHT": _lift(LIFT_SLIGHT_THRESHOLDS),
    "LIFT_LARGE": _lift(LIFT_LARGE_THRESHOLDS),
    "ROTATED": _rotated,
    "PUSH": _push,
    "MOVE_CLOSE": _move_close,
    "PLACE_INTO": _place_into,
    "PLACE_ONTO": _place_onto,
    "TOUCH_AND_MOVE_JOINT": _touch_and_moved_joint,
    **{f"{kind}_JOINT_{size}": _joint(f"{kind}_JOINT_{size}")
       for kind in ("OPEN", "CLOSE") for size in ("SMALL", "LARGE", "FULL")},
    "MOVE_JOINT_SMALL": _moved_joint("SMALL"),
    "MOVE_JOINT_LARGE": _moved_joint("LARGE"),
    "MOVE_JOINT_FULL": _moved_joint("LARGE"),
    "TOGGLED_ON": lambda s, ref, o, pending: P.toggled(s.main.openness(), SWITCH_TOGGLE_FRACTION),
    "POUR": lambda s, ref, o, pending: np.zeros(s.num_envs, bool),
}


#: The task types the DROID ladder scores. Listed, not derived from DROID_STAGES: open_lid, close_lid, put_into_open,
#: pick_from_open and put_and_close (shared engine) also name only stages DROID_STAGES implements.
DROID_TASK_TYPES = frozenset(
    {"put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer", "pour", "turn_faucet"})


def droid_ladders(table: Mapping) -> dict:
    "The DROID task types' entries of the one stage table (config/tasks/task_progressions.yaml), in its order."
    return {task: stages for task, stages in table.items() if task in DROID_TASK_TYPES}


def _cumulative_rewards(count: int) -> np.ndarray:
    "Reward after m completed stages: 1/count added m times, in that order (float sums)."
    rewards, total = [0.0], 0.0
    for _ in range(count):
        total += 1 / count
        rewards.append(total)
    return np.minimum(rewards, 1.0)


class DroidScorer:
    """The DROID ladder of one task type for N envs; ``values`` evaluates a stage once per observed snapshot."""

    def __init__(self, task_type: str, stages: Sequence[str], num_envs: int, *,
                 gripper_open: float = GRIPPER_OPEN_QPOS, gripper_closed: float = GRIPPER_CLOSED_QPOS,
                 planned_openness: Sequence[float | None] | None = None):
        self.options = DroidOptions(task_type, gripper_open, gripper_closed)
        self.ladder = StageLadder(stages)
        self.num_envs = num_envs
        planned = planned_openness if planned_openness is not None else [None] * num_envs
        self.planned_openness = np.array([np.nan if o is None else o for o in planned], float)
        self._rewards = _cumulative_rewards(len(self.ladder.stage_names))
        self.snapshot, self.states, self._values = None, None, {}
        self.reset()

    def reset(self, snapshot: Snapshot | None = None, rows=None) -> None:
        """Clear ladder, memory and rewards of ``rows`` (default all); capture their reference from ``snapshot``."""
        if rows is None:
            self.ladder.reset(self.num_envs)
            self.reference = Reference.blank(self.planned_openness)
            self.rewards = np.zeros(self.num_envs)
        else:
            self.ladder.done[rows], self.ladder.hold[rows] = False, 0
            blank = Reference.blank(self.planned_openness)
            for name in ("pos0", "quat0", "openness0", "captured", "was_lifted"):
                getattr(self.reference, name)[rows] = getattr(blank, name)[rows]
            self.rewards[rows] = 0.0
        self._values = {}
        if snapshot is not None:
            self.capture_reference(snapshot, slice(None) if rows is None else rows)

    def capture_reference(self, snapshot: Snapshot, rows=slice(None)) -> None:
        """The main's pose (and openness) at ``rows`` becomes their baseline; a one-env snapshot feeds every row."""
        ref, main = self.reference, snapshot.main
        pick = (lambda a: a[0]) if snapshot.num_envs == 1 and self.num_envs != 1 else (lambda a: a[rows])
        ref.pos0[rows] = pick(main.position)
        ref.quat0[rows] = pick(main.orientation)
        if main.joint_pos is not None and main.joint_limits is not None:
            ref.openness0[rows] = pick(main.openness())
        ref.captured[rows] = True
        self._values = {}

    def check(self, stage: str, snapshot: Snapshot, pending: np.ndarray | None = None) -> np.ndarray:
        "(N,) ``stage`` on ``snapshot``; only ``pending`` rows (default: all) update stage memory."
        fn = DROID_STAGES.get(stage)
        if fn is None:
            raise KeyError(f"rubric stage {stage!r} has no checker in DROID_STAGES")
        if pending is None:
            pending = np.ones(snapshot.num_envs, bool)
        return fn(snapshot, self.reference, self.options, pending)

    def check_row(self, stage: str, snapshot: Snapshot, row: int) -> bool:
        """``stage`` on a one-env ``snapshot`` against env ``row``'s memory, which it does not change."""
        fn = DROID_STAGES.get(stage)
        if fn is None:
            raise KeyError(f"rubric stage {stage!r} has no checker in DROID_STAGES")
        ref = self.reference
        one = Reference(*(getattr(ref, name)[row:row + 1].copy()
                          for name in ("pos0", "quat0", "openness0", "captured", "was_lifted")))
        return bool(fn(snapshot, one, self.options, np.ones(1, bool))[0])

    def observe(self, snapshot: Snapshot, states: Sequence[EnvState] | None = None) -> None:
        "Bind the current snapshot (and its EnvStates); cached stage values expire."
        self.snapshot, self.states, self._values = snapshot, states, {}

    def values(self, stage: str) -> np.ndarray:
        "(N,) ``stage`` on the current snapshot, evaluated once per snapshot."
        if stage not in self._values:
            self._values[stage] = self.check(stage, self.snapshot)
        return self._values[stage]

    def _ladder_check(self, stage: str, pending: np.ndarray) -> np.ndarray:
        if stage == "PUSH":                                   # its memory follows the pending rows
            return self.check(stage, self.snapshot, pending)
        return self.values(stage)

    def update(self, snapshot: Snapshot, states: Sequence[EnvState] | None = None) -> np.ndarray:
        """Advance every env (capturing missing references first); (N,) completed fraction in [0, 1]."""
        if snapshot is not self.snapshot:
            self.observe(snapshot, states)
        missing = ~self.reference.captured
        if missing.any():
            self.capture_reference(snapshot, missing)
        self.ladder.advance(self._ladder_check)
        self.rewards = self._rewards[self.ladder.completed()]
        return self.rewards.copy()


class DroidWaveScorer:
    """A wave scored per (task type, target) group of rows, fixed at construction; results in env order."""

    def __init__(self, task_types: Sequence[str], stages: Mapping[str, Sequence[str]], has_target: Sequence[bool], *,
                 gripper_open: float = GRIPPER_OPEN_QPOS, gripper_closed: float = GRIPPER_CLOSED_QPOS,
                 planned_openness: Sequence[float | None] | None = None):
        self.num_envs = len(task_types)
        planned = planned_openness if planned_openness is not None else [None] * self.num_envs
        keys = list(zip(task_types, has_target))
        self.groups = []
        self._where = [None] * self.num_envs
        for key in dict.fromkeys(keys):
            rows = np.array([i for i, k in enumerate(keys) if k == key], dtype=int)
            scorer = DroidScorer(key[0], list(stages[key[0]]), len(rows), gripper_open=gripper_open,
                                 gripper_closed=gripper_closed, planned_openness=[planned[i] for i in rows])
            for local, env in enumerate(rows):
                self._where[env] = (scorer, local)
            self.groups.append((rows, key[1], scorer))
        self._single = self.groups[0][2] if len(self.groups) == 1 else None
        self._snapshot, self._parts = None, []

    def row(self, env: int) -> tuple:
        "(the group's DroidScorer, env's row in it)."
        return self._where[env]

    def _split(self, snapshot: Snapshot) -> list:
        if snapshot is not self._snapshot:
            self._snapshot = snapshot
            self._parts = [snapshot.take(rows, with_target) for rows, with_target, _ in self.groups]
        return self._parts

    def reset(self) -> None:
        for _, _, scorer in self.groups:
            scorer.reset()

    def observe(self, snapshot: Snapshot, states: Sequence[EnvState] | None = None) -> None:
        if self._single is not None:
            return self._single.observe(snapshot, states)
        for (rows, _, scorer), part in zip(self.groups, self._split(snapshot)):
            scorer.observe(part, None if states is None else [states[i] for i in rows])

    def capture_reference(self, snapshot: Snapshot) -> None:
        if self._single is not None:
            return self._single.capture_reference(snapshot)
        for (_, _, scorer), part in zip(self.groups, self._split(snapshot)):
            scorer.capture_reference(part)

    def update(self, snapshot: Snapshot) -> np.ndarray:
        "(N,) completed fraction per env, in env order."
        if self._single is not None:
            return self._single.update(snapshot)
        rewards = np.zeros(self.num_envs)
        for (rows, _, scorer), part in zip(self.groups, self._split(snapshot)):
            rewards[rows] = scorer.update(part, scorer.states if scorer.snapshot is part else None)
        return rewards


# ---- realm/environments/shared_scoring.py ----

FINAL_HOLD_STEPS = 15
POUR_LIFT_THRESHOLD = 0.09
POUR_MOVE_CLOSE_XY_DIST = 0.125
POUR_MIN_PARTICLES = 15  # REALM's POUR_LIQUID_MIN_PARTICLES
POUR_MIN_FRACTION = 0.10
#: HUNG: steps the hang must hold (at HOLD_STEPS_HZ) unless the task sets ``hang_hold_steps``.
HANG_HOLD_STEPS = 90
#: The control rate (Hz) hold step counts are written for; they scale to the robot's own rate.
HOLD_STEPS_HZ = 30
#: HUNG: the main object's bottom must be this far (m) above the table top.
HUNG_CLEARANCE_M = 0.025
#: PYRAMID tolerances (m): top block's seat below the bottom tops, its centre offset, the bottom blocks' spread.
PYRAMID_SEAT_M = 0.03
PYRAMID_CENTRE_M = 0.06
PYRAMID_SPREAD_M = 0.15
#: CAPPED: cap position tolerance (m; ``rubric.cap_tol`` overrides) and long-axis tilt (deg).
CAP_TOL_M = 0.012
CAP_MAX_TILT_DEG = 15
#: Task types whose articulated object is the main one (else the target), unless ``rubric.articulated`` says.
MAIN_ARTICULATED_TASK_TYPES = ("close_lid", "open_lid", "push")
PLACEMENT_STAGES = ("PLACE_INTO", "PLACE_ONTO", "ON_TARGET", "PLACE_ALL", "PYRAMID")
#: LIFT_* stage -> (distance moved, height gained) for predicates.lift_and_distance.
LIFT_THRESHOLDS = {
    "LIFT_SLIGHT": LIFT_SLIGHT_THRESHOLDS,
    "LIFT_LARGE": LIFT_LARGE_THRESHOLDS,
    "LIFT_POUR": (0.05, POUR_LIFT_THRESHOLD),
}
ALL = slice(None)  # row index selecting the whole wave


@functools.lru_cache(maxsize=None)
def stage_lists() -> dict:
    "task_type -> stage names of the one stage table, read on first use; callers copy before mutating."
    return load_yaml(Path(TASK_PROGRESSIONS_PATH).read_text())


def __getattr__(name):
    if name == "STAGES":
        return stage_lists()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class RobotFacts:
    "What the rubric knows of the robot: its control rate (Hz), the hand links a grasp needs and the trace interval."
    control_hz: float
    grasp_fingers: Mapping       # {side: [[link, ...] per finger]}
    rubric_trace: int = 0

    @classmethod
    def of(cls, robot) -> RobotFacts:
        return cls(robot.control_hz, robot.grasp_fingers, robot.knobs.rubric_trace)


@dataclass(frozen=True)
class PourFacts:
    "A pour's particles per env and how many must land in the target (None: REALM's PBD-liquid threshold)."
    n: int
    min_in_target: Optional[int] = None

    @classmethod
    def of(cls, fluid) -> Optional[PourFacts]:
        "Of a ``Fluid`` / ``SolidPour`` (None: no pour)."
        return None if fluid is None else cls(fluid.n, getattr(fluid, "min_in_target", None))


@dataclass(frozen=True)
class ObjectFacts:
    """What the rubric knows of the built scene; the table top and origin heights are env frame, m."""
    num_envs: int
    articulated: Mapping = field(default_factory=dict)
    contact_cols: Mapping = field(default_factory=dict)
    main_contact_n_target: int = 0
    table_top_z: float = 0.0
    origin_z: Optional[np.ndarray] = None
    pour: Optional[PourFacts] = None


class LazyReads(Mapping):
    "``{name: read(name)}`` over ``names``, each read on first access and kept (one simulator read per step)."

    def __init__(self, names, read: Callable):
        self._names, self._read, self._values = tuple(names), read, {}

    def __getitem__(self, name):
        if name not in self._names:
            raise KeyError(name)
        if name not in self._values:
            self._values[name] = self._read(name)
        return self._values[name]

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)


@dataclass(frozen=True)
class SharedSnapshot:
    """One control step of N envs, world frame, quaternions wxyz (pos (N, 3), quat (N, 4); boxes (N, 2, 3))."""
    t: int = 0
    contact: Mapping = field(default_factory=dict)
    fingers: Mapping = field(default_factory=dict)
    main_pose: Optional[tuple] = None
    main_box: Optional[np.ndarray] = None
    target_pose: Optional[tuple] = None
    target_box: Optional[np.ndarray] = None
    main_contact: Optional[np.ndarray] = None
    fluid_counts: Optional[tuple] = None
    hinge_q: Optional[np.ndarray] = None
    toggle_q: Optional[np.ndarray] = None
    poses: Mapping = field(default_factory=dict)
    boxes: Mapping = field(default_factory=dict)


class Rubric:
    def __init__(self, task_spec, robot_facts: RobotFacts, object_facts: ObjectFacts, *, timings=None):
        self.robot, self.facts = robot_facts, object_facts
        self.num_envs = object_facts.num_envs
        self._trace = robot_facts.rubric_trace
        self.timings = timings or Timings()
        spec = task_spec
        self.task_type = spec["task_type"]
        self.stages = list(stage_lists()[self.task_type])
        self.opts = dict(spec.get("rubric") or {})
        placement = any(s in self.stages for s in ("PLACE_INTO", "PLACE_ONTO"))
        self.reads_main_box = placement or "HUNG" in self.stages
        self.reads_target_box = (placement or "ON_TARGET" in self.stages
                            or ("MOVE_CLOSE" in self.stages and self.opts.get("move_close_to") == "aabb"))
        self.main = next((o["name"] for o in spec["objects"] if o["role"] == "main"), None)
        self.target = next((o["name"] for o in spec["objects"] if o["role"] == "target"), None)
        holds = dict(self.opts.get("stage_hold_steps") or {})
        holds.setdefault(self.stages[-1], FINAL_HOLD_STEPS)
        if "HUNG" in self.stages:
            holds["HUNG"] = self.opts.get("hang_hold_steps", HANG_HOLD_STEPS)
        rate = robot_facts.control_hz / HOLD_STEPS_HZ
        holds = {stage: max(1, round(steps * rate)) for stage, steps in holds.items()}
        self.holds = holds
        self.lift_requires_grasp = self.opts.get("lift_requires_grasp", True)
        self.ladder = StageLadder(self.stages, holds, self.lift_requires_grasp)
        self.pour = object_facts.pour
        role = self.opts.get("articulated", "main" if self.task_type in MAIN_ARTICULATED_TASK_TYPES else "target")
        self.artic = {"main": self.main, "target": self.target}.get(role)
        art = object_facts.articulated.get(self.artic)
        rub = self.opts
        extra = list(dict.fromkeys([n for pl in rub.get("placements") or [] for n in pl[:2]] + (
            [rub["pyramid"]["top"], *rub["pyramid"]["bottom"]] if rub.get("pyramid") else [])))
        #: Other objects whose pose / box the snapshot carries (the placements' and the pyramid's).
        self.extra_poses = tuple(n for n in extra if n not in (self.main, self.target))
        self.extra_boxes = tuple(n for n in extra if not ((n == self.main and self.reads_main_box)
                                                          or (n == self.target and self.reads_target_box)))
        self.hinge = (art or {}).get("openable")
        self.toggle = (art or {}).get("toggle")
        self.checks = {
            "REACH": self._reach,
            "GRASP": self._grasp,
            "TOUCH": self._touch,
            "GRASP_BOTH": self._grasp_both,
            "LIFT_SLIGHT": lambda i: self._lift(i, "LIFT_SLIGHT"),
            "LIFT_LARGE": lambda i: self._lift(i, "LIFT_LARGE"),
            "LIFT_POUR": lambda i: self._lift(i, "LIFT_POUR"),
            "ROTATED": self._rotated,
            "MOVE_CLOSE": self._move_close,
            "MOVE_CLOSE_XY": self._move_close_xy,
            "PLACE_INTO": self._place,
            "PLACE_ONTO": self._place_onto,
            "UPRIGHT": self._upright,
            "ON_TARGET": self._on_target,
            "PYRAMID": self._pyramid,
            "PLACE_ALL": self._place_all,
            "CAPPED": self._capped,
            "HUNG": self._hung,
        }
        if self.pour is not None:
            self.checks["POURED_PROXY"] = self._poured
        if self.hinge:
            if self.task_type in DRAWER_TASK_TYPES:
                self.checks["TOUCH_AND_MOVE_JOINT"] = self._touch_and_moved_joint
            for st_name in JOINT_STAGE_THRESHOLDS:
                self.checks[st_name] = lambda i, st_name=st_name: self._joint_stage(st_name, i)
        if self.toggle:
            self.checks["TOGGLED_ON"] = self._toggled
        self.unsupported = [stage for stage in self.stages if stage not in self.checks]
        if self.unsupported:
            raise ValueError(f"{spec['name']}: no executable rubric for {self.unsupported}")

    def lazy_extras(self, object_pose: Callable, object_aabb: Callable, main_pose, target_pose) -> tuple:
        """The other objects' ``(poses, boxes)``, read only when a check reads them this step."""
        poses = LazyReads(self.extra_poses, object_pose)

        def pose(name):
            return main_pose if name == self.main else target_pose if name == self.target else poses[name]

        return poses, LazyReads(self.extra_boxes, lambda name: object_aabb(name, pose(name)))

    @property
    def done(self):
        "(N, K) stages done, sticky until reset."
        return self.ladder.done

    @property
    def hold(self):
        "(N, K) consecutive updates each pending stage has passed."
        return self.ladder.hold

    @property
    def fingers(self):
        "{side: [(N, 3) per tracked finger link]} of the last update (the first two links of each hand)."
        return self._cache["fingers"]

    def reset(self, reference: SharedSnapshot):
        "A new episode: the main object's pose, the hinge's openness and the pour's source count of ``reference``."
        self.ladder.reset(self.num_envs)
        self.pos0, self.quat0 = reference.main_pose if self.main else (None, None)
        self._snapshot = reference
        self._cache = {}
        if self.hinge:
            self.openness0 = self._openness(reference.hinge_q)
        self.fluid_in_source0 = reference.fluid_counts[1] if self.pour is not None else None

    def _frame(self, s: SharedSnapshot):
        "Per-step cache of the poses / boxes / contacts the checks read."
        c = {}
        if self.main:
            c["mpos"], c["mquat"] = s.main_pose
            if self.reads_main_box:
                c["mbox"] = s.main_box
        if self.target:
            c["tpos"], c["tquat"] = s.target_pose
            if self.reads_target_box:
                c["tbox"] = s.target_box
        c["contact"] = dict(s.contact)
        if s.main_contact is not None:
            c["main_contact"] = s.main_contact  # (N, [target..., table])
        if self.pour is not None:
            c["fluid_target"], c["fluid_source"] = s.fluid_counts
        if self.hinge:
            c["openness"] = self._openness(s.hinge_q)
        if self.toggle:
            c["toggle"] = s.toggle_q
        c["fingers"] = {side: list(points) for side, points in s.fingers.items()}
        return c

    def update(self, snapshot: SharedSnapshot):
        "One control step on ``snapshot``; returns the (N, K) done matrix."
        self._snapshot = snapshot
        self._cache = self._frame(snapshot)
        with self.timings.measure("score_predicates"):
            if self._trace:
                return self._traced_update()
            return self.ladder.advance(self._check_batch, self._main_grasped)

    def _traced_update(self):
        "``rubric_trace``: the ladder update, then env 0's evaluated stages every ``rubric_trace`` steps."
        before = self.done[0].copy()
        done = self.ladder.advance(self._check_batch, self._main_grasped)
        t = self._snapshot.t
        if t % self._trace:
            return done
        grasps = self._cache.get("grasps", {}).get(self.main)
        grasp = None if grasps is None else bool(grasps[0].any())
        p, p0 = self._cache.get("mpos", [None])[0], self.pos0[0] if self.main else None
        dz = None if p is None else round(float(p[2] - p0[2]), 3)
        for k, stage in enumerate(self.stages):
            if before[k]:
                continue
            print(f"RUBRIC t={t} stage {stage} ok={bool(self.hold[0, k] > 0)} grasp={grasp} dz={dz}",
                  flush=True)
            if not done[0, k]:
                break
        return done

    def _main_grasped(self):
        return self._grasps_batch(self.main).any(axis=1)

    def _check_batch(self, stage, pending=None):
        "(N,) the stage's check for the whole wave, computed once per frame (``pending`` is not needed)."
        cached = self._cache.setdefault("stages", {})
        if stage not in cached:
            cached[stage] = self.checks[stage](ALL)
        return cached[stage]

    def _grasps_batch(self, name):
        cached = self._cache.setdefault("grasps", {})
        if name not in cached:
            cols, contact = self.facts.contact_cols[name], self._cache["contact"]
            cached[name] = np.stack([
                P.grasping(np.stack([
                    np.logical_or.reduce([contact[ln][:, cols].any(axis=1) for ln in finger])
                    for finger in fingers], axis=-1))
                for fingers in self.robot.grasp_fingers.values()], axis=1)
        return cached[name]

    def _touches_batch(self, name):
        cached = self._cache.setdefault("touches", {})
        if name not in cached:
            cols = self.facts.contact_cols[name]
            cached[name] = np.logical_or.reduce([
                force[:, cols].any(axis=1) for force in self._cache["contact"].values()])
        return cached[name]

    def success(self):
        return self.done[:, -1].copy()

    def grasped(self):
        "(N,) whether each env currently holds the main object (False without a main object)."
        if self.main:
            return self._main_grasped()
        return np.zeros(self.num_envs, bool)

    def placed(self):
        "(N,) current placement geometry, before the stage's hold interval completes."
        stages = [s for s in self.stages if s in PLACEMENT_STAGES]
        if not stages:
            return np.zeros(self.num_envs, bool)
        return np.logical_or.reduce([self._check_batch(stage) for stage in stages])

    def progress(self):
        return self.done.mean(1)

    def _touch_obj(self, i, name):
        return self._touches_batch(name)[i]

    def _grasp_obj(self, i, name):
        return self._hand_grasps(i, name).any(axis=-1)

    def _hand_grasps(self, i, name):
        "Per hand, whether it holds ``name``: (H,) at a row, (N, H) for ALL."
        return self._grasps_batch(name)[i]

    # Predicates shared with DROID: `i` is one env's row or ALL (the whole wave).
    def _held(self, i, name=None):
        "Whether `name` (default: the main object) is held, at row `i` or for the wave."
        return self._grasp_obj(i, name or self.main)

    def _finger_points(self):
        "(N, K, 3): the first two tracked links of every hand (REACH's finger points)."
        cached = self._cache.get("finger_points")
        if cached is None:
            cached = self._cache["finger_points"] = np.stack(
                [f for fs in self._cache["fingers"].values() for f in fs], axis=-2)
        return cached

    def _reach(self, i):
        touch = self._touch(i)
        if self.task_type in REACH_BY_TOUCH_TASK_TYPES:
            return touch
        return P.reach(self._finger_points()[i], self._cache["mpos"][i], touch)

    def _grasp(self, i):
        return self._grasp_obj(i, self.main)

    def _grasp_both(self, i):
        "Both hands hold the main object (each with both fingers in contact): a two-handed grasp."
        hands = self._hand_grasps(i, self.main)
        return (hands.shape[-1] == 2) & hands.all(axis=-1)

    def _touch(self, i):
        return self._touch_obj(i, self.main)

    def _lift(self, i, stage):
        return P.lift_and_distance(self._cache["mpos"][i], self.pos0[i], *LIFT_THRESHOLDS[stage])

    def _rotated(self, i):
        "ROTATED: the table-plane heading change (predicates.heading_delta), as DROID scores it."
        return P.rotated(P.wxyz_to_xyzw(self._cache["mquat"][i]), P.wxyz_to_xyzw(self.quat0[i]))

    def _move_close(self, i):
        p = self._cache["mpos"][i]
        if self.opts.get("move_close_to") == "aabb":  # distance to the target's box, not its origin
            box = self._cache["tbox"][i]
            return P.within(p, np.clip(p, box[..., 0, :], box[..., 1, :]), MOVE_CLOSE_DISTANCE)
        return P.within(p, self._cache["tpos"][i], MOVE_CLOSE_DISTANCE)

    def _move_close_xy(self, i):
        return P.within(self._cache["mpos"][i][..., :2], self._cache["tpos"][i][..., :2],
                        POUR_MOVE_CLOSE_XY_DIST)

    def _supported(self, i):
        "The main object's contact sensor touches the target (place_check: on)."
        contact = self._cache.get("main_contact")
        if contact is None:
            return np.zeros(self.num_envs, bool)[i]
        return contact[i, : self.facts.main_contact_n_target].any(axis=-1)

    def _placement(self, stage, i):
        """PLACE_INTO / PLACE_ONTO on the main object's and target's AABBs, released; `rubric.place_check` varies it."""
        tbox, mbox = self._cache["tbox"][i], self._cache["mbox"][i]
        lo, hi, olo = tbox[..., 0, :], tbox[..., 1, :], mbox[..., 0, :]
        centre = (olo + mbox[..., 1, :]) / 2
        mode = self.opts.get("place_check")
        rim = float(self.opts.get("rim_margin", CONTAINER_RIM_MARGIN))
        if stage == "PLACE_ONTO" or mode == "on":
            wall = CONTAINER_WALL_MARGIN if stage == "PLACE_INTO" else 0.0
            on = P.on_top_aabb(olo, centre, lo, hi, margin=wall)
            if mode == "on":
                on = on & self._supported(i)
            return P.placed_into(on, False, self._held(i))
        if mode == "inside":
            return P.placed_into(False, P.sunk_into(olo, centre, lo, hi, rim=rim), self._held(i))
        if mode == "seated_strict":
            return P.placed_into(False, P.seated_in(olo, centre, lo, hi, rim=rim), self._held(i))
        return P.placed_into(P.on_top_aabb(olo, centre, lo, hi), P.inside_aabb(olo, centre, lo, hi),
                             self._held(i))

    def _place(self, i):
        return self._placement("PLACE_INTO", i)

    def _place_onto(self, i):
        return self._placement("PLACE_ONTO", i)

    def _openness(self, q):
        return P.joint_fraction(q, self.hinge["closed"], self.hinge["open"])

    def _joint_stage(self, stage, i):
        return P.joint_stage(stage, self._cache["openness"][i])

    def _touch_and_moved_joint(self, i):
        return P.touched_and_moved_joint(self._touch(i), self._cache["openness"][i],
                                         self.openness0[i], self.task_type)

    def _toggled(self, i):
        tg = self.toggle  # `on_below`: a button pressed toward its lower limit (a lamp's top button)
        below = "on_below" in tg
        return P.toggled(self._cache["toggle"][i], tg["on_below"] if below else tg["on_above"],
                         below=below)

    def _pour_need(self):
        "Balls/particles needed in the target: any one foam ball; for PBD liquid REALM's particle threshold."
        need = self.pour.min_in_target
        return need if need is not None else max(min(POUR_MIN_PARTICLES, self.pour.n), POUR_MIN_FRACTION * self.pour.n)

    def _poured(self, i):
        return ((self._cache["fluid_target"][i] >= self._pour_need())
                & (self._cache["fluid_source"][i] < self.fluid_in_source0[i]))

    def _hung(self, i):
        contact = self._cache.get("main_contact")
        touching = (np.zeros(self.num_envs, bool)[i] if contact is None
                    else contact[i, :self.facts.main_contact_n_target].any(axis=-1))
        origin_z = self.facts.origin_z[i]
        return (~np.asarray(self._grasp(i)) & touching
                & (self._cache["mbox"][i, 0, 2] > self.facts.table_top_z + origin_z + HUNG_CLEARANCE_M))

    def _upright(self, i):
        return P.upright(P.wxyz_to_xyzw(self._cache["mquat"][i])) & ~np.asarray(self._held(i))

    def _on_target(self, i):
        """push_to / place_on_mark: main origin over the target footprint (+ `rubric.target_margin` m), released."""
        box = self._cache["tbox"][i]
        grow = float(self.opts.get("target_margin", 0.0))
        return (P.in_footprint(self._cache["mpos"][i], box[..., 0, :], box[..., 1, :], margin=-grow)
                & ~np.asarray(self._held(i)))

    def _placed_named(self, i, placement):
        """One rubric.placements entry [object, target(, inside | on)], released: `on` on top, else sunk into."""
        obj, target = placement[0], placement[1]
        mode = placement[2] if len(placement) > 2 else self.opts.get("place_check", "inside")
        tbox, obox = self._box(target)[i], self._box(obj)[i]
        lo, hi, olo = tbox[..., 0, :], tbox[..., 1, :], obox[..., 0, :]
        centre = (olo + obox[..., 1, :]) / 2
        if mode == "on":
            placed = P.on_top_aabb(olo, centre, lo, hi)
        else:
            placed = P.sunk_into(olo, centre, lo, hi,
                                 rim=float(self.opts.get("rim_margin", CONTAINER_RIM_MARGIN)))
        return P.placed_into(False, placed, self._held(i, obj))

    def _capped(self, i):
        "cap_the_pen: the cap where it sits on the pen (``rubric.cap_offset`` in the pen's frame; CAP_TOL_M, CAP_MAX_TILT_DEG)."
        pp, pq = self._pose(self.main)
        cp, cq = self._pose(self.target)
        rp, rc = quat_to_matrix_wxyz(pq), quat_to_matrix_wxyz(cq)
        goal = pp + (rp @ np.asarray(self.opts["cap_offset"], float)[..., None])[..., 0]
        return ((np.linalg.norm(cp - goal, axis=1) < float(self.opts.get("cap_tol", CAP_TOL_M)))
                & (np.abs((rp[:, :, 1] * rc[:, :, 1]).sum(axis=1)) > np.cos(np.radians(CAP_MAX_TILT_DEG))))[i]

    def _place_all(self, i):
        placed = np.ones(self.num_envs, bool)
        for placement in self.opts["placements"]:
            placed &= self._named_placement_batch(placement)
        return placed[i]

    def placed_fraction(self):
        "put_all: fraction of the placements done, per env (partial credit for multi-object sorts)."
        pl = self.opts.get("placements") or []
        if not pl:
            return self.success().astype(float)
        return np.mean([self._named_placement_batch(p) for p in pl], axis=0)

    def _pyramid(self, i):
        spec = self.opts["pyramid"]
        top, bottom = spec["top"], list(spec["bottom"])
        pt, low = self._pose(top)[0], np.stack([self._pose(n)[0] for n in bottom])
        tops = np.min([self._box(n)[:, 1, 2] for n in bottom], axis=0)
        # the bottom layer stays together: every pair within PYRAMID_SPREAD_M (two bottoms: their distance)
        spread = np.max([np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
                         for k, a in enumerate(low) for b in low[k + 1:]], axis=0)
        return ((self._box(top)[:, 0, 2] > tops - PYRAMID_SEAT_M)
                & (np.linalg.norm(pt[:, :2] - low[..., :2].mean(axis=0), axis=1) < PYRAMID_CENTRE_M)
                & (spread < PYRAMID_SPREAD_M))[i]

    def _pose(self, name):
        "An owned frame's pose, shared by all scalar and batch checks until the next update."
        cached = self._cache.setdefault("poses", {})
        if name not in cached:
            prefix = "m" if name == self.main else "t" if name == self.target else None
            if prefix and prefix + "quat" in self._cache:
                cached[name] = self._cache[prefix + "pos"], self._cache[prefix + "quat"]
            else:
                cached[name] = self._snapshot.poses[name]
        return cached[name]

    def _box(self, name):
        "Compute a whole-wave box once, including in scalar multi-object predicates."
        cached = self._cache.setdefault("boxes", {})
        if name not in cached:
            key = "mbox" if name == self.main else "tbox" if name == self.target else None
            cached[name] = self._cache[key] if key in self._cache else self._snapshot.boxes[name]
        return cached[name]

    def _named_placement_batch(self, placement):
        cached = self._cache.setdefault("named_placements", {})
        key = tuple(placement)
        if key not in cached:
            cached[key] = self._placed_named(ALL, placement)
        return cached[key]
