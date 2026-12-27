"""FROZEN: the DROID scorer of main 056dcf5, the reference for the equality sweeps.

Copied verbatim when the one scoring ladder replaced it: ``realm/environments/scoring.py`` (the
DROID ladder: StageLadder, Snapshot, DROID_STAGES, DroidScorer, DroidWaveScorer). Edit only for a deliberate rule
change, listed here: a change here changes what "equal to the scorer it replaced" means.

Deliberate rule changes since the copy (1.5.0, upstream issues #50 / #54): ROTATED also requires the object not tipped
since the reset and released; LIFT_LARGE's height comes from the live LIFT_LARGE_THRESHOLDS (3 cm). Since 1.5.0
(upstream issue #51) put's MOVE_CLOSE measures to the target's box; open_drawer's TOUCH_AND_MOVE_JOINT needs the drawer
opened (the live predicate). Only the import block differs (the shared engine's Rubric, copied
beside it, left with the shared engine). It calls the live ``realm.environments.predicates``, to which the one ladder only
added functions (``tilted``, ``joint_moved``).

Not counted by the quality ratchet or coverage: both measure realm/ only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Callable
from collections.abc import Sequence

import numpy as np

from realm.config.shared import (
    GRIPPER_CLOSED_QPOS,
    GRIPPER_OPEN_QPOS,
    LIFT_LARGE_THRESHOLDS,
    LIFT_SLIGHT_THRESHOLDS,
    MOVE_CLOSE_DISTANCE,
    PUSH_LIFTED_THRESHOLDS,
    PUSH_THRESHOLDS,
    REACH_BY_TOUCH_TASK_TYPES,
    SWITCH_TOGGLE_FRACTION,
)
from realm.environments import predicates as P
from tests.fakes import snapshot_predicates as SP
from realm.environments.spec import EnvState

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
    def from_objects(cls, name: str, objects) -> Body:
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

    def take(self, rows: np.ndarray, with_target: bool = True) -> Snapshot:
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
    def from_states(cls, states: Sequence[EnvState], main: str, target: str | None = None) -> Snapshot:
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
    def blank(cls, planned_openness: np.ndarray) -> Reference:
        n = len(planned_openness)
        return cls(pos0=np.zeros((n, 3)), quat0=np.zeros((n, 4)), openness0=np.array(planned_openness, float),
                   captured=np.zeros(n, bool), was_lifted=np.zeros(n, bool))

    def require(self, pending: np.ndarray) -> Reference:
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
    quat0 = ref.require(pending).quat0
    return (P.rotated(s.main.orientation, quat0) & P.kept_upright(quat0, s.main.orientation)
            & P.released(_touching(s)))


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
    if o.task_type == "put":
        target = s.target
        return P.within(s.main.position, np.clip(s.main.position, target.aabb_min, target.aabb_max), MOVE_CLOSE_DISTANCE)
    return P.within(s.main.position, s.target.position, MOVE_CLOSE_DISTANCE)


def _on_top(s):
    target = _target(s)
    return P.on_top_aabb(s.main.aabb_min, s.main.position, target.aabb_min, target.aabb_max)


def _place_into(s, ref, o, pending):
    target = _target(s)
    inside = P.inside_aabb(s.main.aabb_min, s.main.position, target.aabb_min, target.aabb_max)
    return SP.placed_into(_on_top(s), inside, _grasping(s, o))


def _place_onto(s, ref, o, pending):
    return SP.placed_into(_on_top(s), False, _grasping(s, o))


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
