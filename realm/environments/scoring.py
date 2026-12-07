"""DROID's scoring: its snapshot (env frame, xyzw), the Franka gripper's input adapter and its wave scorer.

The ladder, its checks and the per-env reference are the one implementation of ``realm.environments.ladder``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from realm.config.shared import CONTROL_HZ, GRIPPER_CLOSED_QPOS, GRIPPER_OPEN_QPOS, SWITCH_TOGGLE_FRACTION
from realm.environments import interior as I
from realm.environments import predicates as P
from realm.environments.ladder import Inputs, Rules, WaveScorer, task_rules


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


@dataclass(frozen=True)
class DroidOptions:
    """The gripper's drive joint open and closed; ``interiors``: each env's target ``interior.Interior`` (None for an
    env without a target), what PLACE_INTO and the placements' support read."""
    gripper_open: float = GRIPPER_OPEN_QPOS
    gripper_closed: float = GRIPPER_CLOSED_QPOS
    interiors: tuple | None = None


class DroidInputs(Inputs):
    """The ladder's inputs from a DROID :class:`Snapshot`: the Franka's two-finger gripper.

    Touch is the filtered force of all robot links on the main object; a grasp needs both finger pads in contact,
    the touch and the drive joint closed past ``FINGER_CLOSURE_FACTOR``; contact is a force above
    ``CONTACT_FORCE_EPS``. Positions are planned box centres; boxes the world boxes of the main and target objects'
    geometry where the env reads it (``object_snapshot.ObjectStateReader``), else the planned extent turned with the
    body; the target's frame is its box centre and orientation; the switch is on past ``SWITCH_TOGGLE_FRACTION`` of
    the main object's joint range.
    ``rows``: the wave's envs these inputs score (each one's target interior in ``options``)."""

    PROVIDES = frozenset({"contact", "fingers", "main", "target", "boxes", "openness", "switch", "closure", "frame"})

    def __init__(self, snapshot: "Snapshot", options: DroidOptions, rows=None):
        self.s, self.options, self.rows = snapshot, options, rows
        self.num_envs = snapshot.num_envs
        self.main_name = snapshot.main.name
        self.target_name = None if snapshot.target is None else snapshot.target.name

    def _main(self, name):
        if name not in (None, self.main_name):
            raise KeyError(f"DROID reads contacts of its main object only, not {name!r}")

    def touching(self, name=None):
        self._main(name)
        return P.contact(self.s.main_force)

    def grasped(self, name=None):
        self._main(name)
        return P.grasping(P.contact(self.s.finger_force), self.touching(), self.closure())

    def closure(self):
        o = self.options
        return P.finger_closure(self.s.gripper_q, o.gripper_open, o.gripper_closed)

    def target_frame(self):
        if self.s.target is None:
            raise KeyError("target")
        return self.s.target.position, self.s.target.orientation

    def target_interior(self):
        interiors = self.options.interiors
        if interiors is None:
            raise NotImplementedError("DroidInputs: no target interiors (droid_scorer target_interiors=)")
        rows = range(len(interiors)) if self.rows is None else self.rows
        return I.stack([interiors[i] for i in rows])

    def target_rest(self):
        interiors = self.options.interiors
        if interiors is None:
            raise NotImplementedError("DroidInputs: no target interiors (droid_scorer target_interiors=)")
        rows = range(len(interiors)) if self.rows is None else self.rows
        return I.rests([interiors[i] for i in rows])

    def finger_points(self):
        return self.s.finger_points

    def main_position(self):
        return self.s.main.position

    def main_quat(self):
        return self.s.main.orientation

    def target_position(self):
        return None if self.s.target is None else self.s.target.position

    def main_box(self):
        return np.stack((self.s.main.aabb_min, self.s.main.aabb_max), axis=-2)

    def main_bottom(self):
        return self.s.main.aabb_min[..., 2]

    def target_box(self):
        if self.s.target is None:
            raise KeyError("target")
        return np.stack((self.s.target.aabb_min, self.s.target.aabb_max), axis=-2)

    def openness(self):
        return self.s.main.openness()

    def reads_openness(self):
        return self.s.main.joint_pos is not None and self.s.main.joint_limits is not None

    def switch(self):
        return self.s.main.openness(), SWITCH_TOGGLE_FRACTION, False


#: The task types the DROID ladder scores. Listed, not derived: open_lid, close_lid, put_into_open, pick_from_open
#: and put_and_close (shared engine) also name only stages DroidInputs can feed.
DROID_TASK_TYPES = frozenset(
    {"put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer", "pour", "turn_faucet"})


def droid_ladders(table: Mapping) -> dict:
    "The DROID task types' entries of the one stage table (config/tasks/task_progressions.yaml), in its order."
    return {task: stages for task, stages in table.items() if task in DROID_TASK_TYPES}


def droid_rules(task_type: str, stages: Sequence[str]) -> Rules:
    """A DROID task's rules, as every robot's: the one hold table at CONTROL_HZ and the LIFT grasp gate (DROID specs
    carry no ``rubric:``)."""
    return task_rules(task_type, stages, None, CONTROL_HZ)


def droid_scorer(task_types: Sequence[str], ladders: Mapping[str, Sequence[str]], has_target: Sequence[bool], *,
                 gripper_open: float = GRIPPER_OPEN_QPOS, gripper_closed: float = GRIPPER_CLOSED_QPOS,
                 planned_openness: Sequence[float | None] | None = None,
                 target_interiors: Sequence | None = None) -> WaveScorer:
    """A DROID wave's scorer: rows grouped by (task type, has a target), :func:`droid_rules` of ``ladders``, the
    Franka's :class:`DroidInputs`; progress completed / K. ``target_interiors``: each env's target
    ``interior.Interior`` (None without a target; ``interior.interior_of`` of the plan's target)."""
    options = DroidOptions(gripper_open, gripper_closed, None if target_interiors is None else tuple(target_interiors))
    keys = list(zip(task_types, has_target))
    rows_of = {key: [i for i, k in enumerate(keys) if k == key] for key in dict.fromkeys(keys)}
    single = len(rows_of) == 1
    return WaveScorer(keys, lambda key: droid_rules(key[0], tuple(ladders[key[0]])),
                      lambda key, part: DroidInputs(part, options, None if single else rows_of[key]),
                      part=lambda snapshot, rows, key: snapshot.take(rows, key[1]),
                      planned=planned_openness if planned_openness is not None else [None] * len(task_types))
