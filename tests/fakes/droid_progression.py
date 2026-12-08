"""The 1.x per-env ladder (``TaskProgression``) as a view of one ``WaveScorer`` row, and ``snapshot_from_states``: a
DROID ``Snapshot`` stacked from ``EnvState``s.

Commit 6 of d2 (planner A37.3, the 1.x facades) removed both from ``realm``: the DROID driver reads the wave scorer
through ``env_logic.DroidWaveLogic``'s per-env reads. The tests that compare the one scorer with the legacy ladders of
main 91ca724 env by env keep them here, with the behaviour ``realm/environments/task_progression.py`` and
``Snapshot.from_states`` had at da2c93b.
"""
from __future__ import annotations

from collections.abc import MutableMapping
from types import SimpleNamespace
from collections.abc import Sequence

import numpy as np

from realm.config.shared import GRIPPER_CLOSED_QPOS, GRIPPER_OPEN_QPOS
from realm.environments import predicates
from realm.environments.env_logic import task_progressions
from realm.environments.ladder import STAGE_CHECKS, Reference, StageLadder, WaveScorer
from realm.environments.scoring import Body, Snapshot, droid_scorer
from realm.environments.spec import EnvState


def body_from_objects(name: str, objects) -> Body:
    "One row per ``spec.ObjectState`` (one per env)."
    joints = [o.joint_pos for o in objects]
    limits = [o.joint_limits for o in objects]
    return Body(name=name, position=np.array([o.position for o in objects], float),
                orientation=np.array([o.orientation for o in objects], float),
                aabb_min=np.array([o.aabb_min for o in objects], float),
                aabb_max=np.array([o.aabb_max for o in objects], float),
                joint_pos=np.array(joints, float) if all(j is not None for j in joints) else None,
                joint_limits=np.array(limits, float) if all(lim is not None for lim in limits) else None)


def snapshot_from_states(states: Sequence[EnvState], main: str, target: str | None = None) -> Snapshot:
    """Stack one ``EnvState`` per env; ``target`` is None (no target body) when absent from any of them."""
    has_target = target is not None and all(target in s.objects for s in states)
    target_forces = [s.robot_contact_force.get(target) for s in states] if has_target else [None]
    return Snapshot(
        main=body_from_objects(main, [s.obj(main) for s in states]),
        target=body_from_objects(target, [s.obj(target) for s in states]) if has_target else None,
        finger_points=np.array([np.asarray(s.finger_positions, float).reshape(-1, 3) for s in states]),
        finger_force=np.array([s.finger_contact_force.get(main, (0.0, 0.0)) for s in states], float),
        main_force=np.array([s.robot_contact_force.get(main, 0.0) for s in states], float),
        target_force=(np.array(target_forces, float) if all(f is not None for f in target_forces) else None),
        gripper_q=np.array([s.gripper_joint_pos for s in states], float),
        ee_position=np.array([s.ee_position for s in states], float),
        ee_orientation=np.array([s.ee_orientation for s in states], float),
        joint_pos=np.array([s.joint_pos for s in states], float),
        env_contact=np.array([s.robot_env_contact for s in states], bool),
        self_contact=np.array([s.robot_self_contact for s in states], bool))


def row_reset(wave: WaveScorer, snapshot, rows, clear: bool = True) -> None:
    """``WaveScorer.reset`` of the envs ``rows`` only, as it was until d2's commit 6: their ladders and memory cleared
    (unless not ``clear``), then their references captured from ``snapshot`` (a one-env snapshot feeds each)."""
    for g, (group, key, scorer) in enumerate(wave.groups):
        local = [wave.where[env][1] for env in rows if wave.where[env][0] == g]
        if not local:
            continue
        if clear:
            blank = Reference.blank(wave.planned[group])
            scorer.ladder.done[local], scorer.ladder.hold[local] = False, 0
            for name in ("pos0", "quat0", "openness0", "captured", "was_lifted", "bottom0"):
                getattr(scorer.reference, name)[local] = getattr(blank, name)[local]
        scorer._values = {}
        if snapshot is not None:
            x, ref = wave.inputs_of(key, snapshot), scorer.reference
            pick = (lambda a: a[0]) if x.num_envs == 1 and len(ref.captured) != 1 else (lambda a: a[local])
            ref.pos0[local], ref.quat0[local] = pick(x.main_position()), pick(x.main_quat())
            ref.bottom0[local] = pick(x.main_bottom())
            if x.reads_openness():
                ref.openness0[local] = pick(x.openness())
            ref.captured[local] = True


def row_check(wave: WaveScorer, stage: str, snapshot, env: int, own: bool = False) -> bool:
    """``stage`` on a one-env ``snapshot`` against env ``env``'s memory, which it does not change (``own``: a one-env
    wave's own memory, which PUSH updates): ``WaveScorer.check`` until d2's commit 6."""
    (_, key, scorer), row = wave.groups[wave.where[env][0]], wave.where[env][1]
    ref = scorer.reference
    if not own:
        ref = Reference(*(None if value is None else value[row:row + 1].copy()
                          for value in (ref.pos0, ref.quat0, ref.openness0, ref.captured, ref.was_lifted,
                                        ref.source0)), nan_openness_read=ref.nan_openness_read)
    return bool(STAGE_CHECKS[stage](wave.inputs_of(key, snapshot), ref, scorer.rules, np.ones(1, bool))[0])


class StageFlags(MutableMapping):
    """``stage -> done`` for one env of a ladder, in stage order; writes go to the ladder."""

    def __init__(self, ladder: StageLadder, env: int = 0):
        self._ladder, self._env = ladder, env
        self._index = {stage: k for k, stage in enumerate(ladder.stage_names)}

    def __getitem__(self, stage):
        return bool(self._ladder.done[self._env, self._index[stage]])

    def __setitem__(self, stage, done):
        self._ladder.done[self._env, self._index[stage]] = done

    def __delitem__(self, stage):
        raise TypeError("a ladder's stages are fixed")

    def __iter__(self):
        return iter(self._ladder.stage_names)

    def __len__(self):
        return len(self._ladder.stage_names)


class TaskProgression:
    """One env's ladder: its own one-env WaveScorer (constructed), or a read-only row view of a wave's (``row``;
    ``observed()``: the EnvStates the wave last observed, whose rows are answered from the wave's values)."""

    def __init__(self, task_type: str, main_name: str, target_name: str | None = None, *,
                 gripper_open: float = GRIPPER_OPEN_QPOS, gripper_closed: float = GRIPPER_CLOSED_QPOS,
                 init_joint_openness: float | None = None, rubrics: dict | None = None, target_interior=None):
        rubrics = rubrics if rubrics is not None else task_progressions()
        if task_type not in rubrics:
            raise KeyError(f"no rubric for task_type {task_type!r} (known: {sorted(rubrics)})")
        scorer = droid_scorer([task_type], rubrics, [True], gripper_open=gripper_open, gripper_closed=gripper_closed,
                              planned_openness=[init_joint_openness],
                              target_interiors=None if target_interior is None else [target_interior])
        self._last = None
        self._attach(scorer, 0, main_name, target_name, owner=True, observed=lambda: self._last)

    @classmethod
    def row(cls, wave: WaveScorer, env: int, main_name: str, target_name: str | None,
            observed=lambda: None) -> TaskProgression:
        """Env ``env`` of a wave's scorer, read only: the scorer's owner advances it."""
        progression = cls.__new__(cls)
        progression._attach(wave, env, main_name, target_name, owner=False, observed=observed)
        return progression

    def _attach(self, wave, env, main_name, target_name, owner, observed):
        group, self._row = wave.where[env]
        self._scorer = wave.groups[group][2]
        self._wave, self._env, self._owner, self._observed = wave, env, owner, observed
        self.task_type = self._scorer.rules.task_type
        self.main_name, self.target_name = main_name, target_name
        planned = wave.planned[env]
        self.planned_joint_openness = None if np.isnan(planned) else float(planned)
        self.stages = StageFlags(self._scorer.ladder, self._row)
        self.success_conditions = {stage: (lambda state, stage=stage: self._check(stage, state))
                                   for stage in STAGE_CHECKS}

    def __getattr__(self, name):
        "``check_<stage>`` (1.x names: check_grasp, check_touch, check_push, ...)."
        if name.startswith("check_") and name[6:].upper() in STAGE_CHECKS:
            return lambda state: self._check(name[6:].upper(), state)
        raise AttributeError(name)

    def _snapshot(self, state: EnvState) -> Snapshot:
        return snapshot_from_states([state], self.main_name, self.target_name)

    def reset(self, state: EnvState | None = None) -> None:
        """Clear every stage flag and the PUSH memory; capture the reference pose if a state is given."""
        snapshot = None if state is None else self._snapshot(state)
        self._wave.reset(snapshot) if self._owner else row_reset(self._wave, snapshot, [self._env])

    def capture_reference(self, state: EnvState) -> None:
        """Record the main's pose (and drawer openness) as the baseline; ``update`` captures it if nothing did."""
        snapshot = self._snapshot(state)
        self._wave.reset(snapshot, clear=False) if self._owner else row_reset(self._wave, snapshot, [self._env], False)

    @property
    def reference_captured(self) -> bool:
        return bool(self._scorer.reference.captured[self._row])

    @property
    def mo_pos_orig(self):
        ref = self._scorer.reference
        return ref.pos0[self._row] if ref.captured[self._row] else None

    @mo_pos_orig.setter
    def mo_pos_orig(self, position):
        ref = self._scorer.reference
        ref.captured[self._row] = position is not None
        if position is not None:
            ref.pos0[self._row] = position

    @property
    def mo_rot_orig(self):
        ref = self._scorer.reference
        return ref.quat0[self._row] if ref.captured[self._row] else None

    @mo_rot_orig.setter
    def mo_rot_orig(self, quat):
        self._scorer.reference.quat0[self._row] = quat

    @property
    def mo_bottom_orig(self):
        "The main object's reference box bottom (LIFT_*)."
        return self._scorer.reference.bottom0[self._row]

    @mo_bottom_orig.setter
    def mo_bottom_orig(self, z):
        self._scorer.reference.bottom0[self._row] = z

    @property
    def init_openness_fraction(self) -> float | None:
        value = self._scorer.reference.openness0[self._row]
        return None if np.isnan(value) else float(value)

    @init_openness_fraction.setter
    def init_openness_fraction(self, value):
        self._scorer.reference.openness0[self._row] = np.nan if value is None else value

    @property
    def was_lifted(self) -> bool:
        return bool(self._scorer.reference.was_lifted[self._row])

    @was_lifted.setter
    def was_lifted(self, value):
        self._scorer.reference.was_lifted[self._row] = value

    def first_incomplete_stage(self) -> str | None:
        ladder = self._scorer.ladder
        return next((stage for stage, done in zip(ladder.stage_names, ladder.done[self._row]) if not done), None)

    @property
    def fraction(self) -> float:
        return sum(1 for done in self.stages.values() if done) / len(self.stages)

    def update(self, state: EnvState) -> float:
        """Advance the ladder on ``state``; completed stages / K (a row view: the wave's ladder as it stands)."""
        if not self._owner:
            return float(self._scorer.ladder.progress()[self._row])
        self._last = [state]
        return float(self._wave.update(self._snapshot(state))[0])

    def _check(self, stage: str, state: EnvState) -> bool:
        """The stage for ``state``: the scorer's wave value when it last observed ``state``, else evaluated alone
        against this row's memory (a row view: a copy of it, unchanged)."""
        observed = self._observed()
        if observed is not None and observed[self._env] is state:
            return bool(self._scorer.value(stage)[self._row])
        return row_check(self._wave, stage, self._snapshot(state), self._env, own=self._owner)

    def get_mo_joint_openness_fraction(self, state) -> float:
        return predicates.joint_openness(state.obj(self.main_name))


def env_rows(env) -> list:
    "A ``DroidWaveLogic``'s per-env ladders as row views of its scorer (what ``env._progress`` held before commit 6)."
    return [TaskProgression.row(env.scorer, i, main, target, observed=lambda: getattr(env, "_states", None))
            for i, (main, target) in enumerate(zip(env._main_names, env._target_names))]


class ViewEnv:
    """A DROID env's per-env reads (``env_logic.DroidWaveLogic``, what ``realm.rollout`` reads) over 1.x-style view
    objects (``task_type``, ``instruction``, ``spec``, ``get_ee_pose()``, ``check_grasp_condition()``, ...): the
    tests that script one env through such a view keep their scripts."""

    def __init__(self, *views):
        self.views = views
        first = views[0]
        self.definition = SimpleNamespace(name=getattr(first, "robot_name", "DROID"))
        self.ee_control = getattr(first, "ee_control", False)
        specs = [SimpleNamespace(**vars(getattr(v, "spec", SimpleNamespace())),
                                 task_type=getattr(v, "task_type", None), instruction=getattr(v, "instruction", None),
                                 robot=SimpleNamespace(control=getattr(v, "control_mode", None))) for v in views]
        self.plan = SimpleNamespace(num_envs=len(views), env_specs=specs)
        self.num_envs = len(views)

    def ee_pose(self, i):
        return self.views[i].get_ee_pose()

    def contact_pair(self, i):
        return self.views[i].check_collisions()

    def grasping(self, i):
        return self.views[i].check_grasp_condition()

    def placed_on_target(self, i):
        return self.views[i].is_placed_on_target()

    def stage_done(self, i):
        return self.views[i].task_progression

    def poses_of(self, i):
        return self.views[i].object_poses()

    def collision_flags(self, active=None):
        flags = np.zeros((self.num_envs, 2), bool)
        for i in range(self.num_envs) if active is None else np.flatnonzero(active):
            flags[i] = self.contact_pair(i)
        return flags
