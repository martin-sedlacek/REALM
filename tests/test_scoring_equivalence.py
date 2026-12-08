"""The stage ladder scores exactly as the scorer it replaced, on random DROID waves.

``LegacyTaskProgression`` (end of file) is the scorer of ``main`` at 91ca724, verbatim apart from its name and one
deliberate rule change (1.5.0, upstream issue #54): ROTATED also requires the object not tipped since the reset and
released (``check_rotated``); put's MOVE_CLOSE measures to the target's box (``check_move_close``, issue #51);
open_drawer's TOUCH_AND_MOVE_JOINT needs the drawer opened (the live predicate). The
legacy default path (``vectorized_scoring`` off: the scalar ladder for one env,
batch status plus per-env checks for more) is the reference; every comparison is exact equality.
Random frames drive random stage sequences: holds, stages that pass and then fail again, LIFT without
the grasp, and reference captures in the middle of an episode.
"""

from __future__ import annotations

import copy
from collections import OrderedDict

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.shared import (
    GRIPPER_CLOSED_QPOS,
    GRIPPER_OPEN_QPOS,
    LIFT_LARGE_THRESHOLDS,
    LIFT_SLIGHT_THRESHOLDS,
    PUSH_LIFTED_THRESHOLDS,
    PUSH_THRESHOLDS,
)
from realm.environments import predicates
from realm.environments.ladder import (
    StageLadder,
    stage_lists,
)
from realm.environments.env_logic import task_progressions
from realm.environments.scoring import droid_scorer
from realm.environments.spec import EnvState, ObjectState
from tests.fakes.droid_progression import TaskProgression, snapshot_from_states

STAGES = stage_lists()


def first_incomplete(ladder, env):
    "Env ``env``'s first stage not done on ``ladder``, or None (``StageLadder.first_incomplete`` until d2's commit 6)."
    return next((stage for stage, done in zip(ladder.stage_names, ladder.done[env]) if not done), None)

TASK_PROGRESS_RUBRICS = task_progressions()
#: Stages P6s2a defined (ARRANGED, POUR, MOVE_JOINT_*; turn_faucet's TOUCH_AND_MOVE_JOINT): the legacy scorers had
#: none (shared: refused at construction; DROID: POUR always False, MOVE_JOINT_* the 1.x open-or-closed pairs,
#: turn_faucet's TOUCH_AND_MOVE_JOINT raised). tests/test_one_ladder.py pins them by value.
DEFINED_BY_P6S2A = {"ARRANGED", "POUR", "MOVE_JOINT_SMALL", "MOVE_JOINT_LARGE", "MOVE_JOINT_FULL"}
#: Stages defined since P6s2a (no legacy scorer has them); none in the DROID suite.
DEFINED_SINCE = set()


def redefined(task_type: str) -> set:
    "The stages of ``task_type`` whose check P6s2a (or a later stage, DEFINED_SINCE) defined."
    return {stage for stage in STAGES[task_type]
            if stage in DEFINED_BY_P6S2A | DEFINED_SINCE
            or (stage == "TOUCH_AND_MOVE_JOINT" and task_type == "turn_faucet")}


def unchanged_prefix(task_type: str) -> int:
    "How many leading stages of ``task_type`` score as before (the whole ladder for every type P6s2a left alone)."
    stages = STAGES[task_type]
    return next((k for k, stage in enumerate(stages) if stage in redefined(task_type)), len(stages))


def droid_wave(task_type: str, stages, n: int, planned_openness=None):
    "A DROID wave of ``n`` envs of one task type (``scoring.droid_scorer``: one group, one ladder of ``stages``)."
    return droid_scorer([task_type] * n, {task_type: list(stages)}, [True] * n, planned_openness=planned_openness)


def droid_checks_only(monkeypatch) -> None:
    """DROID scorers built from here on take their rules without holds or the LIFT grasp gate (the references' rules),
    and every scorer the stage rules before the scoring package (``tests/fakes/pre_package_rules.py``)."""
    from realm.environments import scoring
    from realm.environments.ladder import Rules
    from tests.fakes.pre_package_rules import pre_package_rules

    pre_package_rules(monkeypatch)

    # raising=False: before P6s2b (iii) the scorer took these rules itself
    monkeypatch.setattr(scoring, "droid_rules", lambda task_type, stages: Rules(task_type, tuple(stages)),
                        raising=False)


def stages_completed(progress, count) -> np.ndarray:
    """The completed-stage count behind a DROID progress value (``count``: stages per ladder, scalar or per env).

    The legacy and frozen scorers give a float sum of 1/K, the live one m / K (P6s2b (i): 0.6000000000000001 is 0.6
    now); the equality sweeps compare the count m, which both forms give exactly."""
    return np.rint(np.asarray(progress, float) * np.asarray(count)).astype(int)


@pytest.fixture(autouse=True)
def _droid_checks_only(monkeypatch):
    """Re-pin (P6s2b (iii)-(iv)): this module compares DROID's checks and ladder walk with references that have no
    holds and no LIFT gate (main 91ca724, frozen 056dcf5), so its DROID scorers run without them too; DROID's holds
    and gate are pinned both ways in test_one_ladder."""
    droid_checks_only(monkeypatch)


LINKS = {"left": ["l1", "l2"], "right": ["r1", "r2"]}


# ------------------------------------------------------------------------------------------------
# the ladder alone
# ------------------------------------------------------------------------------------------------
def _reference_walk(stages, holds, lift_grasp, done, hold, outcomes, grasped):
    "The legacy scalar ladder (Rubric._update_scalar) on scripted outcomes."
    for i in range(len(done)):
        for k, stage in enumerate(stages):
            if done[i, k]:
                continue
            ok = bool(outcomes[i, k])
            if stage.startswith("LIFT") and lift_grasp:
                ok = ok and bool(grasped[i])
            hold[i, k] = hold[i, k] + 1 if ok else 0
            if hold[i, k] >= holds.get(stage, 1):
                done[i, k] = True
                continue
            break


@pytest.mark.parametrize("seed", range(6))
def test_ladder_matches_the_scalar_walk_on_scripted_outcomes(seed):
    rng = np.random.default_rng(seed)
    stages = ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_INTO"][: rng.integers(1, 6)]
    holds = {s: int(rng.integers(1, 4)) for s in stages if rng.random() < .5}
    lift_grasp = bool(rng.random() < .5)
    n = int(rng.integers(1, 12))
    ladder = StageLadder(stages, holds, lift_grasp)
    ladder.reset(n)
    done, hold = np.zeros((n, len(stages)), bool), np.zeros((n, len(stages)), int)
    seen = []
    for _ in range(60):
        outcomes, grasped = rng.random((n, len(stages))) < .7, rng.random(n) < .6
        _reference_walk(stages, holds, lift_grasp, done, hold, outcomes, grasped)
        asked = []

        def check(stage, pending, outcomes=outcomes, asked=asked):
            asked.append((stage, pending.copy()))
            return outcomes[:, stages.index(stage)].copy()

        result = ladder.advance(check, lambda grasped=grasped: grasped)
        np.testing.assert_array_equal(result, done)
        np.testing.assert_array_equal(ladder.hold, hold)
        assert all(p.any() for _, p in asked)
        seen.append(done.sum())
    assert ladder.completed().tolist() == np.cumprod(done, axis=1).sum(axis=1).tolist()
    assert max(seen) > 0
    ladder.reset(n)
    assert not ladder.done.any() and not ladder.hold.any() and first_incomplete(ladder, 0) == stages[0]


def test_ladder_holds_count_consecutive_updates_and_restart_on_a_miss():
    ladder = StageLadder(["REACH", "LIFT_SLIGHT"], {"LIFT_SLIGHT": 3}, lift_requires_grasp=True)
    ladder.reset(1)
    yes = lambda stage, pending: np.ones(1, bool)  # noqa: E731
    ladder.advance(yes, lambda: np.zeros(1, bool))        # lifted without the grasp: no hold
    assert ladder.hold.tolist() == [[1, 0]] and first_incomplete(ladder, 0) == "LIFT_SLIGHT"
    ladder.advance(yes, lambda: np.ones(1, bool))
    ladder.advance(yes, lambda: np.ones(1, bool))
    ladder.advance(yes, lambda: np.zeros(1, bool))        # a miss restarts the count
    assert ladder.hold.tolist() == [[1, 0]]
    for _ in range(3):
        done = ladder.advance(yes, lambda: np.ones(1, bool))
    assert done.tolist() == [[True, True]] and first_incomplete(ladder, 0) is None
    assert ladder.advance(lambda stage, pending: pytest.fail("done stages are not re-checked")).all()


# ------------------------------------------------------------------------------------------------
# DROID: every task type, random snapshots
# ------------------------------------------------------------------------------------------------
TARGETED = {"put", "stack", "pour"}
ARTICULATED = {"push", "open_drawer", "close_drawer", "turn_faucet"}


def _droid_states(task_type, n, rng, limits):
    "``n`` random EnvStates for one step: mostly near-success geometry and contact, some misses."
    states = []
    for i in range(n):
        t = rng.uniform(-.1, .1, 3)
        th, mh = rng.uniform(.04, .1, 3), rng.uniform(.01, .05, 3)
        m = t + rng.normal(0, .07, 3)
        if rng.random() < .3:
            m = t + [0, 0, th[2] + mh[2] + rng.normal(0, .004)]
        elif rng.random() < .3:
            m = t + rng.normal(0, .01, 3)
        quat = Rotation.random(random_state=int(rng.integers(1 << 30))).as_quat()
        if rng.random() < .6:
            quat = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi)).as_quat()
        joint = float(rng.uniform(limits[i][0] - .05, limits[i][1] + .05)) if task_type in ARTICULATED else None
        objects = {"m": ObjectState(name="m", position=m, orientation=quat, aabb_min=m - mh, aabb_max=m + mh,
                                    joint_pos=joint, joint_limits=limits[i] if joint is not None else None)}
        if task_type in TARGETED:
            objects["t"] = ObjectState(name="t", position=t, orientation=np.array([0, 0, 0, 1.]),
                                       aabb_min=t - th, aabb_max=t + th)
        touch = rng.random() < .7
        fingers = np.where(rng.random(2) < .8, rng.uniform(.5, 3, 2), 0.).astype(np.float32)
        states.append(EnvState(
            objects=objects, finger_positions=m + rng.normal(0, .05, (2, 3)),
            gripper_joint_pos=float(rng.uniform(GRIPPER_OPEN_QPOS, GRIPPER_CLOSED_QPOS)),
            ee_position=rng.normal(size=3), ee_orientation=Rotation.random(random_state=i).as_quat(),
            joint_pos=rng.normal(size=7), finger_contact_force={"m": fingers},
            robot_contact_force={"m": float(rng.uniform(.5, 2)) if touch else 0.0},
            robot_env_contact=bool(rng.random() < .1), robot_self_contact=bool(rng.random() < .1)))
    return states


def _progressions(cls, task_type, n, rng):
    target = "t" if task_type in TARGETED else None
    openness = [float(rng.uniform(0, 1)) if task_type in ARTICULATED and rng.random() < .5 else None
                for _ in range(n)]
    return [cls(task_type, "m", target, init_joint_openness=o) for o in openness]


@pytest.mark.parametrize("task_type", sorted(TASK_PROGRESS_RUBRICS))
def test_droid_progression_scores_as_the_legacy_ladder(task_type):
    n, rng = 6, np.random.default_rng([3, *map(ord, task_type)])
    limits = [tuple(sorted(rng.uniform(-.5, .5, 2))) for _ in range(n)]
    seed = int(rng.integers(1 << 30))
    legacy = _progressions(LegacyTaskProgression, task_type, n, np.random.default_rng(seed))
    new = _progressions(TaskProgression, task_type, n, np.random.default_rng(seed))
    passed, prefix, skip = 0, unchanged_prefix(task_type), redefined(task_type)
    for step in range(60):
        states = _droid_states(task_type, n, rng, limits)
        if step in (0, 25):
            for scorers in (legacy, new):
                for p in scorers:
                    p.reset()
        if step in (5, 40):                                   # the warmup's capture, and a late one
            for scorers in (legacy, new):
                for p, state in zip(scorers, states):
                    p.capture_reference(state)
        for i, (old, cur, state) in enumerate(zip(legacy, new, states)):
            try:
                expected = old.update(state)
            except NotImplementedError:                        # turn_faucet: no legacy drawer delta
                assert skip
                expected = None
            got = cur.update(state)
            if skip:                                           # the stages before the first P6s2a defined
                assert list(cur.stages.items())[:prefix] == list(old.stages.items())[:prefix], (step, i)
            else:
                count = len(old.stages)
                assert stages_completed(got, count) == stages_completed(expected, count), (step, i)
                assert type(got) is float and type(expected) is float, (step, i)
                assert list(cur.stages.items()) == list(old.stages.items()), (step, i)
                assert cur.first_incomplete_stage() == old.first_incomplete_stage()
                assert cur.fraction == old.fraction
            assert cur.was_lifted == old.was_lifted
            assert cur.reference_captured == old.reference_captured
            np.testing.assert_array_equal(cur.mo_pos_orig, old.mo_pos_orig)
            np.testing.assert_array_equal(cur.mo_rot_orig, old.mo_rot_orig)
            assert cur.init_openness_fraction == old.init_openness_fraction
            for stage, checker in old.success_conditions.items():
                if stage == "PUSH" or stage in skip | DEFINED_BY_P6S2A:   # PUSH: test_droid_push_memory_...
                    continue
                try:
                    wanted = bool(checker(state))
                except Exception as error:                     # noqa: BLE001 - the same failure, not a score
                    with pytest.raises(type(error)):
                        cur.success_conditions[stage](state)
                    continue
                assert bool(cur.success_conditions[stage](state)) == wanted, (step, i, stage)
            passed += any(old.stages.values())
    assert passed, "the fixture never passes a stage"


@pytest.mark.parametrize("task_type", sorted(TASK_PROGRESS_RUBRICS))
def test_droid_scorer_scores_a_wave_as_the_legacy_ladders_per_env(task_type):
    n, rng = 7, np.random.default_rng([11, *map(ord, task_type)])
    limits = [tuple(sorted(rng.uniform(-.5, .5, 2))) for _ in range(n)]
    seed = int(rng.integers(1 << 30))
    legacy = _progressions(LegacyTaskProgression, task_type, n, np.random.default_rng(seed))
    target = legacy[0].target_name
    scorer = droid_wave(task_type, TASK_PROGRESS_RUBRICS[task_type], n,
                        planned_openness=[p.planned_joint_openness for p in legacy])
    for step in range(60):
        states = _droid_states(task_type, n, rng, limits)
        snapshot = snapshot_from_states(states, "m", target)
        if step == 30:
            scorer.reset()
            for p in legacy:
                p.reset()
        if step in (5, 45):
            scorer.reset(snapshot, clear=False)
            for p, state in zip(legacy, states):
                p.capture_reference(state)
        expected = []
        for p, state in zip(legacy, states):
            try:
                expected.append(p.update(state))
            except NotImplementedError:                       # turn_faucet: no legacy drawer delta
                expected.append(None)
        rewards = scorer.update(snapshot)
        prefix = unchanged_prefix(task_type)
        if prefix == len(scorer.one.ladder.stage_names):
            count = len(scorer.one.ladder.stage_names)
            np.testing.assert_array_equal(stages_completed(rewards, count), stages_completed(expected, count),
                                          err_msg=f"step {step}")
        np.testing.assert_array_equal(scorer.one.ladder.done[:, :prefix],
                                      [list(p.stages.values())[:prefix] for p in legacy])
        np.testing.assert_array_equal(scorer.one.reference.was_lifted, [p.was_lifted for p in legacy])
        np.testing.assert_array_equal(scorer.one.reference.pos0, [p.mo_pos_orig for p in legacy])


def test_snapshot_stacks_env_states_and_tolerates_a_missing_target():
    rng = np.random.default_rng(2)
    states = _droid_states("put", 3, rng, [(0., 1.)] * 3)
    snapshot = snapshot_from_states(states, "m", "t")
    assert snapshot.num_envs == 3 and snapshot.finger_points.shape == (3, 2, 3)
    np.testing.assert_array_equal(snapshot.main.aabb_max, [s.obj("m").aabb_max for s in states])
    np.testing.assert_array_equal(snapshot.finger_force, [s.finger_contact_force["m"] for s in states])
    assert snapshot.main.joint_pos is None and snapshot.target_force is None
    assert snapshot_from_states(states, "m", "absent").target is None
    articulated = _droid_states("push", 2, rng, [(0., .3), (-1., 1.)])
    body = snapshot_from_states(articulated, "m").main
    np.testing.assert_array_equal(body.openness(),
                                  [predicates.joint_openness(s.obj("m")) for s in articulated])
    with pytest.raises(ValueError, match="degenerate"):
        snapshot_from_states(_droid_states("push", 1, rng, [(.2, .2)]), "m").main.openness()


def test_droid_push_memory_matches_the_legacy_checker():
    rng = np.random.default_rng(5)
    limits = [(-.2, .3)]
    old, cur = LegacyTaskProgression("push", "m", None), TaskProgression("push", "m", None)
    first = _droid_states("push", 1, rng, limits)[0]
    old.reset(first)
    cur.reset(first)
    for _ in range(80):
        state = _droid_states("push", 1, rng, limits)[0]
        assert bool(cur.check_push(state)) == bool(old.check_push(state))
        assert cur.was_lifted == old.was_lifted


class LegacyTaskProgression:
    def __init__(self, task_type: str, main_name: str, target_name: str | None = None, *,
                 gripper_open: float = GRIPPER_OPEN_QPOS, gripper_closed: float = GRIPPER_CLOSED_QPOS,
                 init_joint_openness: float | None = None, rubrics: dict | None = None):
        rubrics = rubrics if rubrics is not None else TASK_PROGRESS_RUBRICS
        if task_type not in rubrics:
            raise KeyError(f"no rubric for task_type {task_type!r} (known: {sorted(rubrics)})")
        self.task_type = task_type
        self.main_name = main_name
        self.target_name = target_name
        self.gripper_open = gripper_open
        self.gripper_closed = gripper_closed
        self.planned_joint_openness = init_joint_openness
        self.stages: OrderedDict = copy.deepcopy(rubrics[task_type])

        self.success_conditions = {
            "REACH": self.check_reach,
            "GRASP": self.check_grasp,
            "TOUCH": self.check_touch,
            "LIFT_SLIGHT": self.check_lift_slight,
            "LIFT_LARGE": self.check_lift_large,
            "ROTATED": self.check_rotated,
            "PUSH": self.check_push,
            "MOVE_CLOSE": self.check_move_close,
            "PLACE_INTO": self.check_place_into,
            "PLACE_ONTO": self.check_place_onto,
            "TOUCH_AND_MOVE_JOINT": self.check_touching_and_moved_mo_joint,
            "OPEN_JOINT_SMALL": self.check_opened_mo_joint_small,
            "OPEN_JOINT_LARGE": self.check_opened_mo_joint_large,
            "OPEN_JOINT_FULL": self.check_opened_mo_joint_full,
            "CLOSE_JOINT_SMALL": self.check_closed_mo_joint_small,
            "CLOSE_JOINT_LARGE": self.check_closed_mo_joint_large,
            "CLOSE_JOINT_FULL": self.check_closed_mo_joint_full,
            "MOVE_JOINT_SMALL": self.check_moved_mo_joint_small,
            "MOVE_JOINT_LARGE": self.check_moved_mo_joint_large,
            "MOVE_JOINT_FULL": self.check_moved_mo_joint_full,
            "TOGGLED_ON": self.check_toggled_on,
            "POUR": self.check_pour,
        }
        self.reset()

    # ------------------------------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------------------------------
    def reset(self, state: EnvState | None = None) -> None:
        """Clear every stage flag and the PUSH memory; capture the reference pose if a state is given."""
        for k in self.stages:
            self.stages[k] = False
        self.was_lifted = False
        self.mo_pos_orig = None
        self.mo_rot_orig = None
        self.init_openness_fraction = self.planned_joint_openness
        if state is not None:
            self.capture_reference(state)

    def capture_reference(self, state: EnvState) -> None:
        """Record the main object's pose (and the drawer's measured openness) as the baseline.

        1.x captured this after warmup; the environment calls it at the same point. ``update``
        captures it on its first call if nothing did."""
        mo = state.obj(self.main_name)
        self.mo_pos_orig = np.array(mo.position, float)
        self.mo_rot_orig = np.array(mo.orientation, float)
        if mo.joint_pos is not None and mo.joint_limits is not None:
            self.init_openness_fraction = predicates.joint_openness(mo)

    @property
    def reference_captured(self) -> bool:
        return self.mo_pos_orig is not None

    def first_incomplete_stage(self) -> str | None:
        return next((s for s, done in self.stages.items() if not done), None)

    @property
    def fraction(self) -> float:
        return sum(1 for done in self.stages.values() if done) / len(self.stages)

    def update(self, state: EnvState) -> float:
        """Advance the ladder on ``state``; returns the completed fraction in [0, 1]."""
        if not self.reference_captured:
            self.capture_reference(state)
        reward = 0.0
        for stage, is_completed_flag in self.stages.items():
            checker = self.success_conditions.get(stage)
            if checker is None:
                raise KeyError(f"rubric stage {stage!r} has no checker in success_conditions")
            if is_completed_flag or checker(state):
                if not is_completed_flag:
                    self.stages[stage] = True
                reward += 1 / len(self.stages)
            else:
                break
        assert 0.0 <= reward <= 1.0 + 1e-9
        return min(reward, 1.0)

    # ------------------------------------------------------------------------------------------
    # checkers (each takes the EnvState; one per rubric stage name)
    # ------------------------------------------------------------------------------------------
    def check_reach(self, state):
        return predicates.reached(state, self.main_name, self.task_type)

    def check_grasp(self, state):
        return predicates.is_grasping(state, self.main_name, gripper_open=self.gripper_open,
                                      gripper_closed=self.gripper_closed)

    def check_touch(self, state):
        return predicates.is_touching(state, self.main_name)

    def check_rotated(self, state):
        quat = state.obj(self.main_name).orientation
        return bool(predicates.rotated(quat, self.mo_rot_orig) and predicates.kept_upright(self.mo_rot_orig, quat)
                    and not predicates.is_touching(state, self.main_name))

    def _lift_and_distance(self, state, thresholds):
        return predicates.lift_and_distance(state.obj(self.main_name).position, self.mo_pos_orig,
                                            distance_threshold=thresholds[0],
                                            lift_threshold=thresholds[1])

    def check_lift_slight(self, state):
        return self._lift_and_distance(state, LIFT_SLIGHT_THRESHOLDS)

    def check_lift_large(self, state):
        return self._lift_and_distance(state, LIFT_LARGE_THRESHOLDS)

    def check_push(self, state):
        push_cond = self._lift_and_distance(state, PUSH_THRESHOLDS)
        is_lifted = self._lift_and_distance(state, PUSH_LIFTED_THRESHOLDS)
        self.was_lifted = is_lifted or self.was_lifted
        return push_cond and predicates.is_touching(state, self.main_name) and not self.was_lifted

    def check_move_close(self, state):
        if self.target_name is None:
            raise ValueError(f"{self.task_type}: MOVE_CLOSE needs a target object")
        if self.task_type == "put":
            mo, target = state.obj(self.main_name), state.obj(self.target_name)
            nearest = np.clip(mo.position, target.aabb_min, target.aabb_max)
            return bool(predicates.within(mo.position, nearest, predicates.MOVE_CLOSE_DISTANCE))
        return predicates.move_close(state, self.main_name, self.target_name)

    def check_place_into(self, state):
        mo, target = state.obj(self.main_name), state.obj(self.target_name)
        return predicates.placed_into(predicates.on_top(mo, target), predicates.inside(mo, target),
                                      self.check_grasp(state))

    def check_place_onto(self, state):
        mo, target = state.obj(self.main_name), state.obj(self.target_name)
        return predicates.placed_into(predicates.on_top(mo, target), False, self.check_grasp(state))

    def check_toggled_on(self, state):
        return predicates.toggled_on(state.obj(self.main_name))

    def check_pour(self, state):
        return False

    # ---- articulated main object ----
    def get_mo_joint_openness_fraction(self, state) -> float:
        return predicates.joint_openness(state.obj(self.main_name))

    def check_touching_and_moved_mo_joint(self, state):
        if self.init_openness_fraction is None:
            raise ValueError("drawer initial openness unknown: reset() with a state first")
        return predicates.touched_and_moved_joint(
            self.check_touch(state), self.get_mo_joint_openness_fraction(state),
            self.init_openness_fraction, self.task_type)

    def _joint_stage(self, state, stage):
        return predicates.joint_stage(stage, self.get_mo_joint_openness_fraction(state))

    def check_opened_mo_joint_small(self, state):
        return self._joint_stage(state, "OPEN_JOINT_SMALL")

    def check_opened_mo_joint_large(self, state):
        return self._joint_stage(state, "OPEN_JOINT_LARGE")

    def check_opened_mo_joint_full(self, state):
        return self._joint_stage(state, "OPEN_JOINT_FULL")

    def check_closed_mo_joint_small(self, state):
        return self._joint_stage(state, "CLOSE_JOINT_SMALL")

    def check_closed_mo_joint_large(self, state):
        return self._joint_stage(state, "CLOSE_JOINT_LARGE")

    def check_closed_mo_joint_full(self, state):
        return self._joint_stage(state, "CLOSE_JOINT_FULL")

    def check_moved_mo_joint_small(self, state):
        return self.check_closed_mo_joint_small(state) or self.check_opened_mo_joint_small(state)

    def check_moved_mo_joint_large(self, state):
        return self.check_closed_mo_joint_large(state) or self.check_opened_mo_joint_large(state)

    def check_moved_mo_joint_full(self, state):
        # Deliberately the _large pair (pre-port behaviour, pinned by
        # tests/test_task_progression_rubrics.py); tightening it is a scoring change.
        return self.check_closed_mo_joint_large(state) or self.check_opened_mo_joint_large(state)
