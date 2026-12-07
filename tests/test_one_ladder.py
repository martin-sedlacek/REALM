"""One scoring ladder for both engines (realm/environments/ladder.py), host only.

1. Equality: the one ladder, fed by each engine's input adapter (DroidInputs, LinkContactInputs), scores every
   task type and stage bit for bit as the two scorers it replaced, frozen at main 056dcf5 in
   tests/frozen_ladders.py: per-env rewards, done and hold matrices, references, every stage's value and the
   shared engine's trace, grasped / placed / placed_fraction. The stages P6s2a defined (ARRANGED, POUR,
   MOVE_JOINT_*, turn_faucet's TOUCH_AND_MOVE_JOINT) had no check before; they are compared up to the first of them.
2. The stages P6s2a defined, pinned by value on synthetic snapshots on both sides of every threshold, several envs
   with one failing, on both adapters where the engine can feed them.
"""
from __future__ import annotations

import copy
import io
from contextlib import redirect_stdout

import numpy as np
import pytest

from realm.config.shared import (
    CONTAINER_RIM_MARGIN,
    CONTAINER_WALL_MARGIN,
    JOINT_MOVE_THRESHOLD,
    MOVE_JOINT_THRESHOLDS,
    ON_TOP_Z_TOL,
    POUR_MIN_TILT_DEG,
)
from realm.environments.shared_reader import lazy_extras, wave_facts
from realm.environments.shared_scoring import ObjectFacts, RobotFacts, SharedSnapshot, shared_scorer
from realm.environments.ladder import POUR_MOVE_CLOSE_XY_DIST, STAGE_CHECKS, stage_lists
from realm.environments.scoring import DROID_TASK_TYPES, Body, Snapshot, droid_scorer
from realm.environments.env_logic import task_progressions
from tests import frozen_ladders as frozen
from tests.fakes.droid_progression import TaskProgression, row_check, row_reset, snapshot_from_states
from tests.fakes.shared_rubric import reference_of, rubric_of, snapshot_of
from tests.test_scoring_equivalence import (_droid_states, _shared_case, droid_checks_only, droid_wave, redefined,
                                            stages_completed, unchanged_prefix)

STAGES = stage_lists()
DROID_LADDERS = task_progressions()
#: The task types whose every stage scored before P6s2a (full equality), and the three it made executable.
NEW_TYPES = ("arrange", "pour", "turn_faucet", "yubi_eval")  # + YUBI-Real2Sim's own test
EPS = 1e-6


@pytest.fixture(autouse=True)
def _pre_package_rules(monkeypatch):
    """This module pins the ladder against the frozen scorers and the stages P6s2a defined, under the rules before the
    scoring package (tests/fakes/pre_package_rules.py); the package's rules: tests/test_scoring_package.py."""
    from tests.fakes.pre_package_rules import pre_package_rules

    pre_package_rules(monkeypatch)


def test_the_tables_cover_every_stage_once():
    "One check per stage of the table, no check without a stage, and the types the plan names are complete."
    named = {stage for stages in STAGES.values() for stage in stages}
    assert named <= set(STAGE_CHECKS) and set(STAGE_CHECKS) - named == {"PUSH"}
    assert set(DROID_LADDERS) == DROID_TASK_TYPES and len(STAGES) == 27  # + yubi_eval
    assert {t for t in STAGES if redefined(t)} == set(NEW_TYPES)


# ------------------------------------------------------------------------------------------------
# 1. DROID: the one ladder through DroidInputs (scoring.droid_scorer) equals the frozen DroidScorer
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def no_droid_holds(monkeypatch):
    "Re-pin (P6s2b (iii)-(iv)): DROID scorers compared with the frozen one run with its rules (no holds, no gate)."
    droid_checks_only(monkeypatch)


def _droid_pair(task_type, n, rng):
    planned = [float(rng.uniform(0, 1)) if rng.random() < .5 else None for _ in range(n)]
    stages = list(DROID_LADDERS[task_type])
    return (droid_wave(task_type, stages, n, planned_openness=planned),
            frozen.DroidScorer(task_type, stages, n, planned_openness=planned))


def _assert_droid_equal(wave, old, task_type, where):
    prefix, new = unchanged_prefix(task_type), wave.one
    np.testing.assert_array_equal(new.ladder.done[:, :prefix], old.ladder.done[:, :prefix], err_msg=where)
    np.testing.assert_array_equal(new.ladder.hold[:, :prefix], old.ladder.hold[:, :prefix], err_msg=where)
    if prefix == len(new.ladder.stage_names):
        np.testing.assert_array_equal(new.ladder.completed(), stages_completed(old.rewards, len(new.ladder.stage_names)),
                                      err_msg=where)
    for name in ("pos0", "quat0", "openness0", "captured", "was_lifted"):
        np.testing.assert_array_equal(getattr(new.reference, name), getattr(old.reference, name), err_msg=name)


DROID_CASES = [(task_type, n) for task_type in sorted(DROID_LADDERS) for n in (1, 3, 8)]


@pytest.mark.usefixtures("no_droid_holds")
@pytest.mark.parametrize("task_type, n", DROID_CASES)
def test_droid_scorer_equals_the_frozen_droid_scorer(task_type, n):
    rng = np.random.default_rng([n, *map(ord, task_type)])
    limits = [tuple(sorted(rng.uniform(-.5, .5, 2))) for _ in range(n)]
    new, old = _droid_pair(task_type, n, rng)
    target = "t" if task_type in ("put", "stack", "pour") else None
    skip = redefined(task_type) | {"ARRANGED", "POUR", "MOVE_JOINT_SMALL", "MOVE_JOINT_LARGE", "MOVE_JOINT_FULL"}
    compared = 0
    for step in range(50):
        states = _droid_states(task_type, n, rng, limits)
        snapshot = snapshot_from_states(states, "m", target)
        if step == 20:
            row_reset(new, snapshot, [0])
            old.reset(snapshot, [0])
        if step in (4, 35):
            new.reset(snapshot, clear=False)
            old.capture_reference(snapshot)
        if step == 30:
            new.reset()
            old.reset()
        try:
            expected = old.update(snapshot, states)
        except NotImplementedError:                             # turn_faucet: the frozen ladder had no delta
            new.update(snapshot)
        else:
            got = new.update(snapshot)
            if not redefined(task_type):
                count = len(new.one.ladder.stage_names)
                np.testing.assert_array_equal(stages_completed(got, count), stages_completed(expected, count),
                                              err_msg=f"step {step}")
        _assert_droid_equal(new, old, task_type, f"{task_type} step {step}")
        for stage in sorted(set(frozen.DROID_STAGES) - skip - {"PUSH"}):
            try:
                want = old.values(stage)
            except (KeyError, ValueError, NotImplementedError) as error:
                with pytest.raises(type(error)):
                    new.one.value(stage)
                continue
            np.testing.assert_array_equal(new.one.value(stage), want, err_msg=f"{stage} step {step}")
            row = int(rng.integers(n))
            one = snapshot_from_states([states[row]], "m", target)
            try:
                want_row = old.check_row(stage, one, row)
            except (KeyError, ValueError, NotImplementedError) as error:
                with pytest.raises(type(error)):
                    row_check(new, stage, one, row)
                continue
            assert row_check(new, stage, one, row) == want_row, (stage, step)
            compared += 1
    assert compared > 0


@pytest.mark.usefixtures("no_droid_holds")
def test_droid_wave_scorer_groups_rows_as_the_frozen_one():
    "A wave of mixed task types and targets: per-group ladders, results in env order."
    rng = np.random.default_rng(31)
    types = ["put", "pick", "put", "stack", "pick", "rotate"]
    has_target = [True, False, True, True, False, False]
    planned = [None] * len(types)
    new = droid_scorer(types, DROID_LADDERS, has_target, planned_openness=planned)
    old = frozen.DroidWaveScorer(types, DROID_LADDERS, has_target, planned_openness=planned)
    passed = 0
    for step in range(60):
        states = _droid_states("put", len(types), rng, [(0., 1.)] * len(types))
        snapshot = snapshot_from_states(states, "m", "t")
        if step == 3:
            new.reset(snapshot, clear=False)
            old.capture_reference(snapshot)
        new.observe(snapshot)
        old.observe(snapshot)
        count = [len(DROID_LADDERS[t]) for t in types]
        np.testing.assert_array_equal(stages_completed(new.update(snapshot), count),
                                      stages_completed(old.update(snapshot), count), err_msg=f"step {step}")
        for (_, _, a), (_, _, b) in zip(new.groups, old.groups):
            np.testing.assert_array_equal(a.ladder.done, b.ladder.done)
        passed += sum(int(s.ladder.done.any()) for _, _, s in new.groups)
        if step == 40:
            new.reset()
            old.reset()
    assert passed


@pytest.mark.usefixtures("no_droid_holds")
def test_a_droid_push_keeps_its_lift_memory_per_pending_row():
    "PUSH is evaluated per ladder call with the pending rows (PENDING_STAGES), as the frozen scorer did."
    rng = np.random.default_rng(5)
    new, old = droid_wave("push", ["REACH", "PUSH"], 4), frozen.DroidScorer("push", ["REACH", "PUSH"], 4)
    for step in range(80):
        states = _droid_states("push", 4, rng, [(-.2, .3)] * 4)
        snapshot = snapshot_from_states(states, "m")
        np.testing.assert_array_equal(new.update(snapshot), old.update(snapshot), err_msg=f"step {step}")
        np.testing.assert_array_equal(new.one.reference.was_lifted, old.reference.was_lifted)


# ------------------------------------------------------------------------------------------------
# 1. shared engine: the one ladder through LinkContactInputs equals the frozen Rubric
# ------------------------------------------------------------------------------------------------
SHARED_CASES = [(task_type, n) for task_type in sorted(STAGES) for n in (1, 2, 9)]


def _results(rubric):
    hold = rubric.one.ladder.hold if hasattr(rubric, "one") else rubric.hold
    return dict(done=rubric.done.copy(), hold=hold.copy(), success=rubric.success(),
                progress=rubric.done.mean(1), grasped=rubric.grasped(), placed=rubric.placed(),
                placed_fraction=rubric.placed_fraction())


@pytest.mark.parametrize("task_type, n", SHARED_CASES)
def test_rubric_equals_the_frozen_rubric(task_type, n):
    "Every option the fixture draws (place_check, move_close_to, holds, lift gate, margins), trace on in episode 1."
    rng = np.random.default_rng([n, 17, *map(ord, task_type)])
    for episode in range(3):
        env, frame = _shared_case(task_type, n, rng)
        try:
            old = rubric_of(copy.deepcopy(env), frozen.Rubric)
        except ValueError:
            assert task_type in NEW_TYPES and not rubric_of(env).unsupported
            return
        new = rubric_of(copy.deepcopy(env))
        # Re-pinned (P6s2b, A17.2): the frozen rubric run with the one hold table's steps (ceil of seconds x rate);
        # it rounded steps x rate / 30, which differs only at the fixture's 15 and 50 Hz.
        old.holds = dict(new.one.rules.holds)
        old.ladder = frozen.StageLadder(old.stages, old.holds, old.lift_requires_grasp)
        if episode == 1:
            old._trace = new.trace = 2
        env.object_pose("main")
        frame()
        old.reset(reference_of(old, env))
        new.reset(reference_of(new, env))
        np.testing.assert_array_equal(new.one.reference.pos0, old.pos0)
        for step in range(40):
            current = frame()
            printed = {}
            for name, rubric in (("old", old), ("new", new)):
                out = io.StringIO()
                with redirect_stdout(out):
                    rubric.update(snapshot_of(rubric, current, env, step))
                printed[name] = out.getvalue()
            assert printed["new"] == printed["old"], (episode, step)
            a, b = _results(new), _results(old)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{task_type} n={n} {episode}/{step} {key}")
            for stage in new.stages:
                np.testing.assert_array_equal(new.one.value(stage), old._check_batch(stage), err_msg=stage)
            np.testing.assert_array_equal(new.fingers["left"], old.fingers["left"])


def test_construction_refuses_exactly_what_the_frozen_rubric_refused_except_the_new_types():
    "Missing inputs (no hinge, toggle or pour) still refuse with the same message; the three new types build."
    from types import SimpleNamespace

    from realm.config.knobs import BimanualKnobs

    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30, grasp_fingers={"right": [["r1"], ["r2"]]})
    arts = {"none": {}, "hinge": {"openable": dict(joint="j", closed=0., open=1.)},
            "toggle": {"toggle": dict(joint="b", on_above=.1)}}
    now_built = set()
    for task_type in sorted(STAGES):
        for label, art in arts.items():
            for pour in (None, SimpleNamespace(n=10)):
                env = SimpleNamespace(num_envs=2, robot=robot, fluid=pour, objects={"main": dict(articulated=art)},
                                      spec=dict(name="x", task_type=task_type, rubric=dict(articulated="main"),
                                                objects=[dict(name="main", role="main"),
                                                         dict(name="target", role="target")]))
                outcome = {}
                for name, cls in (("old", frozen.Rubric), ("new", None)):
                    try:
                        rubric_of(env, cls)
                        outcome[name] = None
                    except ValueError as error:
                        outcome[name] = str(error)
                if outcome["new"] is None and outcome["old"] is not None:
                    now_built.add((task_type, label, pour is not None))
                else:
                    assert outcome["new"] == outcome["old"], (task_type, label, pour)
    # arrange and pour build whatever the scene holds; turn_faucet needs the hinge its joint stages read
    assert now_built == ({(t, a, p) for t in ("arrange", "pour", "yubi_eval") for a in arts for p in (False, True)}
                         | {("turn_faucet", "hinge", p) for p in (False, True)})
    env = SimpleNamespace(num_envs=1, robot=robot, objects={},
                          spec=dict(name="tap", task_type="turn_faucet", rubric={},
                                    objects=[dict(name="main", role="main")]))
    with pytest.raises(ValueError) as error:
        rubric_of(env)
    assert str(error.value) == ("tap: no executable rubric for ['TOUCH_AND_MOVE_JOINT', 'MOVE_JOINT_SMALL', "
                                "'MOVE_JOINT_LARGE', 'MOVE_JOINT_FULL']")


# ------------------------------------------------------------------------------------------------
# 2. the stages P6s2a defined, pinned by value
# ------------------------------------------------------------------------------------------------
def tilt_about_x(degrees):
    "(xyzw) a rotation by ``degrees`` about x: the body z axis that far from world up."
    a = np.radians(degrees) / 2
    return np.array([np.sin(a), 0.0, 0.0, np.cos(a)])


def droid_snapshot(main_pos, quat, target_pos, held, *, joint=None, touching=None):
    "N DROID envs; ``held``: both pads, the touch and the gripper closed; boxes 4 cm around the centres."
    main_pos, target_pos = np.asarray(main_pos, float), np.asarray(target_pos, float)
    n = len(main_pos)
    touching = held if touching is None else touching
    joints = None if joint is None else np.asarray(joint, float)

    def body(name, pos, q, jp=None):
        return Body(name, pos, np.asarray(q, float), pos - .02, pos + .02, jp,
                    None if jp is None else np.tile([0.0, 1.0], (n, 1)))
    return Snapshot(main=body("m", main_pos, quat, joints), target=body("t", target_pos, np.tile([0, 0, 0, 1.], (n, 1))),
                    finger_points=main_pos[:, None] + np.zeros((n, 2, 3)),
                    finger_force=np.where(np.asarray(held)[:, None], 1.0, 0.0) * np.ones((n, 2)),
                    main_force=np.where(touching, 1.0, 0.0), target_force=None,
                    gripper_q=np.where(held, 0.7, 0.0), ee_position=np.zeros((n, 3)),
                    ee_orientation=np.tile([0, 0, 0, 1.], (n, 1)), joint_pos=np.zeros((n, 7)),
                    env_contact=np.zeros(n, bool), self_contact=np.zeros(n, bool))


def shared_rubric(task_type, n, opts=None, hinge=False, names=("main", "target")):
    spec = dict(name=f"synthetic_{task_type}", task_type=task_type, rubric=dict(opts or {}),
                objects=[dict(name="main", role="main"), dict(name="target", role="target")])
    articulated = {"main": dict(openable=dict(joint="hinge", closed=0.0, open=1.0))} if hinge else {}
    objects = ObjectFacts(n, articulated=articulated, contact_cols={name: [k] for k, name in enumerate(names)},
                          main_contact_n_target=1, origin_z=np.zeros(n))
    return shared_scorer(spec, wave_facts(spec, RobotFacts(30, {"right": [["r1"], ["r2"]]}), objects))


def shared_contact(held_by_name, names=("main", "target")):
    "Both fingers of the right hand on each object whose row of ``held_by_name`` is True."
    n = len(next(iter(held_by_name.values())))
    flags = np.zeros((n, len(names)), bool)
    for k, name in enumerate(names):
        flags[:, k] = held_by_name.get(name, np.zeros(n, bool))
    return {"r1": flags.copy(), "r2": flags.copy()}


def xyzw_to_wxyz(q):
    return np.asarray(q, float)[..., [3, 0, 1, 2]]


#: POUR rows: (tilt deg, xy distance to the target's centre, held) and the pinned value.
POUR_ROWS = [
    (POUR_MIN_TILT_DEG + .1, POUR_MOVE_CLOSE_XY_DIST - 1e-4, True, True),
    (POUR_MIN_TILT_DEG - .1, POUR_MOVE_CLOSE_XY_DIST - 1e-4, True, False),     # not tilted far enough
    (150.0, POUR_MOVE_CLOSE_XY_DIST + 1e-4, True, False),                      # beside the target
    (150.0, 0.0, False, False),                                                # released (knocked over)
    (180.0, 0.0, True, True),                                                  # upside down over it
    (0.0, POUR_MOVE_CLOSE_XY_DIST + 1.0, False, False),                        # fails everything
]


def test_pour_is_a_held_tilt_past_ninety_degrees_over_the_target_on_both_engines():
    n = len(POUR_ROWS)
    quat = np.array([tilt_about_x(t) for t, _, _, _ in POUR_ROWS])
    target = np.tile([0.4, 0.1, 0.8], (n, 1))
    main = target + np.c_[[d for _, d, _, _ in POUR_ROWS], np.zeros(n), np.full(n, .15)]
    held = np.array([h for _, _, h, _ in POUR_ROWS])
    expected = [v for _, _, _, v in POUR_ROWS]
    droid = droid_wave("pour", STAGES["pour"], n)
    droid.observe(droid_snapshot(main, quat, target, held))
    assert droid.one.value("POUR").tolist() == expected
    shared = shared_rubric("pour", n)
    shared.reset(SharedSnapshot(main_pose=(main, xyzw_to_wxyz(quat))))
    shared.observe(SharedSnapshot(main_pose=(main, xyzw_to_wxyz(quat)), target_pose=(target, None),
                                  contact=shared_contact({"main": held})))
    assert shared.one.value("POUR").tolist() == expected
    assert POUR_MIN_TILT_DEG == 90.0 and POUR_MOVE_CLOSE_XY_DIST == 0.125


def _joint_rows(stage):
    "(openness at reset, openness now, pinned value): both directions, both sides of the threshold."
    d = MOVE_JOINT_THRESHOLDS[stage]
    start = 0.0 if stage != "MOVE_JOINT_SMALL" else 0.4
    back = 1.0 if stage != "MOVE_JOINT_SMALL" else 0.6
    return [(start, start + d + EPS, True), (start, start + d - EPS, False),
            (back, back - d - EPS, True), (back, back - d + EPS, False), (start, start, False)]


@pytest.mark.parametrize("stage", sorted(MOVE_JOINT_THRESHOLDS))
def test_move_joint_is_a_move_from_the_reset_openness_either_way_on_both_engines(stage):
    rows = _joint_rows(stage)
    n = len(rows)
    start, now, expected = (np.array(c) for c in zip(*rows))
    quat, pos = np.tile([0, 0, 0, 1.], (n, 1)), np.zeros((n, 3))
    droid = droid_wave("turn_faucet", STAGES["turn_faucet"], n, planned_openness=list(start))
    droid.observe(droid_snapshot(pos, quat, pos, np.ones(n, bool), joint=now))
    assert droid.one.value(stage).tolist() == expected.tolist()
    shared = shared_rubric("turn_faucet", n, hinge=True)
    shared.reset(SharedSnapshot(main_pose=(pos, quat), hinge_q=start))
    shared.observe(SharedSnapshot(main_pose=(pos, quat), hinge_q=now, contact=shared_contact({"main": np.ones(n, bool)})))
    assert shared.one.value(stage).tolist() == expected.tolist()
    assert MOVE_JOINT_THRESHOLDS == {"MOVE_JOINT_SMALL": .125, "MOVE_JOINT_LARGE": .65, "MOVE_JOINT_FULL": .95}


def test_turn_faucet_touch_and_move_is_touched_and_moved_either_way():
    d = JOINT_MOVE_THRESHOLD
    rows = [(.5, .5 + d + EPS, True, True), (.5, .5 - d - EPS, True, True), (.5, .5 + d - EPS, True, False),
            (.5, .5 - d + EPS, True, False), (.5, .9, False, False)]
    n = len(rows)
    start, now, touch, expected = (np.array(c) for c in zip(*rows))
    quat, pos = np.tile([0, 0, 0, 1.], (n, 1)), np.zeros((n, 3))
    droid = droid_wave("turn_faucet", STAGES["turn_faucet"], n, planned_openness=list(start))
    droid.observe(droid_snapshot(pos, quat, pos, np.zeros(n, bool), joint=now, touching=touch))
    assert droid.one.value("TOUCH_AND_MOVE_JOINT").tolist() == expected.tolist()
    shared = shared_rubric("turn_faucet", n, hinge=True)
    shared.reset(SharedSnapshot(main_pose=(pos, quat), hinge_q=start))
    shared.observe(SharedSnapshot(main_pose=(pos, quat), hinge_q=now,
                                  contact={"r1": np.c_[touch, np.zeros(n, bool)], "r2": np.zeros((n, 2), bool)}))
    assert shared.one.value("TOUCH_AND_MOVE_JOINT").tolist() == expected.tolist()
    assert JOINT_MOVE_THRESHOLD == .025
    with pytest.raises(ValueError, match="initial openness unknown"):   # DROID: no planned or read openness
        row_check(droid_wave("turn_faucet", STAGES["turn_faucet"], 1),
                  "MOVE_JOINT_SMALL", droid_snapshot(pos[:1], quat[:1], pos[:1], [True], joint=[.5]), 0, own=True)


@pytest.mark.usefixtures("no_droid_holds")
def test_the_droid_facade_scores_a_faucet_and_a_pour_ladder():
    "TaskProgression (the 1.x ladder, a test adapter since d2's commit 6) walks turn_faucet past TOUCH_AND_MOVE_JOINT, where it used to raise."
    tp = TaskProgression("turn_faucet", "m", None, init_joint_openness=0.0)
    quat, pos = np.array([[0, 0, 0, 1.]]), np.zeros((1, 3))
    for q in (0.0, 0.1, 0.2, 0.7, 0.96):
        tp._wave.update(droid_snapshot(pos, quat, pos, np.array([True]), joint=[q]))
    assert dict(tp.stages) == dict.fromkeys(STAGES["turn_faucet"], True) and tp.fraction == 1.0


@pytest.mark.parametrize("count", range(1, 11))
def test_droid_progress_is_completed_stages_over_k(count):
    """P6s2b (i): DROID's progress is m / K, exactly 1.0 at the last stage. The float sum of 1/K it replaced
    (frozen 056dcf5) ends at 0.9999999999999999 for K = 6, 7 and 10, so such a ladder could never succeed."""
    new, old = droid_wave("touch", ["TOUCH"] * count, 1), frozen.DroidScorer("touch", ["TOUCH"] * count, 1)
    pos, quat = np.zeros((1, 3)), np.array([[0, 0, 0, 1.]])
    for _ in range(8 * count):                              # 8 per stage: every TOUCH is "the final stage" (iii)
        new.update(droid_snapshot(pos, quat, pos, [True]))
    old.update(droid_snapshot(pos, quat, pos, [True]))
    assert new.one.ladder.progress().tolist() == [1.0] and new.one.ladder.completed().tolist() == [count]
    assert (old.rewards[0] == 1.0) == (count not in (6, 7, 10))
    partial = droid_wave("touch", ["TOUCH"] * count + ["GRASP"], 1)
    progress = partial.update(droid_snapshot(pos, quat, pos, [False], touching=[True]))
    assert progress.tolist() == [count / (count + 1)]


def test_a_six_stage_droid_ladder_succeeds():
    "put_and_close (the one 6-stage type of the stage table) passes its last stage and reads progress 1.0."
    stages = list(STAGES["put_and_close"])
    assert len(stages) == 6
    scorer = droid_wave("put_and_close", stages, 2).one
    scorer.ladder.done[0, :5] = True
    scorer.ladder.done[1, :4] = True
    assert scorer.ladder.progress().tolist() == [5 / 6, 4 / 6]
    scorer.ladder.done[0, 5] = True
    assert scorer.ladder.progress()[0] == 1.0 and scorer.ladder.completed().tolist() == [6, 4]


def test_holds_are_seconds_in_one_table_rounded_up_to_steps():
    "A17.2: final 0.5 s, HUNG 3 s, a task's override in steps at 30 Hz; steps = ceil(seconds x rate), at least 1."
    from realm.environments.ladder import FINAL_HOLD_S, HANG_HOLD_S, hold_steps, task_rules

    assert (FINAL_HOLD_S, HANG_HOLD_S) == (0.5, 3.0)
    assert [hold_steps(FINAL_HOLD_S, hz) for hz in (15, 30, 100)] == [8, 15, 50]       # 7.5 -> 8: no half-even
    assert [hold_steps(HANG_HOLD_S, hz) for hz in (15, 30, 100)] == [45, 90, 300]
    assert hold_steps(1 / 30, 100) == 4 and hold_steps(0.0, 30) == 1
    hang = ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "HUNG"]
    assert task_rules("hang", hang, {}, 30).holds == {"HUNG": 90}
    assert task_rules("hang", hang, {"hang_hold_steps": 30, "stage_hold_steps": {"HUNG": 1}}, 100).holds == {"HUNG": 100}
    rules = task_rules("put", STAGES["put"], {"stage_hold_steps": {"GRASP": 3}, "lift_requires_grasp": False}, 100)
    assert rules.holds == {"GRASP": 10, "PLACE_INTO": 50} and not rules.lift_requires_grasp
    assert task_rules("put", STAGES["put"], None, 15).lift_requires_grasp


def test_every_shipped_task_s_holds_equal_the_rounded_step_rule():
    """The table in seconds with ceil gives every shipped shared task (76) at 30 and 100 Hz the holds that
    round(steps x rate / 30) gave it."""
    from realm.config.io import load_yaml
    from realm.environments.ladder import task_rules
    from realm.environments.task_specs import SHARED_SUITES, TASKS

    checked = 0
    for path in sorted(p for suite in SHARED_SUITES for p in (TASKS / suite).rglob("*.yaml")):
        spec = load_yaml(path.read_text())
        if not isinstance(spec, dict) or spec.get("task_type") not in STAGES:
            continue
        if spec["task_type"] == "yubi_eval":  # defined since the seconds table: no step rule to agree with
            continue
        stages, opts = STAGES[spec["task_type"]], dict(spec.get("rubric") or {})
        for hz in (30, 100):
            old = dict(opts.get("stage_hold_steps") or {})
            old.setdefault(stages[-1], 15)
            if "HUNG" in stages:
                old["HUNG"] = opts.get("hang_hold_steps", 90)
            expected = {stage: max(1, round(steps * hz / 30)) for stage, steps in old.items()}
            if opts.get("success"):   # its own success test: the last stage at one instant (tests/test_task_success.py)
                expected[stages[-1]] = 1
            assert task_rules(spec["task_type"], stages, opts, hz).holds == expected, (path, hz)
            checked += "seeds" not in path.parts  # ABC/seeds: generated, uncounted
    assert checked == 2 * 80


def test_droid_final_stage_holds_half_a_second_since_p6s2b_iii():
    "8 control steps at 15 Hz: a final stage true 7 steps in a row succeeded under the frozen 056dcf5 rule, not now."
    stages = ["TOUCH", "GRASP"]
    wave, old = droid_wave("t", stages, 1), frozen.DroidScorer("t", stages, 1)
    new = wave.one
    assert new.rules.holds == {"GRASP": 8} and new.ladder.holds == (1, 8)
    pos, quat = np.zeros((1, 3)), np.array([[0, 0, 0, 1.]])
    for step, held in enumerate([True] * 7 + [False] + [True] * 8):
        for scorer in (wave, old):
            scorer.update(droid_snapshot(pos, quat, pos, [held], touching=[True]))
        assert old.ladder.done[0, -1]                       # before: the first grasped step
        assert new.ladder.hold[0, -1] == (step + 1 if step < 7 else 0 if step == 7 else step - 7)
        assert new.ladder.done[0, -1] == (step == 15)
    assert new.ladder.progress().tolist() == [1.0]


def test_droid_lift_needs_the_object_held_since_p6s2b_iv():
    "A LIFT_* stage passes only while the Franka grasps the main object; the frozen 056dcf5 scorer had no gate."
    stages = ["TOUCH", "LIFT_SLIGHT"]
    wave, old = droid_wave("t", stages, 1), frozen.DroidScorer("t", stages, 1)
    new = wave.one
    assert new.rules.lift_requires_grasp and new.ladder.needs_grasp == (False, True)
    quat, base = np.array([[0, 0, 0, 1.]]), np.zeros((1, 3))
    lifted = base + [0, 0, .1]
    for scorer in (wave, old):
        scorer.update(droid_snapshot(base, quat, base, [False], touching=[True]))
    for _ in range(10):                                     # lifted while touched, not held (a push or a flick)
        for scorer in (wave, old):
            scorer.update(droid_snapshot(lifted, quat, lifted, [False], touching=[True]))
    assert old.ladder.done.tolist() == [[True, True]] and new.ladder.done.tolist() == [[True, False]]
    for step in range(8):                                   # held: the gate opens, the final hold runs
        wave.update(droid_snapshot(lifted, quat, lifted, [True]))
        assert new.ladder.done[0, -1] == (step == 7)


ARRANGE_OPTS = dict(placements=[["main", "target", "inside"], ["other", "tray", "on"]])
NAMES = ("main", "target", "other", "tray")


def arrange_scene(n):
    "A bin (target) and a tray, main sunk into the bin and other on the tray, both released, in every env."
    boxes = {"target": np.tile([[0., 0, 0], [.2, .2, .1]], (n, 1, 1)),
             "tray": np.tile([[.5, 0, 0], [.7, .2, .02]], (n, 1, 1))}
    boxes["main"] = np.tile([[.08, .08, .0], [.12, .12, .04]], (n, 1, 1))
    boxes["other"] = np.tile([[.58, .08, .02], [.62, .12, .06]], (n, 1, 1))
    return boxes


def test_arranged_is_every_placement_released_on_both_sides_of_each_threshold():
    """ARRANGED: every ``rubric.placements`` entry holds (PLACE_ALL's rule): ``inside`` the centre at least
    CONTAINER_WALL_MARGIN inside the walls, bottom on the floor, centre CONTAINER_RIM_MARGIN below the top; ``on``
    the bottom within ON_TOP_Z_TOL of the top, centre over it; each released. One env per threshold side."""
    n = 8
    boxes = arrange_scene(n)
    held = {name: np.zeros(n, bool) for name in NAMES}
    # env 1 / 2: main's centre just outside / inside the wall margin (x)
    for env, side in ((1, +EPS), (2, -EPS)):
        shift = .2 - CONTAINER_WALL_MARGIN + side - .10
        boxes["main"][env, :, 0] += shift
    # env 3 / 4: other's bottom just above / within ON_TOP_Z_TOL of the tray's top
    for env, side in ((3, +EPS), (4, -EPS)):
        boxes["other"][env, :, 2] += ON_TOP_Z_TOL + side
    # env 5: main's centre above the rim margin (resting high in the bin)
    boxes["main"][5, :, 2] += .1 - CONTAINER_RIM_MARGIN - .02 + EPS
    held["other"][6] = True                                   # env 6: other still held
    boxes["main"][7] += [[1., 1., 1.]]                        # env 7: fails everything
    expected = [True, False, True, False, True, False, False, False]
    rubric = shared_rubric("arrange", n, ARRANGE_OPTS, names=NAMES)
    poses = {name: ((b[:, 0] + b[:, 1]) / 2, np.tile([1., 0, 0, 0], (n, 1))) for name, b in boxes.items()}
    rubric.reset(SharedSnapshot(main_pose=poses["main"]))
    extra_poses, extra_boxes = lazy_extras(rubric.facts, lambda name: poses[name], lambda name, pose: boxes[name],
                                           poses["main"], poses["target"])
    rubric.observe(SharedSnapshot(main_pose=poses["main"], target_pose=poses["target"],
                                  contact=shared_contact(held, NAMES), poses=extra_poses, boxes=extra_boxes))
    assert rubric.one.value("ARRANGED").tolist() == expected
    assert rubric.placed().tolist() == expected
    assert rubric.placed_fraction().tolist() == [1., .5, 1., .5, 1., .5, .5, .5]
    assert (CONTAINER_WALL_MARGIN, CONTAINER_RIM_MARGIN, ON_TOP_Z_TOL) == (.01, .02, .02)


def test_arrange_without_placements_fails_at_its_check_as_put_all_does():
    rubric = shared_rubric("arrange", 1)
    rubric.reset(SharedSnapshot(main_pose=(np.zeros((1, 3)), np.array([[1., 0, 0, 0]]))))
    rubric.observe(SharedSnapshot())
    with pytest.raises(KeyError, match="placements"):
        rubric.one.value("ARRANGED")


def _walk_shared(rubric, frames):
    for snapshot in frames:
        rubric.update(snapshot)
    return rubric.done


def test_the_new_ladders_walk_to_success_and_stall_where_an_env_fails():
    """Whole ladders on the shared engine (final stage held FINAL_HOLD_STEPS at 30 Hz): env 0 completes, env 1
    stalls at the new stage, env 2 never starts."""
    n, steps = 3, 20
    quat_up, pos = np.tile([1., 0, 0, 0], (n, 1)), np.tile([.4, .1, .8], (n, 1))
    far = np.array([False, False, True])
    reach = np.where(far[:, None], 9., pos)
    fingers = {"right": [reach, reach]}

    # pour: reach, grasp, lift and move over the target, then tilt (env 1 never tilts)
    rubric = shared_rubric("pour", n)
    rubric.reset(SharedSnapshot(main_pose=(pos, quat_up)))
    lifted = pos + [.06, 0, .03]
    target = lifted + [.0, .0, -.08]
    held = ~far
    tilted = xyzw_to_wxyz(np.array([tilt_about_x(120), tilt_about_x(10), tilt_about_x(120)]))
    frames = [SharedSnapshot(t=t, main_pose=(np.where(far[:, None], 9., lifted), tilted if t > 2 else quat_up),
                             target_pose=(target, None), fingers={"right": [pos, pos]},
                             contact=shared_contact({"main": held})) for t in range(steps)]
    done = _walk_shared(rubric, frames)
    assert done.tolist() == [[True] * 5, [True] * 4 + [False], [False] * 5]

    # turn_faucet: touched and turned from closed to open (env 1 stops at a quarter turn)
    rubric = shared_rubric("turn_faucet", n, hinge=True)
    rubric.reset(SharedSnapshot(main_pose=(pos, quat_up), hinge_q=np.zeros(n)))
    final = np.array([.97, .3, .97])
    frames = [SharedSnapshot(t=t, main_pose=(pos, quat_up), fingers=fingers, hinge_q=np.minimum(final, .1 * t),
                             contact=shared_contact({"main": ~far})) for t in range(steps + 10)]
    done = _walk_shared(rubric, frames)
    assert done.tolist() == [[True] * 5, [True, True, True, False, False], [False] * 5]

    # arrange: placed and released after the grasp (env 1 leaves `other` off the tray)
    names = NAMES
    rubric = shared_rubric("arrange", n, ARRANGE_OPTS, names=names)
    boxes = arrange_scene(n)
    boxes["other"][1, :, 2] += .2
    poses = {name: ((b[:, 0] + b[:, 1]) / 2, quat_up) for name, b in boxes.items()}
    rubric.reset(SharedSnapshot(main_pose=poses["main"]))
    frames = []
    for t in range(steps):
        grip = np.full(n, t < 2) & ~far
        extra = lazy_extras(rubric.facts, lambda name: poses[name], lambda name, pose: boxes[name], poses["main"],
                            poses["target"])
        frames.append(SharedSnapshot(t=t, main_pose=poses["main"], target_pose=poses["target"],
                                     fingers={"right": [poses["main"][0]] * 2},
                                     contact=shared_contact({"main": grip}, names), poses=extra[0], boxes=extra[1]))
    done = _walk_shared(rubric, frames)
    assert done.tolist() == [[True, True, True], [True, True, False], [True, False, False]]
    assert rubric.one.rules.holds == {"ARRANGED": 15}


# ------------------------------------------------------------------------------------------------
# the horizon: a hold that would complete after max_steps is no success, on either engine
# ------------------------------------------------------------------------------------------------
class _HorizonReads:
    "The fewest WaveReads run_wave needs: nothing is read but the scripted stages."

    def state(self, obs):
        return obs["state"]

    def hands(self, active):
        return np.zeros((1, 3))

    def contacts(self, active):
        return None

    def status(self, active):
        return np.zeros(1, bool), np.zeros(1, bool)

    def unrendered(self, obs):
        return obs

    def held(self, obs, blown):
        return obs

    def faults(self):
        return None

    def blanked(self):          # WaveReads.blanked once the blank-frame rule (p6s2b-blank-frames) is in
        return None

    def diverged(self):
        return np.zeros(1, np.int8)

    def placed_fraction(self):
        return None

    def film(self, recorder, obs, i):
        pass


class _HorizonPolicy:
    def act(self, obs, active=None, hold=None):
        return np.zeros((1, 4))

    def steps_to_query(self):
        return 1


def _rotate_script(engine, steps, turned_from=2):
    """One env, grasped throughout, turned 90 deg about z from step ``turned_from``: rotate's last stage (ROTATED)
    is true from there on. Returns the final stage's hold and the real scorer's done matrix per step."""
    from realm.wave import StepResult

    pos, half, upright = np.array([[.4, .1, .8]]), np.sqrt(.5), np.array([[0, 0, 0, 1.]])
    turns = [np.array([[0, 0, half, half]]) if t >= turned_from else upright for t in range(steps)]
    if engine == "droid":
        scorer = droid_wave("rotate", STAGES["rotate"], 1)
        scorer.reset(droid_snapshot(pos, upright, pos, [False]))          # the episode's start: the references
        frames = [droid_snapshot(pos, quat, pos, [True]) for quat in turns]
    else:
        scorer = shared_rubric("rotate", 1)
        scorer.reset(SharedSnapshot(main_pose=(pos, xyzw_to_wxyz(upright))))
        frames = [SharedSnapshot(t=t, main_pose=(pos, xyzw_to_wxyz(quat)), fingers={"right": [pos, pos]},
                                 contact=shared_contact({"main": np.array([True])})) for t, quat in enumerate(turns)]
    script = []
    for frame in frames:
        scorer.update(frame)
        done = scorer.one.ladder.done.copy()
        script.append(StepResult({"state": np.zeros((1, 4))}, done, done[:, -1].copy()))
    return scorer.one.ladder.holds[-1], script


@pytest.mark.parametrize("engine", ["droid", "shared"])
@pytest.mark.parametrize("short", [False, True])
def test_a_hold_must_complete_within_the_horizon_on_both_engines(engine, short):
    """The final hold (DROID 8 steps at 15 Hz, shared 15 at 30 Hz) completes at step turned_from + hold - 1. With
    max_steps one past that step the env succeeds; one short, it does not: the episode is not extended for a hold
    in progress, on either engine. Success as each engine's report row reads it: DROID's last stage among the
    timestamps (realm.rollout.droid_row), the shared engine's ``run.done`` (shared_eval._row)."""
    from realm.config.shared import TERMINAL_STEPS
    from realm.metrics import EpisodeMetrics
    from realm.sim.render_schedule import RenderSchedule
    from realm.wave import StageProgress, WaveConfig, WaveSinks, run_wave
    from tests.fakes.wave_env import FakeWaveEnv

    hold, script = _rotate_script(engine, 40)
    assert hold == (8 if engine == "droid" else 15)
    last = 2 + hold - 1                                   # the step at which the hold completes
    max_steps = last if short else last + 1
    stages = STAGES["rotate"]
    metrics = (EpisodeMetrics(1, 1 / 15, terminal_steps=TERMINAL_STEPS, release_is_not_a_drop=True)
               if engine == "droid" else EpisodeMetrics(1, 1 / 30))
    sinks = WaveSinks(metrics, StageProgress(stages, 1), _HorizonReads(), RenderSchedule(1), [None])
    run = run_wave(FakeWaveEnv(script, stages, reset_obs={"state": np.zeros((1, 4))}), _HorizonPolicy(),
                   WaveConfig([0], max_steps), sinks)
    assert run.steps == max_steps and run.lengths[0] == max_steps
    succeeded = stages[-1] in run.progress.timestamps[0] if engine == "droid" else bool(run.done[0])
    assert succeeded == (not short)
    assert bool(metrics.succeeded[0]) == (not short)
    if not short:
        assert run.progress.timestamps[0][stages[-1]] == last
