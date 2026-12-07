"""The stage ladder scores exactly as the scorers it replaced, on random waves of both engines.

``LegacyRubric`` and ``LegacyTaskProgression`` (end of file) are the scorers of ``main`` at 91ca724,
verbatim apart from their names and the shared rubric's simulator read (``_frame``), which the fixtures
here stand in for. The legacy default path (``vectorized_scoring`` off: the scalar ladder for one env,
batch status plus per-env checks for more) is the reference; every comparison is exact equality.
Random frames drive random stage sequences: holds, stages that pass and then fail again, LIFT without
the grasp, and reference captures in the middle of an episode.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.knobs import BimanualKnobs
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
)
from realm.environments import predicates
from realm.environments import predicates as P
from realm.environments.ladder import (
    CAP_MAX_TILT_DEG,
    CAP_TOL_M,
    HUNG_CLEARANCE_M,
    LIFT_THRESHOLDS,
    POUR_MIN_FRACTION,
    POUR_MIN_PARTICLES,
    POUR_MOVE_CLOSE_XY_DIST,
    PYRAMID_CENTRE_M,
    PYRAMID_SEAT_M,
    PYRAMID_SPREAD_M,
    StageLadder,
    stage_lists,
    task_rules,
)
from realm.environments.env_logic import task_progressions
from realm.environments.scoring import droid_scorer
from realm.environments.spec import EnvState, ObjectState
from realm.geometry import quat_to_matrix_wxyz
from realm.performance import Timings
from tests.fakes.droid_progression import TaskProgression, snapshot_from_states
from tests.fakes.shared_rubric import reference_of, rubric_of, snapshot_of
from tests.frozen_ladders import HANG_HOLD_STEPS

STAGES = stage_lists()


def first_incomplete(ladder, env):
    "Env ``env``'s first stage not done on ``ladder``, or None (``StageLadder.first_incomplete`` until d2's commit 6)."
    return next((stage for stage, done in zip(ladder.stage_names, ladder.done[env]) if not done), None)

TASK_PROGRESS_RUBRICS = task_progressions()
ALL = slice(None)  # the legacy rubric's row index selecting the whole wave
#: The legacy rubric's (91ca724) articulated-main types and placement stages: turn_faucet and ARRANGED joined the
#: live ones with the stages P6s2a defined.
MAIN_ARTICULATED_TASK_TYPES = ("close_lid", "open_lid", "push")
PLACEMENT_STAGES = ("PLACE_INTO", "PLACE_ONTO", "ON_TARGET", "PLACE_ALL", "PYRAMID")
#: Stages P6s2a defined (ARRANGED, POUR, MOVE_JOINT_*; turn_faucet's TOUCH_AND_MOVE_JOINT): the legacy scorers had
#: none (shared: refused at construction; DROID: POUR always False, MOVE_JOINT_* the 1.x open-or-closed pairs,
#: turn_faucet's TOUCH_AND_MOVE_JOINT raised). tests/test_one_ladder.py pins them by value.
DEFINED_BY_P6S2A = {"ARRANGED", "POUR", "MOVE_JOINT_SMALL", "MOVE_JOINT_LARGE", "MOVE_JOINT_FULL"}
#: Stages defined since (no legacy scorer has them): YUBI_EVAL, YUBI-Real2Sim's own test.
DEFINED_SINCE = {"YUBI_EVAL"}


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


BATCH_STATUS_STAGES = {"GRASP", "GRASP_BOTH", "TOUCH", "PLACE_INTO", "PLACE_ONTO", "ON_TARGET", "ROTATED"}
NAMES = ("main", "target", "other", "base")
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
# shared engine: every task type, random waves
# ------------------------------------------------------------------------------------------------
def _shared_case(task_type, n, rng):
    "An env stand-in, its rubric options and a frame generator for ``task_type``."
    opts = dict(articulated="main", cap_offset=[.01, .02, .05],
                placements=[["main", "target"], ["other", "target", "on"], ["base", "target", "inside"]],
                pyramid=dict(top="main", bottom=["other", "base"]))
    for key, values in (("place_check", (None, "inside", "on", "seated_strict")), ("move_close_to", (None, "aabb")),
                        ("lift_requires_grasp", (True, False)), ("target_margin", (0.0, .02, -.01)),
                        ("rim_margin", (CONTAINER_RIM_MARGIN, .005)), ("cap_tol", (CAP_TOL_M, .03)),
                        ("hang_hold_steps", (HANG_HOLD_STEPS, 2))):
        value = values[rng.integers(len(values))]
        if value is not None:
            opts[key] = value
    holds = {s: int(rng.integers(1, 4)) for s in STAGES[task_type] if rng.random() < .3}
    if rng.random() < .7:
        holds[STAGES[task_type][-1]] = int(rng.integers(1, 4))
    if holds:
        opts["stage_hold_steps"] = holds
    origins = rng.uniform(-3, 3, (n, 3)).astype(np.float32)
    poses = {name: (np.zeros((n, 3)), np.tile([1., 0, 0, 0], (n, 1))) for name in NAMES}
    boxes = {name: np.zeros((n, 2, 3)) for name in NAMES}
    joints = {"lid": rng.uniform(0, 1, n), "button": rng.uniform(0, .2, n)}
    counts = [np.zeros(n), np.full(n, 100.)]
    env = SimpleNamespace(
        num_envs=n, t=0, vectorized_scoring=False,
        robot=SimpleNamespace(knobs=BimanualKnobs(), control_hz=float(rng.choice([15., 30., 50., 100.])),
                              grasp_fingers={side: [[ln] for ln in links] for side, links in LINKS.items()}),
        hand_links=LINKS, contact_cols={name: [k] for k, name in enumerate(NAMES)}, main_contact_n_target=1,
        table_top_z=float(rng.uniform(.6, .9)), origins=origins.astype(float),
        scene=SimpleNamespace(env_origins=origins),
        spec=dict(name="fixture", task_type=task_type, rubric=opts,
                  objects=[dict(name="main", role="main"), dict(name="target", role="target")]),
        objects={"main": dict(articulated=dict(toggle=dict(joint="button", **(dict(on_below=.08) if rng.random() < .5
                                                                              else dict(on_above=.1))),
                                               openable=dict(joint="lid", closed=0., open=1.)))},
        fluid=SimpleNamespace(n=int(rng.integers(5, 300)), min_in_target=[None, 1][rng.integers(2)],
                              counts=lambda: (counts[0].copy(), counts[1].copy())),
        joint_pos=lambda name, joint: joints[joint].copy(),
        object_pose=lambda name: tuple(a.copy() for a in poses[name]),
        object_aabb=lambda name, pose=None: boxes[name].copy())

    def quats(size):
        q = Rotation.random(size, random_state=int(rng.integers(1 << 30))).as_quat()[:, [3, 0, 1, 2]]
        flat = rng.random(size) < .6
        yaw = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi, (size, 1))).as_quat()[:, [3, 0, 1, 2]]
        q[flat] = yaw[flat]
        return q

    previous = {}

    def frame():
        "Each env keeps its last step with probability 3/4, else draws a new one (``fresh``)."
        current = fresh()
        if previous:
            keep = rng.random(n) < .75
            for name in NAMES:
                for array, old in zip(poses[name], previous["poses"][name]):
                    array[keep] = old[keep]
                boxes[name][keep] = previous["boxes"][name][keep]
            for key in ("lid", "button"):
                joints[key][keep] = previous["joints"][key][keep]
            for array, old in zip(counts, previous["counts"]):
                array[keep] = old[keep]
            _keep_rows(current, previous["frame"], keep)
        previous.update(poses=copy.deepcopy(poses), boxes=copy.deepcopy(boxes), joints=copy.deepcopy(joints),
                        counts=copy.deepcopy(counts), frame=copy.deepcopy(current))
        return current

    def fresh():
        "Mostly near-success geometry with random misses; poses, boxes and joints for this step."
        t = rng.uniform(-.05, .05, (n, 3))
        half = {name: rng.uniform(.01, .06, (n, 3)) for name in NAMES}
        half["target"] = rng.uniform(.04, .1, (n, 3))
        mode = rng.integers(0, 4, n)
        main = t + rng.normal(0, .08, (n, 3))
        main[mode == 1] = t[mode == 1] + [0, 0, 0]                                   # inside
        on = mode == 2                                                                # resting on top
        main[on] = t[on] + np.c_[np.zeros((on.sum(), 2)), half["target"][on, 2] + half["main"][on, 2]]
        main[mode == 3] = poses["main"][0][mode == 3] + [0, 0, .12]                  # lifted again
        other = t + [[-.03, 0, 0]] + rng.normal(0, .01, (n, 3))
        base = t + [[.03, 0, 0]] + rng.normal(0, .01, (n, 3))
        pyramid = rng.random(n) < .4
        main[pyramid] = (other[pyramid] + base[pyramid]) / 2 + np.c_[np.zeros((pyramid.sum(), 2)),
                                                                      half["other"][pyramid, 2] * 2]
        placed = rng.random(n) < .3                                                  # rubric.placements
        main[placed], base[placed] = t[placed], t[placed]
        other[placed] = t[placed] + np.c_[np.zeros((placed.sum(), 2)),
                                          half["target"][placed, 2] + half["other"][placed, 2]]
        for name in ("main", "base"):
            half[name][placed] = np.minimum(half[name][placed], half["target"][placed] / 2)
        q = {name: quats(n) for name in NAMES}
        capped = rng.random(n) < .4
        q["target"][capped] = q["main"][capped]
        t[capped] = main[capped] + (quat_to_matrix_wxyz(q["main"][capped])
                                    @ np.asarray(opts["cap_offset"])[..., None])[..., 0]
        for name, pos in zip(NAMES, (main, t, other, base)):
            poses[name] = (pos, q[name])
            boxes[name] = np.stack((pos - half[name], pos + half[name]), axis=1)
        joints["lid"][:] = np.clip(joints["lid"] + rng.normal(0, .3, n), -.1, 1.1)
        joints["button"][:] = rng.uniform(0, .2, n)
        counts[0][:] = rng.integers(0, 40, n)
        counts[1][:] = rng.integers(60, 101, n)
        contact = {ln: rng.random((n, len(NAMES))) < .75 for links in LINKS.values() for ln in links}
        released = rng.random(n) < .4
        for flags in contact.values():
            flags[released] = False
        return dict(mpos=main, mquat=q["main"], tpos=t, tquat=q["target"], mbox=boxes["main"], tbox=boxes["target"],
                    contact=contact, fingers={side: [main + rng.normal(0, .04, (n, 3)) for _ in range(2)]
                                              for side in LINKS},
                    main_contact=rng.random((n, 2)) < .6, toggle=joints["button"].copy(),
                    openness=joints["lid"].copy(), fluid_target=counts[0].copy(), fluid_source=counts[1].copy())

    return env, frame


def _keep_rows(new, old, keep):
    for key, value in new.items():
        if isinstance(value, dict):
            _keep_rows(value, old[key], keep)
        elif isinstance(value, list):
            for array, previous in zip(value, old[key]):
                array[keep] = previous[keep]
        else:
            value[keep] = old[key][keep]


def _bind(rubric, frame):
    rubric._frame = lambda: copy.deepcopy(frame)



@pytest.mark.parametrize("n", [1, 2, 9])
@pytest.mark.parametrize("task_type", sorted(STAGES))
@pytest.mark.sweep(dict(n=1), dict(task_type=sorted(STAGES)[0], n=2), dict(task_type=sorted(STAGES)[0], n=9))
def test_shared_rubric_scores_as_the_legacy_default_path(task_type, n):
    rng = np.random.default_rng([n, *map(ord, task_type)])
    for episode in range(3):
        env, frame = _shared_case(task_type, n, rng)
        try:
            legacy = LegacyRubric(copy.deepcopy(env))
        except ValueError:                                   # refused before P6s2a: test_one_ladder covers them
            assert redefined(task_type) and not rubric_of(env).unsupported
            return
        env.object_pose("main")
        frame()                                              # reset pose and joints of this episode
        scorers = {"legacy": legacy, "legacy_vectorized": LegacyRubric(copy.deepcopy(env))}
        scorers["legacy_vectorized"]._vectorized = True
        scorers["new"] = rubric_of(copy.deepcopy(env))
        for name, rubric in scorers.items():
            if name == "new":
                rubric.reset(reference_of(rubric, env))
                continue
            rubric.env.object_pose = env.object_pose
            rubric.env.object_aabb = env.object_aabb
            rubric.env.joint_pos = env.joint_pos
            rubric.env.fluid = env.fluid
            rubric.fluid = env.fluid
            rubric.reset()
        for step in range(40):
            current = frame()
            results = {}
            for name, rubric in scorers.items():
                if name == "new":
                    rubric.update(snapshot_of(rubric, current, env, step))
                    done = rubric.done.copy()
                else:
                    rubric.env.t = step
                    _bind(rubric, current)
                    done = rubric.update()
                results[name] = dict(
                    done=done, hold=rubric.hold.copy(), success=rubric.success(),
                    progress=rubric.done.mean(1) if name == "new" else rubric.progress(),
                    grasped=rubric.grasped(), placed=rubric.placed(), placed_fraction=rubric.placed_fraction())
            for name, result in results.items():
                for key, value in result.items():
                    np.testing.assert_array_equal(value, results["legacy"][key],
                                                  err_msg=f"{task_type} n={n} episode {episode} step {step}: "
                                                          f"{name}.{key}")
        assert scorers["legacy"].hold.any() or scorers["legacy"].done.any(), "the fixture never passes a stage"


@pytest.mark.parametrize("task_type", sorted(STAGES))
def test_every_shared_stage_check_is_the_batch_value_per_row(task_type):
    n, rng = 11, np.random.default_rng([7, *map(ord, task_type)])
    env, frame = _shared_case(task_type, n, rng)
    try:
        legacy = LegacyRubric(copy.deepcopy(env))
    except ValueError:
        return
    rubric = rubric_of(env)
    legacy.env.object_pose, legacy.env.object_aabb = env.object_pose, env.object_aabb
    legacy.env.joint_pos = env.joint_pos
    legacy.reset()
    rubric.reset(reference_of(rubric, env))
    for _ in range(10):
        current = frame()
        rubric.observe(snapshot_of(rubric, current, env))
        legacy._cache = copy.deepcopy(current)
        for stage in rubric.stages:
            expected = np.array([bool(legacy.checks[stage](i)) for i in range(n)])
            np.testing.assert_array_equal(rubric.one.value(stage), expected, err_msg=stage)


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


# ------------------------------------------------------------------------------------------------
# the scorers of main at 91ca724
# ------------------------------------------------------------------------------------------------
class LegacyRubric:
    def __init__(self, env):
        self.env = env
        self._trace = env.robot.knobs.rubric_trace
        self._vectorized = env.vectorized_scoring
        self._timings = getattr(env, "timings", None) or Timings()
        spec = env.spec
        self.task_type = spec["task_type"]
        self.stages = list(STAGES[self.task_type])
        self.opts = dict(spec.get("rubric") or {})
        placement = any(s in self.stages for s in ("PLACE_INTO", "PLACE_ONTO"))
        self._main_box = placement or "HUNG" in self.stages
        self._target_box = (placement or "ON_TARGET" in self.stages
                            or ("MOVE_CLOSE" in self.stages and self.opts.get("move_close_to") == "aabb"))
        self.main = next((o["name"] for o in spec["objects"] if o["role"] == "main"), None)
        self.target = next((o["name"] for o in spec["objects"] if o["role"] == "target"), None)
        # Re-pinned (P6s2b, A17.2): holds from the one table in seconds, ceil(s x rate); main 91ca724 rounded
        # steps x rate / 30, which differs only at rates that are not a multiple of 30 Hz with no shipped task.
        self.holds = task_rules(self.task_type, self.stages, self.opts, env.robot.control_hz).holds
        self.lift_requires_grasp = self.opts.get("lift_requires_grasp", True)
        self.fluid = getattr(env, "fluid", None)
        role = self.opts.get("articulated", "main" if self.task_type in MAIN_ARTICULATED_TASK_TYPES else "target")
        self.artic = {"main": self.main, "target": self.target}.get(role)
        art = env.objects[self.artic].get("articulated") if self.artic in env.objects else None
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
        if self.fluid is not None:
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

    def reset(self):
        n = self.env.num_envs
        self._all_envs = np.ones(n, bool)
        self.done = np.zeros((n, len(self.stages)), bool)
        self.hold = np.zeros((n, len(self.stages)), int)
        self.pos0, self.quat0 = self.env.object_pose(self.main) if self.main else (None, None)
        self._cache = {}
        if self.hinge:
            self.openness0 = self._openness(self.env.joint_pos(self.artic, self.hinge["joint"]))
        self.fluid_in_source0 = self.fluid.counts()[1] if self.fluid is not None else None

    def update(self):
        with self._timings.measure("score_snapshot"):
            self._cache = self._frame()
        with self._timings.measure("score_predicates"):
            if self._trace or (not self._vectorized and self.env.num_envs == 1):
                return self._update_scalar()
            return self._update_batch(self._check_batch if self._vectorized else self._check_pending_scalar)

    def _status_values(self, stage):
        cached = self._cache.setdefault("batch_status", {})
        if stage not in cached:
            cached[stage] = self._check_batch(stage, self._all_envs)
        return cached[stage]

    def _check_scalar(self, stage, i):
        if self.env.num_envs > 1 and stage in BATCH_STATUS_STAGES:
            return bool(self._status_values(stage)[i])
        cached = self._cache.setdefault("predicates", {})
        key = (stage, i)
        if key not in cached:
            fn = self.checks.get(stage)
            cached[key] = bool(fn(i)) if fn is not None else False
        return cached[key]

    def _update_scalar(self):
        for i in range(self.env.num_envs):
            for k, stage in enumerate(self.stages):
                if self.done[i, k]:
                    continue
                ok = self._check_scalar(stage, i)
                if stage.startswith("LIFT") and self.lift_requires_grasp:
                    ok = ok and self._grasp(i)
                if self._trace and i == 0 and self.env.t % self._trace == 0:
                    p, p0 = self._cache.get("mpos", [None])[0], self.pos0[0] if self.main else None
                    print(f"RUBRIC t={self.env.t} stage {stage} ok={ok} grasp={self._grasp(0) if self.main else None} "
                          f"dz={None if p is None else round(float(p[2] - p0[2]), 3)}", flush=True)
                self.hold[i, k] = self.hold[i, k] + 1 if ok else 0
                if self.hold[i, k] >= self.holds.get(stage, 1):
                    self.done[i, k] = True
                    continue
                break
        return self.done.copy()

    def _check_pending_scalar(self, stage, pending):
        if stage in BATCH_STATUS_STAGES:
            return self._status_values(stage)
        values = np.zeros(self.env.num_envs, bool)
        for i in np.flatnonzero(pending):
            values[i] = self._check_scalar(stage, i)
        return values

    def _update_batch(self, check):
        active = np.ones(self.env.num_envs, bool)
        for k, stage in enumerate(self.stages):
            pending = active & ~self.done[:, k]
            if pending.any():
                ok = check(stage, pending)
                if stage.startswith("LIFT") and self.lift_requires_grasp:
                    ok &= self._grasps_batch(self.main).any(axis=1)
                self.hold[pending, k] = np.where(ok[pending], self.hold[pending, k] + 1, 0)
                self.done[pending, k] = self.hold[pending, k] >= self.holds.get(stage, 1)
            active &= self.done[:, k]
        return self.done.copy()

    def _grasps_batch(self, name):
        cached = self._cache.setdefault("grasps", {})
        if name not in cached:
            cols, contact = self.env.contact_cols[name], self._cache["contact"]
            cached[name] = np.stack([
                P.grasping(np.stack([
                    np.logical_or.reduce([contact[ln][:, cols].any(axis=1) for ln in finger])
                    for finger in fingers], axis=-1))
                for fingers in self.env.robot.grasp_fingers.values()], axis=1)
        return cached[name]

    def _touches_batch(self, name):
        cached = self._cache.setdefault("touches", {})
        if name not in cached:
            cols = self.env.contact_cols[name]
            cached[name] = np.logical_or.reduce([
                force[:, cols].any(axis=1) for force in self._cache["contact"].values()])
        return cached[name]

    def _check_batch(self, stage, pending):
        c = self._cache
        if stage in ("GRASP", "GRASP_BOTH"):
            hands = self._grasps_batch(self.main)
            return hands.any(axis=1) if stage == "GRASP" else (hands.shape[1] == 2) & hands.all(axis=1)
        if stage == "TOUCH":
            return self._touches_batch(self.main)
        if stage == "REACH":
            return self._reach(ALL)
        if stage.startswith("LIFT"):
            return self._lift(ALL, stage)
        if stage == "ROTATED":
            return self._rotated(ALL)
        if stage == "MOVE_CLOSE":
            return self._move_close(ALL)
        if stage == "MOVE_CLOSE_XY":
            return self._move_close_xy(ALL)
        if stage in JOINT_STAGE_THRESHOLDS or stage in ("TOGGLED_ON", "TOUCH_AND_MOVE_JOINT"):
            return self.checks[stage](ALL) if stage in self.checks else np.zeros(self.env.num_envs, bool)
        if stage == "UPRIGHT":
            return self._upright(ALL)
        if stage == "ON_TARGET":
            return self._on_target(ALL)
        if stage == "POURED_PROXY":
            return (c["fluid_target"] >= self._pour_need()) & (c["fluid_source"] < self.fluid_in_source0)
        if stage == "HUNG":
            contact = c.get("main_contact")
            touching = np.zeros(self.env.num_envs, bool) if contact is None else contact[:, :self.env.main_contact_n_target].any(axis=1)
            return (~self._grasps_batch(self.main).any(axis=1) & touching &
                    (c["mbox"][:, 0, 2] > self.env.table_top_z + self.env.origins[:, 2] + HUNG_CLEARANCE_M))
        if stage in ("PLACE_INTO", "PLACE_ONTO"):
            return self._placement(stage, ALL)
        if stage == "PLACE_ALL":
            placed = np.ones(self.env.num_envs, bool)
            for placement in self.opts["placements"]:
                placed &= self._named_placement_batch(placement)
            return placed
        if stage == "PYRAMID":
            spec = self.opts["pyramid"]
            top, bottom = spec["top"], list(spec["bottom"])
            pt, low = self._pose(top)[0], np.stack([self._pose(n)[0] for n in bottom])
            tops = np.min([self._box(n)[:, 1, 2] for n in bottom], axis=0)
            # the bottom layer stays together: every pair within PYRAMID_SPREAD_M (two bottoms: their distance)
            spread = np.max([np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
                             for k, a in enumerate(low) for b in low[k + 1:]], axis=0)
            return ((self._box(top)[:, 0, 2] > tops - PYRAMID_SEAT_M)
                    & (np.linalg.norm(pt[:, :2] - low[..., :2].mean(axis=0), axis=1) < PYRAMID_CENTRE_M)
                    & (spread < PYRAMID_SPREAD_M))
        if stage == "CAPPED":
            pp, pq = self._pose(self.main)
            cp, cq = self._pose(self.target)
            rp, rc = quat_to_matrix_wxyz(pq), quat_to_matrix_wxyz(cq)
            goal = pp + (rp @ np.asarray(self.opts["cap_offset"], float)[..., None])[..., 0]
            return ((np.linalg.norm(cp - goal, axis=1) < float(self.opts.get("cap_tol", CAP_TOL_M)))
                    & (np.abs((rp[:, :, 1] * rc[:, :, 1]).sum(axis=1)) > np.cos(np.radians(CAP_MAX_TILT_DEG))))
        fn = self.checks.get(stage)
        values = np.zeros(self.env.num_envs, bool)
        if fn is not None:
            for i in np.flatnonzero(pending):
                values[i] = bool(fn(i))
        return values

    def success(self):
        return self.done[:, -1].copy()

    def grasped(self):
        "(N,) whether each env currently holds the main object (False without a main object)."
        if self.main and (self._vectorized or self.env.num_envs > 1):
            return self._grasps_batch(self.main).any(axis=1)
        return np.array([bool(self._grasp(i)) if self.main else False for i in range(self.env.num_envs)])

    def placed(self):
        "(N,) current placement geometry, before the stage's hold interval completes."
        stages = [s for s in self.stages if s in PLACEMENT_STAGES]
        if self._vectorized and stages:
            return np.logical_or.reduce([self._check_batch(stage, np.ones(self.env.num_envs, bool)) for stage in stages])
        return np.array([any(self._check_scalar(s, i) for s in stages) for i in range(self.env.num_envs)])

    def progress(self):
        return self.done.mean(1)

    def _touch_obj(self, i, name):
        if self.env.num_envs > 1:
            return bool(self._touches_batch(name)[i])
        cols = self.env.contact_cols[name]
        return any(self._cache["contact"][ln][i, cols].any() for links in self.env.hand_links.values() for ln in links)

    def _grasp_obj(self, i, name):
        return any(self._hand_grasps(i, name))

    def _hand_grasps(self, i, name):
        if self.env.num_envs > 1:
            return self._grasps_batch(name)[i]
        cached = self._cache.setdefault("hand_grasps", {})
        key = (i, name)
        if key in cached:
            return cached[key]
        cols = self.env.contact_cols[name]
        cached[key] = [P.grasping([any(self._cache["contact"][ln][i, cols].any() for ln in finger) for finger in fingers])
                       for fingers in self.env.robot.grasp_fingers.values()]
        return cached[key]

    # ---- predicates shared with DROID: `i` is one env's row or ALL (the whole wave) ----
    def _held(self, i, name=None):
        "Whether `name` (default: the main object) is held, at row `i` or for the wave."
        name = name or self.main
        if isinstance(i, slice):
            return self._grasps_batch(name).any(axis=1)
        return self._grasp_obj(i, name)

    def _touch_at(self, i):
        return self._touches_batch(self.main) if isinstance(i, slice) else self._touch(i)

    def _finger_points(self):
        "(N, K, 3): the first two tracked links of every hand (REACH's finger points)."
        cached = self._cache.get("finger_points")
        if cached is None:
            cached = self._cache["finger_points"] = np.stack(
                [f for fs in self._cache["fingers"].values() for f in fs], axis=-2)
        return cached

    def _reach(self, i):
        touch = self._touch_at(i)
        if self.task_type in REACH_BY_TOUCH_TASK_TYPES:
            return touch
        return P.reach(self._finger_points()[i], self._cache["mpos"][i], touch)

    def _grasp(self, i):
        return self._grasp_obj(i, self.main)

    def _grasp_both(self, i):
        "Both hands hold the main object (each with both fingers in contact): a two-handed grasp."
        return len(self.env.hand_links) == 2 and all(self._hand_grasps(i, self.main))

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
            return np.zeros(self.env.num_envs, bool)[i]
        return contact[i, : self.env.main_contact_n_target].any(axis=-1)

    def _placement(self, stage, i):
        """PLACE_INTO / PLACE_ONTO on the main object's and target's AABBs, released.

        Default (no `rubric.place_check`): DROID's predicates -- PLACE_INTO on top of or inside
        (predicates.on_top_aabb / inside_aabb), PLACE_ONTO on top. `place_check` selects a
        per-task variant: `on` -- on top (for PLACE_INTO with the centre CONTAINER_WALL_MARGIN
        inside the walls) and touching the target; `inside` -- predicates.sunk_into;
        `seated_strict` -- predicates.seated_in."""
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
        return P.touched_and_moved_joint(self._touch_at(i), self._cache["openness"][i],
                                         self.openness0[i], self.task_type)

    def _toggled(self, i):
        tg = self.toggle  # `on_below`: a button pressed toward its lower limit (a lamp's top button)
        below = "on_below" in tg
        return P.toggled(self._cache["toggle"][i], tg["on_below"] if below else tg["on_above"],
                         below=below)

    def _pour_need(self):
        "Balls/particles needed in the target: any one foam ball; for PBD liquid REALM's particle threshold."
        need = getattr(self.fluid, "min_in_target", None)
        return need if need is not None else max(min(POUR_MIN_PARTICLES, self.fluid.n), POUR_MIN_FRACTION * self.fluid.n)

    def _poured(self, i):
        return (self._cache["fluid_target"][i] >= self._pour_need()
                and self._cache["fluid_source"][i] < self.fluid_in_source0[i])

    def _hung(self, i):
        contact = self._cache.get("main_contact")
        return (not self._grasp(i) and contact is not None
                and bool(contact[i, :self.env.main_contact_n_target].any())
                and self._cache["mbox"][i, 0, 2] >
                self.env.table_top_z + float(self.env.scene.env_origins[i, 2]) + HUNG_CLEARANCE_M)

    def _upright(self, i):
        return P.upright(P.wxyz_to_xyzw(self._cache["mquat"][i])) & ~np.asarray(self._held(i))

    def _on_target(self, i):
        """push_to / place_on_mark: the main object's origin over the target's footprint, released.
        `rubric.target_margin` (m per side, default 0) grows the footprint (shrinks it if negative)."""
        box = self._cache["tbox"][i]
        grow = float(self.opts.get("target_margin", 0.0))
        return (P.in_footprint(self._cache["mpos"][i], box[..., 0, :], box[..., 1, :], margin=-grow)
                & ~np.asarray(self._held(i)))

    def _placed_named(self, i, placement):
        """One rubric.placements entry, [object, target] or [object, target, inside | on]
        (default: place_check), released: `on` is predicates.on_top_aabb (DROID's on top, no
        target contact), anything else predicates.sunk_into."""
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
        rp, rc = quat_to_matrix_wxyz(pq[i]), quat_to_matrix_wxyz(cq[i])
        off = np.asarray(self.opts["cap_offset"], float)
        near = np.linalg.norm(cp[i] - (pp[i] + rp @ off)) < float(self.opts.get("cap_tol", CAP_TOL_M))
        return near and abs(float(np.dot(rp[:, 1], rc[:, 1]))) > np.cos(np.radians(CAP_MAX_TILT_DEG))

    def _place_all(self, i):
        return all(self._placed_named(i, p) for p in self.opts["placements"])

    def placed_fraction(self):
        "put_all: fraction of the placements done, per env (partial credit for multi-object sorts)."
        pl = self.opts.get("placements") or []
        if not pl:
            return self.success().astype(float)
        return np.array([np.mean([self._placed_named(i, p) for p in pl]) for i in range(self.env.num_envs)])

    def _pyramid(self, i):
        spec = self.opts.get("pyramid") or {}
        top, bottom = spec["top"], list(spec["bottom"])
        pt = self._pose(top)[0][i]
        low = [self._pose(n)[0][i] for n in bottom]
        tops = [self._box(n)[i, 1, 2] for n in bottom]
        top_bottom = self._box(top)[i, 0, 2]
        mid = np.mean([p[:2] for p in low], axis=0)
        spread = max(np.linalg.norm(a[:2] - b[:2]) for k, a in enumerate(low) for b in low[k + 1:])
        return (top_bottom > min(tops) - PYRAMID_SEAT_M
                and np.linalg.norm(pt[:2] - mid) < PYRAMID_CENTRE_M
                and spread < PYRAMID_SPREAD_M)

    def _pose(self, name):
        "An owned frame's pose, shared by all scalar and batch checks until the next update."
        cached = self._cache.setdefault("poses", {})
        if name not in cached:
            prefix = "m" if name == self.main else "t" if name == self.target else None
            if prefix and prefix + "quat" in self._cache:
                cached[name] = self._cache[prefix + "pos"], self._cache[prefix + "quat"]
            else:
                cached[name] = self.env.object_pose(name)
        return cached[name]

    def _box(self, name):
        "Compute a whole-wave box once, including in scalar multi-object predicates."
        cached = self._cache.setdefault("boxes", {})
        if name not in cached:
            key = "mbox" if name == self.main else "tbox" if name == self.target else None
            cached[name] = (self._cache[key] if key in self._cache
                            else self.env.object_aabb(name, self._pose(name)))
        return cached[name]

    def _named_placement_batch(self, placement):
        cached = self._cache.setdefault("named_placements", {})
        key = tuple(placement)
        if key not in cached:
            cached[key] = self._placed_named(ALL, placement)
        return cached[key]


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
        return predicates.rotated(state.obj(self.main_name).orientation, self.mo_rot_orig)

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
