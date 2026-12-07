"""The one ladder's Rubric scores many environments as the frozen Rubric of 056dcf5 (its row and whole-wave paths).

Until P6s2a the shared Rubric had a per-row and a whole-wave form of every check, compared here with each other.
The one ladder evaluates the wave only, so each case now compares it with both forms of the frozen copy
(tests/frozen_ladders.py): stage holds, sticky completion, the per-stage values and the per-robot grasp input.
"""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.environments.shared_reader import wave_facts
from realm.environments.shared_scoring import (
    LinkContactInputs,
    ObjectFacts,
    RobotFacts,
    SharedSnapshot,
    WaveFacts,
    shared_scorer,
)
from realm.environments.ladder import Rules, Scorer, stage_lists
from tests import frozen_ladders as frozen
from tests.fakes.shared_rubric import reference_of, rubric_of, snapshot_of
from tests._sweeps import cases  # noqa: E402

ALL = slice(None)
STAGES = stage_lists()


@pytest.fixture(autouse=True)
def _pre_package_rules(monkeypatch):
    """The frozen references score with the rules before the scoring package (tests/fakes/pre_package_rules.py); the
    package's rules are pinned in tests/test_scoring_package.py."""
    from tests.fakes.pre_package_rules import pre_package_rules

    pre_package_rules(monkeypatch)


@pytest.mark.parametrize("task_type", ["pick", "put", "rotate", "stack", "upright", "push", "push_to", "place_on_mark", "pour_proxy", "carry_two_hands", "hang", "open_drawer", "close_drawer"])
@pytest.mark.parametrize("place_check", [None, "inside", "on", "seated_strict"])
@pytest.mark.sweep(dict(place_check=None), *cases(task_type=["put"], place_check=["inside", "on", "seated_strict"]))
def test_batched_common_predicates_and_progression_match_scalar(task_type, place_check):
    if task_type not in STAGES:
        pytest.skip("task type has no shared rubric")
    n = 19
    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30, grasp_fingers={"left": [["l1"], ["l2"]],
                                                               "right": [["r1"], ["r2"]]})
    env = SimpleNamespace(num_envs=n, robot=robot, vectorized_scoring=False,
                          hand_links={"left": ["l1", "l2"], "right": ["r1", "r2"]},
                          table_top_z=0., origins=np.zeros((n,3)),
                          scene=SimpleNamespace(env_origins=np.zeros((n,3))),
                          spec=dict(name="fixture", task_type=task_type,
                                    rubric=dict(place_check=place_check, articulated="main"),
                                    objects=[dict(name="main", role="main"),
                                                                dict(name="target", role="target")]),
                          objects={"main": dict(articulated=dict(toggle=dict(joint="button", on_above=.1),
                                                               openable=dict(joint="lid", closed=0., open=1.)))},
                          fluid=SimpleNamespace(n=100, counts=lambda: (np.zeros(n), np.full(n, 100))),
                          joint_pos=lambda *_: np.zeros(n), contact_cols={"main": [0]}, main_contact_n_target=1,
                          object_pose=lambda _: (np.zeros((n, 3)), np.tile([1., 0, 0, 0], (n, 1))))
    traced = rubric_of(copy.deepcopy(env))
    traced.trace = 3                                             # print every third step
    plain, old = rubric_of(copy.deepcopy(env)), rubric_of(copy.deepcopy(env), frozen.Rubric)
    for rubric in (traced, plain, old):
        rubric.reset(reference_of(rubric, env))
    rng = np.random.default_rng(13)
    for t in range(40):
        mpos, tpos = rng.uniform(-0.15, 0.15, (2, n, 3))
        quat = rng.normal(size=(n, 4))
        quat /= np.linalg.norm(quat, axis=1)[:, None]
        frame = dict(mpos=mpos, mquat=quat, tpos=tpos,
                     mbox=np.stack((mpos - .01, mpos + .01), axis=1),
                     tbox=np.stack((tpos - .05, tpos + .05), axis=1),
                     contact={ln: rng.random((n, 1)) < .6 for ln in ("l1", "l2", "r1", "r2")},
                     fingers={s: [rng.uniform(-.1, .1, (n, 3)) for _ in range(2)] for s in ("left", "right")},
                     main_contact=rng.random((n, 2)) < .5, toggle=rng.uniform(0, .2, n), openness=rng.random(n),
                     fluid_target=rng.integers(0, 100, n), fluid_source=rng.integers(0, 100, n))
        expected_done = old.update(snapshot_of(old, frame, env, t))
        traced.update(snapshot_of(traced, frame, env, t))
        plain.update(snapshot_of(plain, frame, env, t))
        for rubric in (traced, plain):
            np.testing.assert_array_equal(rubric.done, expected_done)
            np.testing.assert_array_equal(rubric.one.ladder.hold, old.hold)
            np.testing.assert_array_equal(rubric.done.mean(1), old.progress())
            np.testing.assert_array_equal(rubric.grasped(), old.grasped())
            np.testing.assert_array_equal(rubric.placed(), old.placed())
        for stage in old.stages:
            expected = [bool(old.checks[stage](i)) for i in range(n)]
            np.testing.assert_array_equal(old._check_batch(stage, np.ones(n, bool)), expected)
            np.testing.assert_array_equal(plain.one.value(stage), expected)


def test_rubric_trace_prints_env_zero_s_evaluated_stages_from_the_ladder(capsys):
    "Pinned output: the stages env 0 evaluated this update, in order, up to the first not done."
    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30, grasp_fingers={"right": [["r1"], ["r2"]]})
    env = SimpleNamespace(num_envs=2, robot=robot, vectorized_scoring=False, t=0, objects={},
                          hand_links={"right": ["r1", "r2"]}, contact_cols={"main": [0]},
                          spec=dict(name="fixture", task_type="pick", rubric=dict(stage_hold_steps={"GRASP": 2}),
                                    objects=[dict(name="main", role="main")]),
                          object_pose=lambda _: (np.zeros((2, 3)), np.tile([1., 0, 0, 0], (2, 1))))
    rubric = rubric_of(env)
    rubric.trace = 2
    rubric.reset(reference_of(rubric, env))
    lifted = np.array([[0, 0, .2], [0, 0, 0]])
    script = [  # (main position, both fingers touching)
        (np.zeros((2, 3)), False), (np.zeros((2, 3)), True), (np.zeros((2, 3)), True),
        (np.zeros((2, 3)), True), (lifted, True), (lifted, False), (lifted, True)]
    for t, (mpos, touching) in enumerate(script):
        frame = dict(mpos=mpos, mquat=np.tile([1., 0, 0, 0], (2, 1)), mbox=np.stack((mpos - .01, mpos + .01), axis=1),
                     contact={ln: np.full((2, 1), touching) for ln in ("r1", "r2")},
                     fingers={"right": [np.full((2, 3), 1.), np.full((2, 3), 1.)]})
        rubric.update(snapshot_of(rubric, frame, env, t))
    assert capsys.readouterr().out.splitlines() == [
        "RUBRIC t=0 stage REACH ok=False grasp=None dz=0.0",          # no grasp evaluated this frame
        "RUBRIC t=2 stage GRASP ok=True grasp=True dz=0.0",
        "RUBRIC t=2 stage LIFT_LARGE ok=False grasp=True dz=0.0",
        "RUBRIC t=4 stage LIFT_LARGE ok=True grasp=True dz=0.2",
        "RUBRIC t=6 stage LIFT_LARGE ok=True grasp=True dz=0.2",
    ]


def test_self_collision_mask_excludes_diagonal_and_joint_neighbours():
    from realm.sim.contact_topology import self_mask

    mask = self_mask(["upper", "hand"], ["torso", "upper", "forearm", "hand"],
                     [("torso", "upper"), ("upper", "forearm"), ("forearm", "hand")])
    np.testing.assert_array_equal(mask, [[False, False, False, True], [True, True, False, False]])


@pytest.mark.parametrize("task_type, stage", [("put_all", "PLACE_ALL"), ("stack_pyramid", "PYRAMID"),
                                            ("cap_pen", "CAPPED"), ("arrange", "ARRANGED")])
def test_multi_object_batches_match_scalar_and_read_geometry_once_per_frame(task_type, stage):
    "ARRANGED has no frozen check: it is PLACE_ALL's, compared with the frozen PLACE_ALL on the same placements."
    from collections import Counter

    n, rng = 17, np.random.default_rng(75)
    names = ("main", "target", "other", "base")
    poses, boxes, reads = {}, {}, Counter()

    def pose(name):
        reads["pose", name] += 1
        return poses[name]

    def box(name, pose=None):
        reads["box", name] += 1
        return boxes[name]

    for name in names:
        poses[name] = np.zeros((n, 3)), np.tile([1., 0, 0, 0], (n, 1))
    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30,
                            grasp_fingers={"left": [["l1"], ["l2"]], "right": [["r1"], ["r2"]]})
    opts = dict(placements=[["main", "target", "inside"], ["other", "target", "on"]],
                pyramid=dict(top="main", bottom=["other", "base"]), cap_offset=[.01, .02, .03])
    env = SimpleNamespace(num_envs=n, robot=robot, vectorized_scoring=False, objects={},
                          hand_links={"left": ["l1", "l2"], "right": ["r1", "r2"]},
                          contact_cols={name: [i] for i, name in enumerate(names)}, main_contact_n_target=1,
                          spec=dict(name="complex", task_type=task_type, rubric=opts,
                                    objects=[dict(name="main", role="main"), dict(name="target", role="target")]),
                          object_pose=pose, object_aabb=box)
    old_env = copy.copy(env)
    old_env.spec = dict(env.spec, task_type="put_all" if task_type == "arrange" else task_type)
    old_stage = "PLACE_ALL" if stage == "ARRANGED" else stage
    old, new = rubric_of(old_env, frozen.Rubric), rubric_of(env)
    old.reset(reference_of(old, env))
    new.reset(reference_of(new, env))
    for t in range(30):
        for name in names:
            pos = rng.uniform(-.1, .1, (n, 3))
            quat = rng.normal(size=(n, 4))
            quat /= np.linalg.norm(quat, axis=1)[:, None]
            poses[name] = pos, quat
            boxes[name] = np.stack((pos-.04, pos+.04), axis=1)
        # Exercise positive geometry as well as random failures, with released objects.
        positive = slice(0, n // 2)
        if stage == "CAPPED":
            from realm.geometry import quat_to_matrix_wxyz

            poses["target"][1][positive] = poses["main"][1][positive]
            poses["target"][0][positive] = (poses["main"][0][positive]
                + (quat_to_matrix_wxyz(poses["main"][1][positive]) @ np.asarray(opts["cap_offset"])[..., None])[..., 0])
        else:
            poses["main"][0][positive] = [0, 0, .08] if stage == "PYRAMID" else [0, 0, 0]
            poses["other"][0][positive] = [-.03, 0, 0] if stage == "PYRAMID" else [0, 0, .08]
            poses["base"][0][positive] = [.03, 0, 0]
            poses["target"][0][positive] = [0, 0, 0]
        for name in names:
            pos = poses[name][0]
            boxes[name] = np.stack((pos-.04, pos+.04), axis=1)
        frame = dict(mpos=poses["main"][0], mquat=poses["main"][1],
                     tpos=poses["target"][0], tquat=poses["target"][1],
                     mbox=boxes["main"], tbox=boxes["target"],
                     contact={ln: rng.random((n, len(names))) < .3 for ln in ("l1", "l2", "r1", "r2")},
                     fingers={side: [rng.uniform(-.1, .1, (n, 3)) for _ in range(2)]
                              for side in env.hand_links}, main_contact=rng.random((n, 2)) < .5)
        for flags in frame["contact"].values():
            flags[positive] = False
        a = old.update(snapshot_of(old, frame, env, t))
        new.update(snapshot_of(new, frame, env, t))
        if stage != "ARRANGED":                                       # arrange's ladder is not put_all's
            np.testing.assert_array_equal(a, new.done)
            np.testing.assert_array_equal(old.hold, new.one.ladder.hold)
        expected = np.array([old.checks[old_stage](i) for i in range(n)])
        assert expected[positive].all()
        np.testing.assert_array_equal(new.one.value(stage), expected)
        np.testing.assert_array_equal(new.placed(), expected if stage == "ARRANGED" else old.placed())
        np.testing.assert_array_equal(new.placed_fraction(), old.placed_fraction())
        # Each frame is read once per rubric; repeated checks cannot cause N whole-wave reads.
        assert all(count <= 2 for count in reads.values()), (t, reads)
        reads.clear()


def test_stage_values_are_computed_once_per_frame_and_expire_on_the_next(monkeypatch):
    from realm.environments import ladder
    from realm.performance import Timings

    calls, value = [], [True]
    monkeypatch.setitem(ladder.STAGE_CHECKS, "PLACE_INTO",
                        lambda x, ref, rules, pending: calls.append(pending.copy()) or np.array([value[0]]))
    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30, grasp_fingers={"left": [["l1"], ["l2"]]})
    spec = dict(name="fixture", task_type="put_all", rubric=dict(stage_hold_steps={"REACH": 1}),
                objects=[dict(name="main", role="main")])
    rubric = shared_scorer(spec, wave_facts(spec, RobotFacts.of(robot), ObjectFacts(1, contact_cols={"main": [0]})),
                           timings=Timings(enabled=True))
    rubric.one.ladder = ladder.StageLadder(["PLACE_INTO"], {"PLACE_INTO": 2})
    rubric.one.rules = dataclasses.replace(rubric.one.rules, stages=("PLACE_INTO",))
    pose = (np.zeros((1, 3)), np.array([[1., 0, 0, 0]]))     # the placements track the main object's speed
    rubric.reset(SharedSnapshot(main_pose=pose))
    rubric.update(SharedSnapshot(main_pose=pose))
    assert rubric.placed().tolist() == [True]
    assert rubric.placed().tolist() == [True] and len(calls) == 1
    value[0] = False
    rubric.update(SharedSnapshot(main_pose=pose))
    assert rubric.placed().tolist() == [False] and len(calls) == 2
    assert rubric.one.ladder.hold.tolist() == [[0]]
    assert rubric.timings.sections["score_predicates"][1] == 2


@pytest.mark.parametrize("task_type, expected", [("pick", ["main"]), ("rotate", []), ("cap_pen", ["main"]),
                                             ("put", ["main", "target"]), ("hang", ["main"])])
def test_frame_reads_only_geometry_used_by_the_task(task_type, expected):
    "The boxes TaskEnv.score_snapshot reads for the rubric: the ones its stages use."
    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30, grasp_fingers={"left": [["l1"], ["l2"]]})
    spec = dict(name="fixture", task_type=task_type, rubric={"cap_offset": [0, 0, 0]},
                objects=[dict(name="main", role="main"), dict(name="target", role="target")])
    facts = wave_facts(spec, RobotFacts.of(robot), ObjectFacts(2, contact_cols={"main": [0]}))
    read = [name for name, flag in (("main", facts.reads_main_box), ("target", facts.reads_target_box)) if flag]
    assert read + list(facts.extra_boxes) == expected and facts.extra_poses == ()


def link_inputs(n, groups, contact_cols, snapshot, **wave):
    "The hands' input adapter over ``snapshot`` (main object ``main`` unless ``wave`` says otherwise)."
    facts = ObjectFacts(n, contact_cols=contact_cols, main_contact_n_target=1)
    return LinkContactInputs(snapshot, WaveFacts(RobotFacts(30, groups), facts, **{"main": "main", **wave}))


def frozen_rows(n, groups, contact_cols, cache, **attrs):
    "The frozen Rubric's row and wave checks on a frame ``cache``, without a spec (as the old tests built it)."
    rubric = object.__new__(frozen.Rubric)
    rubric.num_envs, rubric.robot = n, frozen.RobotFacts(30, groups)
    rubric.facts = frozen.ObjectFacts(n, contact_cols=contact_cols, main_contact_n_target=1)
    rubric.main, rubric.opts, rubric._cache = "main", {}, cache
    for name, value in attrs.items():
        setattr(rubric, name, value)
    return rubric


@pytest.mark.parametrize("count", [1, 2, 19])
def test_default_contact_batches_match_explicit_multisegment_finger_checks(count):
    "The per-robot grasp input: a hand grasps when each finger has a link in contact with the object's columns."
    rng = np.random.default_rng(114)
    groups = {"left": [["l1", "l2"], ["l3", "l4"]], "right": [["r1"], ["r2"]]}
    links = {side: [link for finger in fingers for link in finger] for side, fingers in groups.items()}
    for _ in range(10):
        contact = {ln: rng.random((count, 4)) < .4 for side in links.values() for ln in side}
        inputs = link_inputs(count, groups, {"object": [0, 2]}, SharedSnapshot(contact=contact), main="object")
        old = frozen_rows(count, groups, {"object": [0, 2]}, dict(contact=contact), main="object")
        expected = [[all(any(contact[ln][i, [0, 2]].any() for ln in finger) for finger in fingers)
                     for fingers in groups.values()] for i in range(count)]
        np.testing.assert_array_equal(inputs.hand_grasps("object"), expected)
        np.testing.assert_array_equal(inputs.touching("object"),
                                      [any(flags[i, [0, 2]].any() for flags in contact.values()) for i in range(count)])
        np.testing.assert_array_equal(inputs.grasped(), np.asarray(expected).any(axis=1))
        for i in range(count):
            np.testing.assert_array_equal(old._hand_grasps(i, "object"), expected[i])
            assert old._touch_obj(i, "object") == inputs.touching("object")[i]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", [None, "inside", "on", "seated_strict"])
def test_wave_placement_keeps_the_row_values_at_the_boundaries(dtype, mode):
    "One ulp either side of every box face, both dtypes: the wave value equals the frozen per-row value."
    n = 18
    groups = {"left": [["l1"], ["l2"]]}
    lo, hi = np.zeros((n, 3), dtype), np.full((n, 3), .1, dtype)
    x = np.tile(np.array([.01, .09, 0., .1, .05, .05], dtype), 3)
    x[:6], x[6:12] = np.nextafter(x[:6], dtype(-np.inf)), np.nextafter(x[6:12], dtype(np.inf))
    centre = np.c_[x, np.full(n, .05, dtype), np.tile(np.array([.08, .1, -.01], dtype), 6)].astype(dtype)
    main_lo, main_hi = centre.copy(), centre.copy()
    cache = dict(mpos=centre, mbox=np.stack((main_lo, main_hi), axis=1), tbox=np.stack((lo, hi), axis=1),
                 main_contact=np.ones((n, 1), bool), contact={ln: np.zeros((n, 1), bool) for ln in ("l1", "l2")})
    old = frozen_rows(n, groups, {"main": [0]}, cache, opts=dict(place_check=mode))
    snapshot = SharedSnapshot(contact=cache["contact"], main_pose=(centre, None), main_box=cache["mbox"],
                              target_box=cache["tbox"], main_contact=cache["main_contact"])
    inputs = link_inputs(n, groups, {"main": [0]}, snapshot, reads_main_box=True, reads_target_box=True)
    scorer = Scorer(Rules("put", ("PLACE_INTO", "PLACE_ONTO", "ON_TARGET"), dict(place_check=mode)), None)
    old.checks = {"PLACE_INTO": old._place, "PLACE_ONTO": old._place_onto, "ON_TARGET": old._on_target}
    for stage, fn in old.checks.items():
        expected = np.array([fn(i) for i in range(n)])
        np.testing.assert_array_equal(old._check_batch(stage), expected)
        np.testing.assert_array_equal(scorer.evaluate(stage, inputs), expected)


@pytest.mark.parametrize("mode", [None, "on"])
def test_default_placement_is_droids_and_place_check_on_adds_target_contact(mode):
    "No place_check: predicates.on_top_aabb (DROID); `on` also needs the main object touching the target."
    lo, hi = np.array([[-.05, -.05, 0.]] * 2), np.array([[.05, .05, .05]] * 2)
    m_lo, m_hi = np.array([[-.01, -.01, .05]] * 2), np.array([[.01, .01, .07]] * 2)
    tbox, mbox = np.stack((lo, hi), axis=1), np.stack((m_lo, m_hi), axis=1)
    scorer = Scorer(Rules("stack", ("PLACE_ONTO",), dict(place_check=mode)), None)

    def place_onto(mbox):
        snapshot = SharedSnapshot(contact={ln: np.zeros((2, 1), bool) for ln in ("l1", "l2")}, main_box=mbox,
                                  target_box=tbox, main_contact=np.array([[True], [False]]))
        inputs = link_inputs(2, {"left": [["l1"], ["l2"]]}, {"main": [0]}, snapshot, reads_main_box=True,
                             reads_target_box=True)
        return scorer.evaluate("PLACE_ONTO", inputs)

    assert place_onto(mbox).tolist() == [True, mode is None]
    mbox[:, :, 2] += .03                                                # hovering 3 cm above: never on top
    assert not place_onto(mbox).any()
