"""DROID's env scores a wave with one WaveScorer exactly as the legacy per-env ladders did.

The reader's host half (``realm.environments.env_logic.DroidWaveLogic``) is driven through its state assembly
(``_assemble_states``, fed what ``DroidReader._read_states`` reads: see :func:`refresh`) and the env's scoring calls
(:func:`score_step`, :func:`start_episode`: ``Env.step`` / ``Env.warmup``) with the simulator data faked
(tests/fakes/sim_data.py);
the expected values come from ``LegacyTaskProgression`` (main at 91ca724) on the env's EnvStates, and from the
frozen DroidWaveScorer of 056dcf5 (tests/frozen_ladders.py) on the env's own Snapshot, bit for bit. The env is read
through the per-env reads ``realm.run.rollout`` uses (``stage_done``, ``grasping``); the rest of the 1.x ladder (touch, a
row's reset and memory) through row views of its scorer (tests/fakes/droid_progression.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments.env_logic import DroidWaveLogic, contact_columns, own_columns, wave_main_names
from realm.environments.spec import ObjectSpec
from realm.common.performance import Timings
from tests import frozen_ladders
from tests.fakes.droid_progression import env_rows
from tests.fakes.sim_data import FakeArticulation
from tests.test_scoring_equivalence import LegacyTaskProgression, droid_checks_only, stages_completed
from tests._paths import droid_task_cfg
from tests._sweeps import COVERING

GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 0.8
@pytest.fixture(autouse=True)
def _droid_checks_only(monkeypatch):
    """This module compares DROID's checks and ladder walk with references that have no
    holds and no LIFT gate (main 91ca724, frozen 056dcf5), so its DROID scorers run without them too; DROID's holds
    and gate are pinned both ways in test_one_ladder."""
    droid_checks_only(monkeypatch)


CASES = {"put": (("cube", (.04, .04, .04), None), ("bowl", (.2, .2, .1), None)),
         "open_drawer": (("drawer", (.4, .3, .3), (0.0, 0.3)),)}


def start_episode(env):
    """The warm-up's end (``Env.warmup``): ladders, holds and PUSH memory cleared, the references
    captured at the state the policy first observes."""
    env.scorer.reset(env.scorer.snapshot)
    env._progress_values[:] = 0.0


def score_step(env):
    "A step's score (``Env.step``): one update on the snapshot the state read made."
    env._progress_values[:] = env.scorer.update(env._snapshot)


def start_legacy(ladders, states):
    "The same start on the legacy per-env ladders."
    for p, state in zip(ladders, states):
        p.reset()
        p.capture_reference(state)


def refresh(env):
    "``DroidReader._read_states`` on the faked data: the packed host snapshot, then the contact scalars."
    handles = env.handles
    fields = dict(body_pos=handles.robot.data.body_link_pos_w.torch, body_quat=handles.robot.data.body_link_quat_w.torch,
                  joint_pos=handles.robot.data.joint_pos.torch, joint_vel=handles.robot.data.joint_vel.torch)
    for key, asset in handles.objects.items():
        spec = handles.layout.prototype(key).spec
        if not spec.fixed_base:
            fields["pose", key] = asset.data.root_pose_w.torch
        if spec.is_articulated:
            fields["joints", key] = asset.data.joint_pos.torch
    return env._assemble_states({k: np.array(v, np.float64) for k, v in fields.items()}, env._contact_tensors())


def fake_env(task_type, n, rng, monkeypatch):
    "DROID's reader over faked robot, object and contact data; returns (env, step(rng) -> None)."
    objects = CASES[task_type]
    env = DroidWaveLogic()
    env.timings, env.num_envs, env.ee_control = Timings(), n, False
    env._origins = rng.normal(size=(n, 3))
    env._progress_values = np.zeros(n)
    env.definition = SimpleNamespace(name="droid", base_height=0.0, gripper_open=GRIPPER_OPEN,
                                     gripper_closed=GRIPPER_CLOSED, finger_points=lambda p, q: np.asarray(p, float),
                                     ee_quat=lambda q: np.asarray(q, float))
    robot = FakeArticulation(body_link_pos_w=np.zeros((n, 4, 3)), body_link_quat_w=np.tile([0., 0, 0, 1], (n, 4, 1)),
                             joint_pos=np.zeros((n, 8)), joint_vel=np.zeros((n, 8)))
    env._joint_vel_limits = np.full((n, 8), 2.0)
    assets = {name: FakeArticulation(root_pose_w=np.tile([0., 0, 0, 0, 0, 0, 1], (n, 1)),
                                     joint_pos=np.zeros((n, 2), np.float32))
              for name, _, _ in objects}
    prototypes = {name: SimpleNamespace(spec=SimpleNamespace(fixed_base=False, is_articulated=limits is not None))
                  for name, _, limits in objects}
    handles = [{name: SimpleNamespace(
        spec=ObjectSpec(name=name, role="main", kind="primitive", position=[0, 0, 0], bounding_box=list(box),
                        primitive={"shape": "cube"}),
        key=name, inst=i, has_view=True, articulated=limits is not None, joint_id=1, joint_limits=limits,
        origin_offset=None, root_link_offset=None) for name, box, limits in objects} for i in range(n)]
    main = objects[0][0]
    target = objects[1][0] if len(objects) > 1 else None
    env.handles = SimpleNamespace(robot=robot, objects=assets, env_objects=handles,
                            layout=SimpleNamespace(prototype=lambda key: prototypes[key]),
                            contacts=SimpleNamespace(main_name=main, target_name=target, main_names=[main]),
                            finger_link_ids=[1, 2], ee_body_id=3, gripper_joint_id=7, arm_joint_ids=list(range(7)))
    env._contact_columns = None
    openness = [None if task_type == "put" or i % 2 else float(rng.uniform(0, .2)) for i in range(n)]
    specs = [SimpleNamespace(task="t", task_type=task_type, instruction="", init_joint_openness=o,
                             main_object=lambda: SimpleNamespace(name=main),
                             target_object=lambda: None if target is None else SimpleNamespace(name=target),
                             robot=SimpleNamespace(control="joint", position=[0, 0, 0], orientation=[0, 0, 0, 1],
                                                   base_height=None))
             for o in openness]
    env._bind(SimpleNamespace(env_specs=specs))
    contacts = {}
    env._contact_tensors = lambda: contacts["value"]

    def step(rng):
        "New simulator data: the main object near the target, sometimes lifted, fingers around it."
        world = env._origins + rng.uniform(-.05, .05, (n, 3))
        pose = assets[main].data.root_pose_w.torch
        moved = world + np.where(rng.random((n, 1)) < .5, rng.normal(0, .03, (n, 3)), [[0, 0, .08]])
        pose[:, :3] = moved
        pose[:, 3:] = np.where(rng.random((n, 1)) < .7, Rotation.from_euler("z", rng.uniform(-3, 3, (n, 1))).as_quat(),
                               Rotation.random(n, random_state=rng).as_quat())
        if target is not None:
            assets[target].data.root_pose_w.torch[:, :3] = world
        assets[main].data.joint_pos.torch[:, 1] = rng.uniform(-.02, .32, n)
        robot.data.body_link_pos_w.torch[:, 1:3] = moved[:, None] + rng.normal(0, .04, (n, 2, 3))
        robot.data.body_link_pos_w.torch[:, 3] = rng.normal(size=(n, 3))
        robot.data.joint_pos.torch[:] = rng.uniform(0, GRIPPER_CLOSED, (n, 8))
        touching = rng.random(n) < .7
        contacts["value"] = (np.where(rng.random((n, 2)) < .8, 1.5, 0.0).astype(np.float32) * touching[:, None],
                             (touching * 2.0).astype(np.float32), None if target is None else np.zeros(n, np.float32),
                             rng.random(n) < .1, rng.random(n) < .1)

    legacy = [LegacyTaskProgression(task_type, main, target, gripper_open=GRIPPER_OPEN,
                                    gripper_closed=GRIPPER_CLOSED, init_joint_openness=o) for o in openness]
    return env, step, legacy


@pytest.mark.parametrize("task_type", sorted(CASES))
def test_env_scores_each_env_as_the_legacy_ladder(task_type, monkeypatch):
    n, rng = 9, np.random.default_rng(len(task_type))
    env, step, legacy = fake_env(task_type, n, rng, monkeypatch)
    twin, rows = FrozenTwin(env), env_rows(env)
    advanced = 0
    for t in range(45):
        step(rng)
        refresh(env)
        if t == 20:                                                   # a subset of envs starts over
            for i in (1, 4, 5):
                rows[i].reset()
                legacy[i].reset()
            twin.reset_rows((1, 4, 5))
        if t == 35:                                                   # env.reset() of the whole wave
            env.scorer.reset()
            twin.scorer.reset()
            for p in legacy:
                p.reset()
        score_step(env)
        twin.compare(t)
        expected = [p.update(state) for p, state in zip(legacy, env.states)]
        count = [len(p.stages) for p in legacy]
        np.testing.assert_array_equal(stages_completed(env._progress_values, count), stages_completed(expected, count),
                                      err_msg=f"step {t}")
        if t == 3:                                                    # the warm-up ends: the episode starts
            start_episode(env)
            twin.start()
            start_legacy(legacy, env.states)
        for i, (p, state) in enumerate(zip(legacy, env.states)):
            row = rows[i]
            assert list(env.stage_done(i).items()) == list(p.stages.items()), (t, i)
            assert row.first_incomplete_stage() == p.first_incomplete_stage()
            assert env.grasping(i) == bool(p.check_grasp(state)), (t, i)
            assert row.check_touch(state) == bool(p.check_touch(state)), (t, i)
            assert stages_completed(row.update(state), count[i]) == sum(p.stages.values())
            assert row.init_openness_fraction == p.init_openness_fraction
            np.testing.assert_array_equal(row.mo_pos_orig, p.mo_pos_orig)
        advanced += sum(any(p.stages.values()) for p in legacy)
    assert advanced
    assert (rows[0].task_type, rows[0].main_name) == (task_type, CASES[task_type][0][0])


def test_a_stage_passed_in_the_warm_up_counts_before_p6s2b_ii_and_not_after(monkeypatch):
    """The warm-up is scored step by step (its first step captures the references); at its end today's rule (frozen
    056dcf5) only recaptured the references, so its passes, holds and PUSH memory carried into the episode."""
    n, rng = 9, np.random.default_rng(7)
    env, step, _ = fake_env("put", n, rng, monkeypatch)
    twin = FrozenTwin(env)
    for _ in range(8):                                                # the warm-up
        step(rng)
        refresh(env)
        score_step(env)
        twin.scorer.update(env._snapshot)
    live, old = env.scorer.groups[0][2], twin.scorer.groups[0][2]
    np.testing.assert_array_equal(live.ladder.done, old.ladder.done)
    assert live.ladder.done.any()
    start_episode(env)
    old.capture_reference(env._snapshot)                              # before: the references only
    assert old.ladder.done.any()
    assert not live.ladder.done.any() and not live.ladder.hold.any() and not live.reference.was_lifted.any()
    assert live.reference.captured.all() and not env._progress_values.any()
    np.testing.assert_array_equal(live.reference.pos0, env._snapshot.main.position)
    np.testing.assert_array_equal(live.reference.pos0, old.reference.pos0)


def test_a_view_answers_for_a_state_other_than_the_current_one(monkeypatch):
    n, rng = 4, np.random.default_rng(3)
    env, step, legacy = fake_env("put", n, rng, monkeypatch)
    step(rng)
    refresh(env)
    score_step(env)
    earlier = list(env.states)
    for p, state in zip(legacy, earlier):
        p.update(state)
    step(rng)
    refresh(env)
    rows = env_rows(env)
    for i, (p, state) in enumerate(zip(legacy, earlier)):
        for stage in ("GRASP", "TOUCH", "REACH", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_INTO"):
            assert rows[i].success_conditions[stage](state) == bool(p.success_conditions[stage](state))


class FrozenTwin:
    """The frozen DroidWaveScorer of 056dcf5 built as ``DroidWaveLogic._bind`` builds the live one, fed the env's
    Snapshot and the same resets, captures and episode starts; ``compare`` asserts progress, done and hold equal the
    live scorer's."""

    def __init__(self, env):
        from realm.environments.env_logic import task_progressions

        specs = env.plan.env_specs
        self.env = env
        self.scorer = frozen_ladders.DroidWaveScorer(
            [spec.task_type for spec in specs], task_progressions(), [t is not None for t in env._target_names],
            gripper_open=env.definition.gripper_open, gripper_closed=env.definition.gripper_closed,
            planned_openness=[spec.init_joint_openness for spec in specs])
        self.steps = 0

    def reset_rows(self, rows):
        for i in rows:
            scorer, local = self.scorer.row(i)
            scorer.reset(None, [local])

    def start(self):
        "The episode's start (:func:`start_episode`) on the frozen scorer: reset, then the references."
        self.scorer.reset()
        self.scorer.capture_reference(self.env._snapshot)

    def compare(self, t):
        self.scorer.observe(self.env._snapshot)
        count = [len(self.env.stage_done(i)) for i in range(self.env.num_envs)]
        np.testing.assert_array_equal(stages_completed(self.scorer.update(self.env._snapshot), count),
                                      stages_completed(self.env._progress_values, count), err_msg=f"step {t}")
        for (_, _, old), (_, _, new) in zip(self.scorer.groups, self.env.scorer.groups):
            np.testing.assert_array_equal(old.ladder.done, new.ladder.done, err_msg=f"step {t}")
            np.testing.assert_array_equal(old.ladder.hold, new.ladder.hold, err_msg=f"step {t}")
            for name in ("pos0", "quat0", "openness0", "captured", "was_lifted"):
                np.testing.assert_array_equal(getattr(old.reference, name), getattr(new.reference, name))
        self.steps += 1


# ------------------------------------------------------------------------------------------------
# every DROID cell of the e2e manifest: the planner's real plans, mixed task types and names included
# ------------------------------------------------------------------------------------------------
def _droid_cells():
    from tests._paths import droid_task_built
    from tests.test_benchmark_e2e import manifest

    cells = {(cell["task"], cell["perturbation"]) for cell in manifest("matrix", ["DROID"], droid_task_built)
             if cell["status"] == "ready"}
    return sorted(cells)


def plan_env(plan, rng, monkeypatch, order=None):
    """DROID's reader bound to ``plan`` over faked data; returns (env, step(rng), legacy ladders per env).

    The contact sensors filter the wave's main objects; ``order``: Newton's column per filter, else PhysX's order."""
    specs, n = plan.env_specs, plan.num_envs
    env = DroidWaveLogic()
    env.timings, env.num_envs, env.ee_control = Timings(), n, False
    env._origins = rng.normal(size=(n, 3)) * 4
    env._progress_values = np.zeros(n)
    env.definition = SimpleNamespace(name="droid", base_height=0.0, gripper_open=GRIPPER_OPEN,
                                     gripper_closed=GRIPPER_CLOSED, finger_points=lambda p, q: np.asarray(p, float),
                                     ee_quat=lambda q: np.asarray(q, float))
    robot = FakeArticulation(body_link_pos_w=np.zeros((n, 4, 3)), body_link_quat_w=np.tile([0., 0, 0, 1], (n, 4, 1)),
                             joint_pos=np.zeros((n, 8)), joint_vel=np.zeros((n, 8)))
    env._joint_vel_limits = np.full((n, 8), 2.0)
    members = {}                                    # object name -> [(env, spec)], one fake asset per name
    for i, spec in enumerate(specs):
        for obj in spec.objects:
            members.setdefault(obj.name, []).append((i, obj))
    assets = {name: FakeArticulation(root_pose_w=np.tile([0., 0, 0, 0, 0, 0, 1], (len(m), 1)),
                                     joint_pos=np.zeros((len(m), 1), np.float32)) for name, m in members.items()}
    prototypes = {name: SimpleNamespace(spec=m[0][1]) for name, m in members.items()}
    handles = [{} for _ in range(n)]
    for name, m in members.items():
        for inst, (i, obj) in enumerate(m):
            handles[i][name] = SimpleNamespace(spec=obj, key=name, inst=inst, has_view=True,
                                               articulated=obj.is_articulated, joint_id=0,
                                               joint_limits=(0.0, 0.3) if obj.is_articulated else None,
                                               origin_offset=None, root_link_offset=None)
    main0, target0 = specs[0].main_object().name, specs[0].target_object()
    main_names = wave_main_names(specs)
    env.handles = SimpleNamespace(robot=robot, objects=assets, env_objects=handles,
                            layout=SimpleNamespace(prototype=lambda key: prototypes[key]),
                            contacts=SimpleNamespace(main_name=main0, main_names=main_names,
                                                     target_name=None if target0 is None else target0.name),
                            finger_link_ids=[1, 2], ee_body_id=3, gripper_joint_id=7, arm_joint_ids=list(range(7)))
    env._contact_columns = contact_columns(main_names, main_names, order)
    env._bind(plan)
    contacts = {}
    env._contact_tensors = lambda: contacts["value"]
    mains = [spec.main_object() for spec in specs]
    targets = [spec.target_object() for spec in specs]

    def step(rng):
        "Objects at their planned places with noise; the main object sometimes on its target or lifted."
        main_world = np.zeros((n, 3))
        for name, m in members.items():
            pose = assets[name].data.root_pose_w.torch
            for inst, (i, obj) in enumerate(m):
                place = np.asarray(obj.position, float)
                if obj is mains[i]:
                    mode = rng.integers(3)
                    if mode == 1 and targets[i] is not None:
                        place = np.asarray(targets[i].position, float) + [0, 0, .05]
                    elif mode == 2:
                        place = place + [0, 0, .1]
                    main_world[i] = place + env._origins[i]
                pose[inst, :3] = place + env._origins[i] + rng.normal(0, .01, 3)
                pose[inst, 3:] = Rotation.from_euler("z", rng.uniform(-3, 3)).as_quat()
                if obj is mains[i]:
                    main_world[i] = pose[inst, :3]
            assets[name].data.joint_pos.torch[:, 0] = rng.uniform(-.02, .32, len(m))
        robot.data.body_link_pos_w.torch[:, 1:3] = main_world[:, None] + rng.normal(0, .03, (n, 2, 3))
        robot.data.joint_pos.torch[:] = rng.uniform(0, GRIPPER_CLOSED, (n, 8))
        touching = rng.random(n) < .7
        contacts["value"] = (np.where(rng.random((n, 2)) < .8, 1.5, 0.0).astype(np.float32) * touching[:, None],
                             (touching * 2.0).astype(np.float32),
                             None if target0 is None else (rng.random(n) < .5).astype(np.float32),
                             rng.random(n) < .1, rng.random(n) < .1)

    legacy = [LegacyTaskProgression(spec.task_type, main.name, None if target is None else target.name,
                                    gripper_open=GRIPPER_OPEN, gripper_closed=GRIPPER_CLOSED,
                                    init_joint_openness=spec.init_joint_openness)
              for spec, main, target in zip(specs, mains, targets)]
    return env, step, legacy


def _compare(env, legacy, t):
    expected = []
    for p, state in zip(legacy, env.states):
        try:
            expected.append(p.update(state))
        except NotImplementedError:               # a ladder the legacy scorer cannot walk either
            expected.append(None)
    for i, (p, state, row) in enumerate(zip(legacy, env.states, env_rows(env))):
        if expected[i] is not None:
            count = len(p.stages)
            assert stages_completed(env._progress_values[i], count) == stages_completed(expected[i], count), (t, i)
        assert row.task_type == p.task_type
        assert list(env.stage_done(i).items()) == list(p.stages.items()), (t, i)
        assert env.grasping(i) == bool(p.check_grasp(state)), (t, i)
        assert row.check_touch(state) == bool(p.check_touch(state)), (t, i)


@pytest.mark.parametrize("task, perturbation", _droid_cells())
@pytest.mark.sweep(*(dict(task=droid_task_cfg(t), perturbation=p) for t, p in COVERING))
def test_every_droid_cell_scores_each_env_as_the_legacy_ladder(task, perturbation, monkeypatch):
    from realm.environments.planner import build_plan

    rng = np.random.default_rng([len(task), len(perturbation)])
    plan = build_plan(task, perturbation, 6, np.random.default_rng(0))
    env, step, legacy = plan_env(plan, rng, monkeypatch)
    twin, rows = FrozenTwin(env), env_rows(env)
    for t in range(12):
        step(rng)
        refresh(env)
        if t == 6:
            for i in (0, 3):
                rows[i].reset()
                legacy[i].reset()
            twin.reset_rows((0, 3))
        try:
            score_step(env)
        except NotImplementedError:
            with pytest.raises(NotImplementedError):
                for p, state in zip(legacy, env.states):
                    p.update(state)
            with pytest.raises(NotImplementedError):
                twin.compare(t)
            return
        twin.compare(t)
        _compare(env, legacy, t)
        if t == 2:                                                   # the warm-up ends: the episode starts
            start_episode(env)
            twin.start()
            start_legacy(legacy, env.states)
    assert twin.steps == 12


#: Robot links the fake robot-main sensor reports.
LINKS = 3


def sensor_forces(env, wave_ids, force, unexplained):
    """What ``DroidReader._contact_tensors`` reads, on fakes: (finger matrices (N, 1, F), robot-main (N, S, F),
    net (N, S), target (N, S, 1) or None). ``force[e, name]``: object ``name``'s force on (finger 0, finger 1,
    link 0, ...) in wave env ``e``; ``wave_ids``: the wave env of each of this env's rows."""
    c = env.handles.contacts
    columns = env._contact_columns or c.main_names
    rows = np.array([[force[e, name] for name in columns] for e in wave_ids])           # (N, F, 2 + S)
    net = np.array([sum(force[e, o.name][2:] for o in env.plan.env_specs[r].objects) + unexplained[e]
                    for r, e in enumerate(wave_ids)])
    target = None if c.target_name is None else np.array([force[e, c.target_name][2:, None] for e in wave_ids])
    return [rows[:, None, :, k] for k in range(2)], rows[:, :, 2:].transpose(0, 2, 1), net, target


def reduce_forces(env, fingers, main, net, target):
    "``DroidReader._contact_tensors``' reduction (realm/environments/env.py) on numpy, without self contacts."
    own = env._own_columns
    finger = np.stack([own_columns(m, own).sum(axis=(1, 2)) for m in fingers], axis=1)
    main_m = own_columns(main, own).sum(axis=2)
    explained = main_m.copy()
    target_m = None if target is None else target.sum(axis=2)
    if target_m is not None:
        explained = explained + target_m
    return (finger, main_m.sum(axis=1), None if target_m is None else target_m.sum(axis=1),
            (net - explained).max(axis=1), np.zeros(len(net), bool))


def mirror(env, wave, rows):
    "Give ``env`` the simulator data of ``wave``'s envs ``rows`` (all of them, or the one ``env`` runs alone)."
    env._origins[:] = wave._origins[rows]
    for field in ("body_link_pos_w", "body_link_quat_w", "joint_pos"):
        getattr(env.handles.robot.data, field).torch[:] = getattr(wave.handles.robot.data, field).torch[rows]
    for name in env.handles.objects:
        insts = [wave.handles.env_objects[i][name].inst for i in rows]
        for field in ("root_pose_w", "joint_pos"):
            getattr(env.handles.objects[name].data, field).torch[:] = getattr(wave.handles.objects[name].data, field).torch[insts]


def _contact_cfgs(simulator, plan):
    "(ContactLayout, cfgs) of the wave from ``contact_sensor_cfgs`` and main cd6df87's filters (env 0's names)."
    from tests.fakes.isaaclab_cfg import Cfg

    simulator("isaaclab.sensors", ContactSensorCfg=Cfg)
    from realm.sim.contacts import contact_sensor_cfgs
    from realm.sim.layout import build_layout, contact_filter_exprs

    layout, spec0 = build_layout(plan), plan.env_specs[0]
    paths, count = (lambda spec: [f"{spec.name}_body"]), (lambda spec: 1)
    target = spec0.target_object()
    contacts, cfgs = contact_sensor_cfgs(layout, SimpleNamespace(finger_links=["left", "right"]),
                                         wave_main_names(plan.env_specs), None if target is None else target.name,
                                         paths, count)
    legacy_main = contact_filter_exprs(layout, spec0.main_object().name, paths, count)
    legacy_target = [] if target is None else contact_filter_exprs(layout, target.name, paths, count)
    by_name = {name: contact_filter_exprs(layout, name, paths, count) for name in contacts.main_names}
    return contacts, cfgs, legacy_main, legacy_target, by_name


@pytest.mark.parametrize("task, perturbation", _droid_cells())
@pytest.mark.sweep(*(dict(task=droid_task_cfg(t), perturbation=p) for t, p in COVERING))
def test_every_droid_cell_reads_each_env_s_forces_as_that_env_run_alone(task, perturbation, simulator, monkeypatch):
    """Sensors filter the wave's main objects; each env's forces, stages and scores equal those of the same env
    run alone (num_envs = 1), with a distinct force per object and env, in PhysX's and a Newton-like column order.
    A wave whose envs share env 0's main reads main's columns exactly as main cd6df87 (SB-NOUN alone mixes mains)."""
    from realm.environments.planner import build_plan
    from realm.environments.waves import one_env_plans

    plan = build_plan(task, perturbation, 6, np.random.default_rng(0))
    n, names = plan.num_envs, wave_main_names(plan.env_specs)
    contacts, cfgs, legacy_main, legacy_target, by_name = _contact_cfgs(simulator, plan)
    assert contacts.main_filters == [expr for name in names for expr in by_name[name]]
    assert contacts.main_filter_names == [name for name in names for _ in by_name[name]]
    assert contacts.main_filters[:len(legacy_main)] == legacy_main and contacts.target_filters == legacy_target
    assert all(cfgs[key].filter_prim_paths_expr == contacts.main_filters
               for key in (*contacts.finger_keys, contacts.robot_main_key))
    if len(names) == 1:
        assert contacts.main_filters == legacy_main
    else:
        assert perturbation == "SB-NOUN"

    rng = np.random.default_rng([len(task), len(perturbation), 7])
    every = sorted({o.name for spec in plan.env_specs for o in spec.objects})
    order = list(range(len(contacts.main_filters)))[::-1]
    (source, step, _), newton = (plan_env(plan, rng, monkeypatch, order=o) for o in (None, order))
    envs = [(source, list(range(n))), (newton[0], list(range(n)))]
    envs += [(plan_env(p, rng, monkeypatch)[0], [i]) for i, p in enumerate(one_env_plans(plan))]
    assert all((env._own_columns is None) == (len(names) == 1) for env, rows in envs if len(rows) == n)
    scored = True
    for t in range(10):
        step(rng)
        force = {(e, name): rng.uniform(.5, 3, 2 + LINKS) * (rng.random(2 + LINKS) < .6)
                 for e in range(n) for name in every}
        unexplained = np.where(rng.random((n, LINKS)) < .2, 1.0, 0.0)
        for env, rows in envs:
            mirror(env, source, rows)
            env._contact_tensors = lambda env=env, rows=rows: reduce_forces(
                env, *sensor_forces(env, rows, force, unexplained))
            refresh(env)
        for env, _rows in envs[:2]:
            for i, (solo, _) in enumerate(envs[2:]):
                state, one = env.states[i], solo.states[0]
                assert list(state.finger_contact_force) == list(one.finger_contact_force), (t, i)
                for key, value in one.finger_contact_force.items():
                    np.testing.assert_array_equal(state.finger_contact_force[key], value)
                assert state.robot_contact_force == one.robot_contact_force, (t, i)
                assert state.robot_env_contact == one.robot_env_contact, (t, i)
                assert env._env_force[i] == solo._env_force[0], (t, i)
                for field in ("finger_force", "main_force", "target_force", "env_contact"):
                    got, want = getattr(env._snapshot, field), getattr(solo._snapshot, field)
                    assert (got is None) == (want is None)
                    if got is not None:
                        np.testing.assert_array_equal(got[i], want[0], err_msg=f"{field} step {t} env {i}")
        try:
            if scored:
                for env, _ in envs:
                    score_step(env)
        except NotImplementedError:              # a ladder neither scorer walks (see the cell sweep above)
            scored = False
        if not scored:
            continue
        if t == 2:
            for env, _ in envs:
                start_episode(env)
        for env, _rows in envs[:2]:
            for i, (solo, _) in enumerate(envs[2:]):
                assert env._progress_values[i] == solo._progress_values[0], (t, i)
                assert list(env.stage_done(i).items()) == list(solo.stage_done(0).items()), (t, i)
                touch = env_rows(env)[i].check_touch(env.states[i])
                assert touch == env_rows(solo)[0].check_touch(solo.states[0]), (t, i)
                assert env.grasping(i) == solo.grasping(0), (t, i)


def test_column_names_follow_each_engine_s_order():
    assert contact_columns(["a"], ["a", "a"]) is None
    assert contact_columns(["a", "b"], ["a", "a", "b"]) == ["a", "a", "b"]
    assert contact_columns(["a", "b"], ["a", "a", "b"], [2, 0, 1]) == ["a", "b", "a"]
    assert contact_columns(["a", "b"], ["a", "b", "b"], [1, -1, 0]) == ["b", "a"]
    force = np.arange(12, dtype=float).reshape(2, 2, 3)
    assert own_columns(force, None) is force
    np.testing.assert_array_equal(own_columns(force, np.array([[1, 0, 1], [0, 1, 0]], np.float32)).sum(axis=2),
                                  [[2, 8], [7, 10]])


def test_sb_vrb_waves_mix_task_types_and_sb_noun_waves_mix_main_names():
    "The two ways a DROID wave is not uniform; the cells above score both per env."
    from realm.environments.planner import build_plan

    types = build_plan(next(t for t, p in _droid_cells() if "put_green" in t), "SB-VRB", 6,
                       np.random.default_rng(0)).env_specs
    assert len({spec.task_type for spec in types}) > 1
    names = build_plan(next(t for t, p in _droid_cells() if "rotate_marker" in t), "SB-NOUN", 6,
                       np.random.default_rng(0)).env_specs
    assert len({spec.main_object().name for spec in names}) > 1


def test_self_collision_mask_excludes_diagonal_and_joint_neighbours():
    from realm.sim.contact_topology import self_mask

    mask = self_mask(["upper", "hand"], ["torso", "upper", "forearm", "hand"],
                     [("torso", "upper"), ("upper", "forearm"), ("forearm", "hand")])
    np.testing.assert_array_equal(mask, [[False, False, False, True], [True, True, False, False]])
