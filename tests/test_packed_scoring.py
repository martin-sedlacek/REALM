"""The shared engine's packed scoring read equals the scalar read it replaced, on every task with real plans.

Until 2026-11 the scalar read was the default and the packed one ran under ``--perf vectorized_scoring``; the
packed read is now the only path. The reference is the scalar read as it stood at main cd6df87, frozen in
``tests/frozen_scalar_scoring.py``.

Each case builds one wave of a task through ``shared_env`` over the recording fakes of
``tests/fakes/task_env.py`` (articulated objects and foam balls added where the task needs them), resets it and
steps it under scripted "physics" (objects, joints, hand links, contact forces and balls moved between steps). The
same wave runs twice, once as shipped and once with the scalar copies patched in. Every step result, every rubric
snapshot, every stage's check and ladder state, and every write to the simulator must agree bit for bit, boxes
included (the packed read computes them with one batched transform, ``realm.geometry.transformed_bounds``).

Since the one scoring ladder (P6s2a) every run also feeds each snapshot to the frozen Rubric of 056dcf5
(``tests/frozen_ladders.py``): its done and hold matrices and every stage's value equal the one ladder's.

Stage types no shipped task uses get synthetic specs (shipped tasks retyped, host only): put_and_close is compared
on scripted states on both sides of each threshold; arrange, pour and turn_faucet, refused before P6s2a, now build
and their reads are compared the same way (their stage values are pinned in tests/test_one_ladder.py).
"""
from __future__ import annotations

import dataclasses
import glob
import sys
from pathlib import Path

import numpy as np
import pytest

from realm.environments.shared_planner import KINDS, STRUCTURAL, build_plan
from realm.environments.capabilities import UnsupportedCell
from realm.environments.shared_reader import MAIN_ARTICULATED_TASK_TYPES
from realm.environments.ladder import stage_lists
from realm.environments.task_specs import list_tasks, load_spec
from realm.environments.twin_transfer import shared_view
from realm.robots.manipulators import ROBOTS
from tests import frozen_ladders
from tests.fakes import task_env as harness
from tests.frozen_scalar_scoring import scalar_belt_drive, scalar_object_aabb, scalar_score_snapshot


@pytest.fixture(autouse=True)
def _pre_package_rules(monkeypatch):
    """The frozen references score with the rules before the scoring package (tests/fakes/pre_package_rules.py); the
    package's rules are pinned in tests/test_scoring_package.py and tests/test_predicate_parity.py."""
    from tests.fakes.pre_package_rules import pre_package_rules

    pre_package_rules(monkeypatch)
from tests.fakes.sim_data import FakeArticulation, FakeSensor, FakeTensor

TASK_ROOT = Path(__file__).resolve().parents[1] / "realm/config/tasks"
TWINS = sorted(path.split("tasks/", 1)[1]
               for path in glob.glob(str(TASK_ROOT / "REALM_DROID10_TWIN/*/default.yaml")))
TASKS = list_tasks() + TWINS
STEPS = 12


def scalar_score_snapshot_with_additions(self):
    """The frozen scalar read plus the fields added to the snapshot since: the hands' finger joint positions
    (``SharedSnapshot.finger_q``, from the same joint snapshot) and the ``rubric.success`` contact sensors
    (``TaskEnv.success_supports``)."""
    snapshot = scalar_score_snapshot(self)
    joints = sys.modules["realm.environments.env"].N(self.art.data.joint_pos)
    return dataclasses.replace(snapshot, finger_q={side: joints[:, ids] for side, ids in self.finger_ids.items()},
                               supports=self.success_supports())


def use_scalar_path(monkeypatch):
    monkeypatch.setattr(sys.modules["realm.sim.object_poses"].ObjectPoses, "object_aabb", scalar_object_aabb)
    monkeypatch.setattr(sys.modules["realm.environments.env"].SharedReader, "score_snapshot",
                        scalar_score_snapshot_with_additions)
    monkeypatch.setattr(sys.modules["realm.sim.shared_physics"].PhysicsEdits, "belt_drive", scalar_belt_drive)


# ---- the scene: the harness's, plus articulated objects and foam balls where the task needs them ----

def articulation(spec):
    "``(name, articulated)`` of the object the rubric reads joints of, or None."
    stages = stage_lists()[spec["task_type"]]
    hinge, toggle = any("JOINT" in stage for stage in stages), "TOGGLED_ON" in stages
    if not (hinge or toggle):
        return None
    role = (spec.get("rubric") or {}).get(
        "articulated", "main" if spec["task_type"] in MAIN_ARTICULATED_TASK_TYPES else "target")
    name = next(o["name"] for o in spec["objects"] if o["role"] == role)
    articulated = dict(joints={"hinge": {"type": "revolute"}, "button": {"type": "prismatic"}}, links={},
                       root_quat=(0.5, 0.5, 0.5, 0.5))
    if hinge:
        articulated["openable"] = dict(joint="hinge", closed=0.0, open=90.0)
    if toggle:
        articulated["toggle"] = dict(joint="button", on_below=0.01)
    return name, articulated


def extend_harness(monkeypatch, spec):
    from realm.sim.shared_physics import foam_ball_count

    art = articulation(spec)
    objects, asset, scene_parts = harness.native_object, harness._object_asset, harness._scene_parts

    def make(build):
        def built(name, object_spec):
            obj = build(name, object_spec)
            if art and name == art[0]:
                obj = dataclasses.replace(obj, kind="articulation", articulated=art[1])
            return obj
        return built

    def object_asset(obj, num_envs, rng):
        base = asset(obj, num_envs, rng)
        if not obj.is_articulation:
            return base
        fields = {name: np.asarray(value.torch) for name, value in vars(base.data).items()}
        joints = {name: np.ones((num_envs, 2)) for name in ("joint_stiffness", "joint_damping", "joint_friction_coeff",
                                                            "joint_effort_limits", "joint_vel_limits")}
        return FakeArticulation(joint_names=["hinge", "button"], joint_pos=np.zeros((num_envs, 2)),
                                default_joint_pos=np.zeros((num_envs, 2)), **joints, **fields)

    def with_balls(journal, rng):
        build = scene_parts(journal, rng)

        def parts(env):
            built = build(env)
            for i in range(foam_ball_count(env.spec)):
                built.objects[f"pour_particle_{i}"] = FakeArticulation(
                    root_pos_w=np.zeros((env.num_envs, 3)), default_root_pose=np.zeros((env.num_envs, 7)))
            return built
        return parts

    torch = sys.modules["torch"]                     # what min_link_mass and the foam balls' reset add
    monkeypatch.setattr(torch, "float32", np.float32, raising=False)
    monkeypatch.setattr(torch, "clamp", lambda x, min=None, max=None: np.clip(np.asarray(x), min, max).view(FakeTensor),
                        raising=False)
    monkeypatch.setattr(torch, "zeros", lambda *shape, device=None, dtype=None: np.zeros(
        shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape, dtype=dtype).view(FakeTensor))
    monkeypatch.setattr(harness, "native_object", make(objects))
    twin_object = harness.twin_object

    def boxed_twin(name, object_spec):
        "A twin whose catalogue object records no box (a distractor) gets the harness's stand-in box."
        fields = object_spec["asset"]["object"]
        if fields.get("bounding_box") is None:
            object_spec = dict(object_spec, asset=dict(object_spec["asset"],
                                                       object=dict(fields, bounding_box=[0.05, 0.05, 0.05])))
        return twin_object(name, object_spec)

    monkeypatch.setattr(harness, "twin_object", make(boxed_twin))
    monkeypatch.setattr(harness, "_object_asset", object_asset)
    monkeypatch.setattr(harness, "_scene_parts", with_balls)


def unit_quaternions(rng, n, spread):
    "(n, 4) xyzw quaternions: identity tilted by up to ``spread`` per component, or uniform when spread is None."
    q = rng.normal(size=(n, 4)) if spread is None else np.c_[rng.uniform(-spread, spread, (n, 3)), np.ones(n)]
    return q / np.linalg.norm(q, axis=1)[:, None]


def move(scene, env, rng):
    "Scripted physics between steps: objects near each other and the hands, joints, contacts and balls."
    n = env.num_envs
    centre = np.array([0.4, 0.0, 0.8])
    for name, info in env.objects.items():
        data = scene[info.key].data
        pos = centre + rng.uniform(-0.06, 0.06, (n, 3))
        quat = unit_quaternions(rng, n, None if rng.random() < 0.3 else 0.2)
        data.root_pose_w.torch[:] = np.c_[pos, quat]
        data.root_pos_w.torch[:] = pos
        data.root_quat_w.torch[:] = quat
        if info.is_articulation:
            data.joint_pos.torch[:] = np.c_[rng.uniform(0, 1.6, n), rng.uniform(0, 0.02, n)]
    robot = scene["robot"].data
    robot.body_pos_w.torch[:] = centre + rng.uniform(-0.08, 0.08, robot.body_pos_w.torch.shape)
    robot.joint_pos.torch[:] = rng.normal(0, 0.3, robot.joint_pos.torch.shape)
    for key in scene.keys():
        asset = scene[key]
        if isinstance(asset, FakeSensor):
            force = asset._data.normal_force_matrix_w.torch
            force[:] = rng.normal(0, 2, force.shape) * (rng.random(force.shape[:-1]) < 0.5)[..., None]
        elif key.startswith("pour_particle_"):
            asset.data.root_pos_w.torch[:] = centre + rng.uniform(-0.08, 0.08, (n, 3))


# ---- one run and its record ----

def snapshot_record(rubric, snapshot):
    "Every value the rubric read this step, the lazily read poses and boxes included."
    out = {field.name: getattr(snapshot, field.name) for field in dataclasses.fields(snapshot)
           if field.name not in ("poses", "boxes", "contact", "fingers")}
    out.update({f"contact/{k}": v for k, v in snapshot.contact.items()})
    out.update({f"fingers/{side}/{k}": v for side, rows in snapshot.fingers.items() for k, v in enumerate(rows)})
    out.update({f"poses/{name}": snapshot.poses[name] for name in snapshot.poses})
    out.update({f"boxes/{name}": snapshot.boxes[name] for name in snapshot.boxes})
    out.update(done=rubric.done.copy(), hold=rubric.one.ladder.hold.copy())
    out.update({f"check/{stage}": np.asarray(rubric.one.value(stage)).copy() for stage in rubric.stages})
    return out


#: The types the frozen Rubric refused ("no executable rubric"): the stages P6s2a defined.
REFUSED_BEFORE = ("arrange", "pour", "turn_faucet", "yubi_eval")  # YUBI_EVAL: defined since


def shadow_with_the_frozen_rubric(monkeypatch, module):
    """Every wave's rubric gets a frozen twin (built from the same facts) reset and updated with the same
    snapshots; returns ``{id(scorer): frozen}`` (None where the frozen Rubric refused the type, or where the task
    declares its own ``rubric.success``, which the frozen Rubric does not know: tests/test_task_success.py)."""
    from realm.environments.ladder import WaveScorer

    twins, scorer_for, reset = {}, module.scorer_for, WaveScorer.reset

    def built(handles):
        rubric = scorer_for(handles)
        if rubric.one.task_success is not None:
            twins[id(rubric)] = None
            return rubric
        try:
            twins[id(rubric)] = frozen_ladders.Rubric(handles.wave.spec, rubric.facts.robot, rubric.facts.objects)
        except ValueError:                                       # arrange / pour / turn_faucet: refused before
            twins[id(rubric)] = None
        return rubric

    def reset_both(self, reference=None, clear=True):
        reset(self, reference, clear)
        if twins.get(id(self)) is not None and reference is not None:
            twins[id(self)].reset(reference)

    monkeypatch.setattr(module, "scorer_for", built)
    monkeypatch.setattr(WaveScorer, "reset", reset_both)
    return twins


def assert_frozen_equal(twin, rubric, snapshot):
    "The frozen Rubric on the same snapshot: done, hold and every stage value equal the one ladder's."
    np.testing.assert_array_equal(twin.update(snapshot), rubric.done)
    np.testing.assert_array_equal(twin.hold, rubric.one.ladder.hold)
    for stage in rubric.stages:
        np.testing.assert_array_equal(twin._check_batch(stage), rubric.one.value(stage), err_msg=stage)
    for name in ("grasped", "placed", "placed_fraction"):
        np.testing.assert_array_equal(getattr(twin, name)(), getattr(rubric, name)(), err_msg=name)


def run(monkeypatch, module, journal, task, kind, family, run_ids, robot, mover):
    from realm.environments.ladder import WaveScorer

    twins = shadow_with_the_frozen_rubric(monkeypatch, module)
    env, scene = harness.build(monkeypatch, module, journal, task, robot=robot, family=family, run_ids=run_ids,
                               perturbation=kind)
    records = []
    update = WaveScorer.update

    def recorded(self, snapshot):
        stages = update(self, snapshot)
        records.append(snapshot_record(self, snapshot))
        if twins.get(id(self)) is not None:
            assert_frozen_equal(twins[id(self)], self, snapshot)
        return stages

    monkeypatch.setattr(WaveScorer, "update", recorded)
    rng = np.random.default_rng(7)
    steps = [env.reset()]
    for k in range(STEPS):
        mover(scene, env, rng)
        result = env.step(harness.actions(env, value=0.5 + 0.03 * k), render=k % 3 == 2, passes=1)
        steps.append(result._asdict())
    writes = {key: {f"{i}:{name}": dict(kwargs, args=list(args)) for i, (name, args, kwargs) in enumerate(scene[key].calls)}
              for key in scene.keys()}
    monkeypatch.setattr(WaveScorer, "update", update)
    assert (twins[id(env.scorer)] is None) == (env.scorer.one.rules.task_type in REFUSED_BEFORE
                                                  or env.scorer.one.task_success is not None)    # not vacuous
    return steps, records, writes


def flatten(value, prefix=""):
    "Nested dicts / tuples / lists of arrays -> {path: array}."
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flatten(item, f"{prefix}/{key}").items()}
    if isinstance(value, (tuple, list)) and value and not np.isscalar(value[0]):
        return {k: v for i, item in enumerate(value) for k, v in flatten(item, f"{prefix}/{i}").items()}
    return {prefix: value}


def assert_same(packed, scalar, where):
    a, b = flatten(packed), flatten(scalar)
    assert a.keys() == b.keys(), where
    for key in a:
        x, y = a[key], b[key]
        if x is None or y is None or isinstance(x, (str, int, float, bool)):
            assert x == y, (where, key)
            continue
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=f"{where} {key}")


#: The perturbations of the per-type sweep: all but V-AUG, which changes only images (and needs cv2).
SWEPT_KINDS = tuple(kind for kind in KINDS if kind not in ("Default", "V-AUG"))
#: The twin the per-type sweep perturbs (the drawer twins are parked).
TWIN = "REALM_DROID10_TWIN/pick_spoon/default.yaml"


def cells():
    "One case per task with the Default plan, plus every planned perturbation of one task per task type."
    out, first = [], {"twin": TWIN}
    for task in TASKS:
        out.append((task, "Default"))
        first.setdefault("twin" if task in TWINS else load_spec(task)["task_type"], task)
    for task in first.values():
        out += [(task, kind) for kind in SWEPT_KINDS]
    return out


CELLS = cells()
#: make test-fast: the Default plan of one task per task type.
FAST = [dict(task=task, kind="Default") for task in dict.fromkeys(task for task, kind in CELLS if kind != "Default")]


def test_the_sweep_covers_every_task_and_task_type():
    types = {load_spec(task)["task_type"] for task in list_tasks()}
    assert len(TASKS) == 97 and len(TWINS) == 10 and len(types) == 23  # + YUBI_REAL2SIM's 7 tasks, yubi_eval, the four ABC scenes
    assert len(CELLS) == 97 + 24 * len(SWEPT_KINDS) == 97 + 24 * 15 and len(FAST) == 24


def compare(monkeypatch, task, kind, robot="G1D", run_ids=None, mover=move):
    "Run ``task`` packed and scalar and assert they agree; returns the packed run's (steps, records, writes)."
    twin = task in TWINS
    family = "newton" if twin else "physx"
    if run_ids is None:
        run_ids = (0,) if twin or kind in STRUCTURAL or kind == "V-BG" else (0, 1)   # one env per wave there
    try:
        plan = shared_view(build_plan(task, ROBOTS[robot](), np.random.default_rng(0), list(run_ids), kind, "studio"),
                           ROBOTS[robot]())
    except (UnsupportedCell, NotImplementedError) as refusal:
        pytest.skip(f"{task} {kind}: not a planned cell ({refusal})")
    module, journal = harness.load(monkeypatch)
    extend_harness(monkeypatch, load_spec(plan["task"]))
    packed = run(monkeypatch, module, journal, task, kind, family, run_ids, robot, mover)
    use_scalar_path(monkeypatch)
    scalar = run(monkeypatch, module, journal, task, kind, family, run_ids, robot, mover)
    assert len(packed[1]) == len(scalar[1]) == STEPS
    for k, (a, b) in enumerate(zip(packed[0], scalar[0])):
        assert_same(a, b, f"{task} {kind} step {k}")
    for k, (a, b) in enumerate(zip(packed[1], scalar[1])):
        assert_same(a, b, f"{task} {kind} snapshot {k + 1}")
    assert_same(packed[2], scalar[2], f"{task} {kind} simulator writes")
    return packed


@pytest.mark.sweep(*FAST)
@pytest.mark.parametrize("task, kind", CELLS)
def test_packed_scoring_equals_the_scalar_reference(monkeypatch, task, kind):
    compare(monkeypatch, task, kind)


def test_the_push_twin_scores_as_the_scalar_reference_on_yam(monkeypatch):
    "The articulated twin (a toggle on Newton): G1D's cameras do not see the switch, so its cell is refused; YAM's do."
    compare(monkeypatch, "REALM_DROID10_TWIN/push_switch/default.yaml", "Default", robot="YAM_crank_bimanual_aligned_pd_control")


# ---- stage types no shipped task uses: synthetic specs, host only ----

#: A stage type no shipped task has and the shipped task its synthetic spec starts from.
SYNTHETIC = {
    "put_and_close": "G1_B/cork_in_cabinet",
    "arrange": "G1D_DATA/sort_cubes_cylinders",
    "pour": "G1_ST/pour_into_goblet",
    "turn_faucet": "G1_B/open_cabinet",
}
#: Shipped tasks of the types defined since the one ladder (REFUSED_BEFORE beyond P6s2a's).
SHIPPED_SINCE = {"yubi_eval": "YUBI_REAL2SIM/cup_on_plate"}


def synthetic_spec(task_type):
    "The shipped task retyped; turn_faucet's articulation is its main object (open_cabinet has no target)."
    if task_type in SHIPPED_SINCE:  # a type defined since ships its own task: no retyping
        return load_spec(SHIPPED_SINCE[task_type])
    spec = load_spec(SYNTHETIC[task_type])
    rubric = dict(spec.get("rubric") or {}, **({"articulated": "main"} if task_type == "turn_faucet" else {}))
    return dict(spec, task_type=task_type, name=f"synthetic_{task_type}", rubric=rubric)


def threshold_mover(main, target, eps=1e-4):
    """Scripted states on both sides of each put_and_close threshold, three envs: env 0 and env 1 swap sides of the
    joint threshold every step, env 1 sits just inside / outside REACH_DISTANCE and MOVE_CLOSE_DISTANCE, env 2 fails
    every stage (far, untouched, unmoved, open). Env 0 holds the cork on even steps and lets go on odd ones."""
    from realm.config.shared import CLOSE_JOINT_LARGE, MOVE_CLOSE_DISTANCE, REACH_DISTANCE

    step = [0]

    def mover(scene, env, rng):
        k, step[0] = step[0], step[0] + 1
        side = eps if k % 2 else -eps
        pos0 = np.asarray(env.scorer.one.reference.pos0, float)
        centre = np.array([0.4, 0.3, pos0[0, 2] + 0.02])            # the cabinet: 0.3 m from the cork's start
        box = env.object_aabb(target, (np.tile(centre, (3, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))))[0]
        cork = np.stack([centre, box[1] + [MOVE_CLOSE_DISTANCE + side, 0.0, 0.0], pos0[2]])
        identity = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
        for name, pos in ((main, cork), (target, np.tile(centre, (3, 1)))):
            data = scene[env.objects[name].key].data
            data.root_pose_w.torch[:] = np.c_[pos, identity]
            data.root_pos_w.torch[:] = pos
            data.root_quat_w.torch[:] = identity
        for name, info in env.objects.items():
            if name not in (main, target):
                data = scene[info.key].data
                data.root_pose_w.torch[:, :3] = data.root_pos_w.torch[:] = [2.0, 2.0, 0.8]
        hands = scene["robot"].data.body_pos_w.torch
        offsets = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, REACH_DISTANCE + side], [1.0, 1.0, 1.0]])
        hands[:] = (cork + offsets)[:, None, :]
        held = np.array([k % 2 == 0, True, False])
        for side_links in env.hand_links.values():
            for link in side_links:
                force = scene[f"contact_{link}"]._data.normal_force_matrix_w.torch
                force[:] = 0.0
                force[held, 0, env.contact_cols[main][0], 2] = 1.0
        q = np.radians(90 * np.array([CLOSE_JOINT_LARGE + side, CLOSE_JOINT_LARGE - side, 1.0]))
        scene[env.objects[target].key].data.joint_pos.torch[:, 0] = q
    return mover


def test_put_and_close_scores_as_the_scalar_reference_on_both_sides_of_each_threshold(monkeypatch):
    "No shipped task is put_and_close; a synthetic one (cork_in_cabinet retyped), every stage checked each step."
    spec = synthetic_spec("put_and_close")
    main = next(o["name"] for o in spec["objects"] if o["role"] == "main")
    target = next(o["name"] for o in spec["objects"] if o["role"] == "target")
    steps, records, _ = compare(monkeypatch, spec, "Default", run_ids=(0, 1, 2), mover=threshold_mover(main, target))
    for stage in stage_lists()["put_and_close"]:
        seen = np.stack([record[f"check/{stage}"] for record in records])     # (steps, envs)
        assert seen.any() and not seen.all(), stage                            # both sides of the threshold
        assert not seen[:, 2].any(), stage                                     # env 2 fails throughout


def test_every_stage_type_of_the_ladder_file_has_a_case():
    shipped = {load_spec(task)["task_type"] for task in list_tasks()}
    assert shipped | set(SYNTHETIC) == set(stage_lists()) and not shipped & set(SYNTHETIC)
    assert len(SYNTHETIC) == 4


@pytest.mark.parametrize("task_type", REFUSED_BEFORE)
def test_stage_types_refused_before_the_one_ladder_now_build_and_read_as_the_scalar_reference(monkeypatch, task_type):
    """ARRANGED, POUR and MOVE_JOINT_* had no check before P6s2a and a wave of such a type was refused at
    construction; the one ladder scores them, so the wave builds and its packed read equals the scalar one."""
    spec = synthetic_spec(task_type)
    steps, records, _ = compare(monkeypatch, spec, "Default", run_ids=(0, 1))
    assert len(records) == STEPS and records[-1]["done"].shape == (2, len(stage_lists()[task_type]))

