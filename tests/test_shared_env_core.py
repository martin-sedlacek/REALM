"""The shared engine's host-side pieces (realm/sim/shared_*.py): settings, the plan reader, the scene decisions,
the scene objects, the scoring snapshot and the camera post-processing, on plain inputs and fakes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.config.engine import NEWTON_SUBSTEPS, SharedEngineSettings
from realm.environments.shared_planner import build_plan
from realm.environments.task_specs import load_spec
from realm.robots.manipulators import ROBOTS
from realm.sim import launcher
from realm.sim import shared_backend as backend


def _plan(task="G1/put_fruit_on_plate", kind="Default", run_ids=(0, 1), robot="G1D"):
    return build_plan(load_spec(task), ROBOTS[robot](knobs=BimanualKnobs()), np.random.default_rng(3), list(run_ids),
                      kind)


def test_newton_substeps_come_from_the_settings(monkeypatch):
    import realm.sim.presets as presets

    seen = []
    monkeypatch.setattr(presets, "newton_mjwarp_cfg", lambda *a, **kw: seen.append(kw["num_substeps"]))
    newton = backend.resolve("newton")
    monkeypatch.delenv("BIMAN_NEWTON_SUBSTEPS", raising=False)
    backend.physics_cfg(newton, SimpleNamespace(), 1, physics_hz=120)
    backend.physics_cfg(newton, SimpleNamespace(), 1, 6, physics_hz=120)
    monkeypatch.setenv("BIMAN_NEWTON_SUBSTEPS", "9")              # no settings passed: the environment's
    backend.physics_cfg(newton, SimpleNamespace(), 1, physics_hz=120)
    backend.physics_cfg(newton, SimpleNamespace(), 1, 6, physics_hz=120, settings=None)
    backend.physics_cfg(newton, SimpleNamespace(), 1, 6, physics_hz=120, settings=SharedEngineSettings(newton_substeps=8))
    backend.physics_cfg(newton, SimpleNamespace(), 1, physics_hz=None, settings=SharedEngineSettings(newton_substeps=1))
    backend.physics_cfg(newton, SimpleNamespace(), 1, 6, physics_hz=120, settings=SharedEngineSettings())
    assert seen == [NEWTON_SUBSTEPS, 6, 9, 9, 8, 1, 6]


def test_launcher_settings_before_launch_are_the_environments(monkeypatch):
    monkeypatch.setattr(launcher, "_SETTINGS", None)
    monkeypatch.setenv("BIMAN_GROUND", "shared")
    assert launcher.active_settings() == SharedEngineSettings(shared_ground=True)
    fixed = SharedEngineSettings(newton_substeps=2)
    monkeypatch.setattr(launcher, "_SETTINGS", fixed)
    assert launcher.active_settings() is fixed


def _legacy_shared_chain(img, outside, photometry, look_gain, augs, augment_frames):
    "TaskEnv.images at 0f62d46, one camera (crop and host transfer done)."
    if outside is not None:  # black outside a fisheye's image circle
        img = np.where(outside[..., None], np.uint8(0), img)
    if photometry is not None:  # the module's falloff and auto-exposure
        img = photometry(img)
    raw = img
    if look_gain is not None:  # per-channel exposure / white balance
        img = np.clip(img.astype(np.float32) * np.asarray(look_gain, np.float32), 0, 255)
    if augs is not None:
        img = augment_frames(img, augs)
    return img.astype(np.uint8, copy=False), raw


def _legacy_droid_chain(images, outside, photometry, augs, augment_frames):
    "RealmEnv._render at 0f62d46, one camera (host transfer done)."
    if images.dtype != np.uint8:
        images = np.clip(images * (255.0 if images.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    images = np.ascontiguousarray(images)
    if outside is not None:  # black outside the wrist fisheye's image circle
        images[:, outside] = 0
    if photometry is not None:  # the module's falloff and auto-exposure
        images = photometry(images)
    raw = images
    return augment_frames(images, augs), raw


@pytest.fixture
def augmenting(monkeypatch):
    "V-AUG's blur / sharpen replaced by a deterministic per-pixel map (cv2 is not a host dependency)."
    from realm.environments.perturbations import v_aug

    monkeypatch.setattr(v_aug, "augment_image", lambda image, sigma, alpha: np.clip(
        np.asarray(image, np.float32)[..., :3] * alpha + sigma, 0, 255).astype(np.uint8))
    return v_aug.augment_frames


def _yubi_post():
    "The YUBI wrist fisheye's image-circle mask and photometry at its 640 x 480 frame."
    from realm.robots.grippers import GRIPPERS
    from realm.sim.camera_rules import fisheye_post

    gripper = GRIPPERS["yubi"]
    lens = gripper.lens
    return fisheye_post(640, 480, lens["cx"], lens["cy"], lens["ftheta"], gripper.circle_fov,
                        gripper.parameters["camera"]["photometry"])


@pytest.mark.parametrize("fisheye", [False, True])
@pytest.mark.parametrize("gain", [None, (1.1, 0.95, 0.9)])
@pytest.mark.parametrize("aug", [False, True])
def test_post_process_equals_the_shared_chain(fisheye, gain, aug, augmenting):
    from realm.sim.image_post import post_process

    frames = np.random.default_rng(1).integers(0, 256, (2, 480, 640, 3), dtype=np.uint8)
    keep = frames.copy()
    outside, photometry = _yubi_post() if fisheye else (None, None)
    augs = [{"sigma": 2.0, "alpha": 0.8}, {"sigma": -1.0, "alpha": 1.2}] if aug else None
    delivered, raw = post_process(frames, outside, photometry, gain, augs or ())
    want, want_raw = _legacy_shared_chain(frames, outside, photometry, gain, augs, augmenting)
    np.testing.assert_array_equal(delivered, want)
    np.testing.assert_array_equal(raw, want_raw)
    assert delivered.dtype == np.uint8
    np.testing.assert_array_equal(frames, keep)


@pytest.mark.parametrize("fisheye", [False, True])
@pytest.mark.parametrize("dtype", ["uint8", "unit_float", "byte_float"])
@pytest.mark.parametrize("aug", [False, True])
def test_post_process_equals_the_droid_chain(fisheye, dtype, aug, augmenting):
    from realm.sim.image_post import post_process, to_uint8

    rng = np.random.default_rng(2)
    frames = {"uint8": rng.integers(0, 256, (2, 480, 640, 3), dtype=np.uint8),
              "unit_float": rng.random((2, 480, 640, 3), dtype=np.float32),
              "byte_float": rng.random((2, 480, 640, 3), dtype=np.float32) * 300}[dtype]
    outside, photometry = _yubi_post() if fisheye else (None, None)
    augs = [{"sigma": 1.5, "alpha": 0.9}, None] if aug else [None, None]
    delivered, raw = post_process(to_uint8(frames), outside, photometry, None, augs)
    want, want_raw = _legacy_droid_chain(frames.copy(), outside, photometry, augs, augmenting)
    np.testing.assert_array_equal(delivered, want)
    np.testing.assert_array_equal(raw, want_raw)


def _all_shared_tasks():
    from realm.environments.task_specs import SHARED_SUITES, TASKS

    return sorted(str(p.relative_to(TASKS).with_suffix("")) for suite in SHARED_SUITES for p in (TASKS / suite).rglob("*.yaml"))


@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_table_heights_equal_the_constructor_rule_for_every_task(robot):
    from realm.sim import step_rules as d

    profile = ROBOTS[robot](knobs=BimanualKnobs())
    T = profile.torso_in_base()
    scenes = [load_spec(task).get("scene") or {} for task in _all_shared_tasks()]
    for scene in scenes + [{"floor_z": -0.4, "table_z_in_torso": 0.1}]:
        for knob in (None, 0.05):
            got = d.table_heights(T, knob, scene, profile.table_z_in_torso(), profile.floor_z)
            # TaskEnv.__init__ at 0f62d46 (getattr(robot, "floor_z", ...) before Manipulator declared it)
            table_z_in_torso = float(knob if knob is not None else scene.get("table_z_in_torso",
                                                                             profile.table_z_in_torso()))
            table_top_z = float(T[2, 3]) + table_z_in_torso
            floor = getattr(profile, "floor_z", None)
            floor_z = float(scene.get("floor_z", table_top_z - d.DEFAULT_TABLE_HEIGHT if floor is None else floor))
            assert got == (table_z_in_torso, table_top_z, floor_z), (robot, scene)


def test_device_ground_and_labels():
    from realm.sim import step_rules as d

    assert d.simulation_device("cuda:0", "physx", {"r_in": 0.02}) == "cpu"
    assert d.simulation_device("cuda:0", "newton", {"r_in": 0.02}) == "cuda:0"
    assert d.simulation_device("cuda:1", "physx", None) == "cuda:1"
    assert d.ground_per_env("newton", False) and not d.ground_per_env("newton", True)
    assert not d.ground_per_env("physx", False) and not d.ground_per_env("physx", True)
    labels = d.segmentation_labels(2, {"apple": "obj_apple", "plate": "obj_plate"}, 1)
    assert list(labels.items()) == [
        ("/World/envs/env_0/obj_apple", "apple"), ("/World/envs/env_1/obj_apple", "apple"),
        ("/World/envs/env_0/obj_plate", "plate"), ("/World/envs/env_1/obj_plate", "plate"),
        ("/World/envs/env_0/Robot", "robot"), ("/World/envs/env_1/Robot", "robot"),
        ("/World/envs/env_0/pour_particle_0", "pills"), ("/World/envs/env_1/pour_particle_0", "pills")]


@pytest.mark.parametrize("kind, background", [("Default", "studio"), ("Default", "room:office"), ("V-BG", "studio"),
                                              ("V-BG", "room:warehouse"), ("V-BG", "hdri:studio")])
def test_wave_rooms_and_spacing_equal_the_constructor_rule(kind, background):
    from realm.sim.rooms import (DEFAULT_ROOM, ROOMS, room_extent, room_spacing, rooms_for_plan,
                                 wave_background)

    plan = dict(perturbation=kind, episodes=[dict(room="hospital")])
    for spacing in (2.0, 8.0, 200.0):
        legacy_background = background                              # TaskEnv.__init__ at 0f62d46
        if kind == "V-BG" and not legacy_background.startswith("room:"):
            legacy_background = "room:" + DEFAULT_ROOM
        names = rooms_for_plan(plan, legacy_background)
        legacy = spacing
        if names:
            legacy = max(spacing, max(room_extent(r) for r in (ROOMS if kind == "V-BG" else names)) + 2.0)
        assert wave_background(kind, background) == legacy_background
        assert room_spacing(spacing, kind, rooms_for_plan(plan, wave_background(kind, background))) == legacy


def test_scene_object_carries_every_info_key_and_reads_like_the_dict():
    from realm.sim.scene_object import SceneObject

    spec = dict(name="drawer", role="target", bounding_box=[.4, .3, .2])
    articulated = dict(joints={"slide": dict(type="prismatic")}, links={"base": "base"}, root_quat=(1, 0, 0, 0))
    info = dict(half_extents=[.2, .15, .1], centre_offset=(0.0, 0.0, 0.0), kind="articulation", placeholder=False,
                asset_key="usd:drawer.usd", native_extent=[.4, .3, .2], articulated=articulated, scale=(1.0, 1.0, 1.0))
    obj = SceneObject.from_info("drawer", spec, "obj_drawer", False, info)
    legacy = dict(spec=spec, key="obj_drawer", fixed=False, **info)
    for key, value in legacy.items():
        assert obj[key] == value and obj.get(key) == value and key in obj, key
    assert obj.is_articulation and obj.role == "target" and obj.twin is None
    assert "vessel" not in obj and obj.get("vessel") is None and obj.get("droid_object", 7) == 7
    with pytest.raises(KeyError):
        obj["droid_body_paths"]
    moved = obj.with_centre_offset((0.1, 0.0, 0.0))
    assert moved.centre_offset == (0.1, 0.0, 0.0) and obj.centre_offset == (0.0, 0.0, 0.0)

    twin_info = dict(kind="simready", half_extents=[.05, .05, .1], centre_offset=[0, 0, .01], native_extent=[.1, .1, .2],
                     placeholder=False, droid_body_paths=["", "body"], droid_object="ObjectSpec",
                     droid_body_offset=((0, 0, 0), (0, 0, 0, 1)), droid_initial_pose=[0, 0, 0, 0, 0, 0, 1])
    twin = SceneObject.from_info("mug", dict(name="mug", role="main"), "obj_mug", True, twin_info)
    assert twin.twin.spec == "ObjectSpec" and twin.twin.body_paths == ("", "body") and twin.fixed
    assert twin["droid_initial_pose"] == [0, 0, 0, 0, 0, 0, 1] and "droid_object" in twin


SNAPSHOT_TASKS = ("G1/put_fruit_on_plate", "G1_B/hang_mug_on_tree", "G1D_DATA/sort_cubes_cylinders",
                  "G1_B/stack_cup_on_two", "REALM_DROID10_TWIN/pick_spoon/default.yaml")


def _snapshots(monkeypatch, task):
    "The snapshots a shared env hands its rubric over two steps, with the env and its scene."
    from realm.environments.ladder import WaveScorer
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    family = "newton" if "TWIN" in task else "physx"
    run_ids = (0,) if "TWIN" in task else (0, 1)
    env, scene = harness.build(monkeypatch, module, journal, task, family=family, run_ids=run_ids)
    seen = []
    update = WaveScorer.update
    monkeypatch.setattr(WaveScorer, "update",
                        lambda self, snapshot: seen.append((self, snapshot)) or update(self, snapshot))
    env.reset()
    for _ in range(2):
        env.step(harness.actions(env), render=False, passes=1)
    return env, scene, seen


def _pose(scene, key):
    "An object's world pose from its fake data: position and wxyz quaternion."
    data = scene[key].data
    return np.asarray(data.root_pos_w.torch), np.asarray(data.root_quat_w.torch)[:, [3, 0, 1, 2]]


@pytest.mark.parametrize("task", SNAPSHOT_TASKS)
def test_the_rubric_reads_the_scene_the_env_holds(monkeypatch, task):
    "Each step's snapshot carries the poses, contacts and fingertips the simulator holds, read once."
    from realm.config.shared import CONTACT_FORCE_EPS
    from realm.environments import predicates as P
    from realm.sim.step_rules import hand_pad_links

    env, scene, seen = _snapshots(monkeypatch, task)
    assert [snapshot.t for _, snapshot in seen] == [1, 2]
    rubric, snapshot = seen[-1][0].facts, seen[-1][1]
    key = {name: obj.key for name, obj in env.objects.items()}
    for got, name in ((snapshot.main_pose, rubric.main), (snapshot.target_pose, rubric.target)):
        assert (got is None) == (name is None)
        if name:
            np.testing.assert_allclose(got[0], _pose(scene, key[name])[0])
            np.testing.assert_allclose(got[1], _pose(scene, key[name])[1])
    for got, name, reads in ((snapshot.main_box, rubric.main, rubric.reads_main_box),
                             (snapshot.target_box, rubric.target, rubric.reads_target_box)):
        assert (got is None) == (not reads)
        if reads:
            box = env.object_aabb(name, _pose(scene, key[name]))
            np.testing.assert_allclose(got, box, atol=1e-12)
    links = [link for side in env.robot.hand_links.values() for link in side]
    assert list(snapshot.contact) == links
    for link in links:
        force = np.linalg.norm(np.asarray(scene[f"contact_{link}"].data.normal_force_matrix_w.torch)[:, 0], axis=-1)
        np.testing.assert_array_equal(snapshot.contact[link], P.contact(force, CONTACT_FORCE_EPS))
    if "contact_main" in scene.keys():
        force = np.linalg.norm(np.asarray(scene["contact_main"].data.normal_force_matrix_w.torch)[:, 0], axis=-1)
        np.testing.assert_array_equal(snapshot.main_contact, P.contact(force, CONTACT_FORCE_EPS))
    else:
        assert snapshot.main_contact is None
    robot = scene["robot"]
    body_pos = np.asarray(robot.data.body_pos_w.torch)
    pads = [robot.body_names.index(link) for link in hand_pad_links(env.robot.hand_links)]
    assert list(snapshot.fingers) == list(env.robot.hand_links)
    fingertips = [finger for side in snapshot.fingers.values() for finger in side]
    assert len(fingertips) == len(pads)
    for got, column in zip(fingertips, pads):
        np.testing.assert_array_equal(got, body_pos[:, column])
    assert sorted(snapshot.poses or {}) == sorted(rubric.extra_poses or {})
    for name, (position, quat) in (snapshot.poses or {}).items():
        np.testing.assert_allclose(position, _pose(scene, key[name])[0])
        np.testing.assert_allclose(quat, _pose(scene, key[name])[1])
    assert snapshot.fluid_counts is None and snapshot.hinge_q is None and snapshot.toggle_q is None


def test_task_env_has_the_wave_env_members(monkeypatch):
    import inspect

    from realm.wave import StepResult, WaveEnv
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    for family in ("physx", "newton"):
        env, scene = harness.build(monkeypatch, module, journal, "G1/put_fruit_on_plate", family=family,
                                   run_ids=(0, 1, 2))
        protocol = [name for name, _ in inspect.getmembers(WaveEnv, inspect.isfunction) if not name.startswith("_")]
        assert all(callable(getattr(env, name)) for name in protocol)
        assert env.num_envs == 3 and env.control_hz == 30 and env.stage_names == tuple(env.scorer.stages)
        env.reset()
        result = env.step(harness.actions(env), render=False, passes=1)
        assert isinstance(result, StepResult) and result.obs is None
        assert result.stages.shape == (3, len(env.stage_names)) and result.success.shape == (3,)

        poses = env.object_poses()      # world frame, quaternions xyzw as Isaac Lab reports them
        assert [list(row) for row in poses] == [list(env.objects)] * 3
        for name, obj in env.objects.items():
            data = scene[obj.key].data
            for i in range(3):
                np.testing.assert_allclose(poses[i][name][0], np.asarray(data.root_pos_w.torch)[i])
                np.testing.assert_allclose(poses[i][name][1], np.asarray(data.root_quat_w.torch)[i])

        sensor = scene["collision_arm_0"]
        force = np.linalg.norm(np.asarray(sensor.data.normal_force_matrix_w.torch)[:, 0], axis=-1)   # (N, F)
        robot_columns = len(env.robot.hand_links["left"]) * 2 + 1                                       # pelvis, hands
        self_force = force[:, :robot_columns].max(axis=1)
        if family == "physx":
            environment = force[:, robot_columns:].max(axis=1)
        else:                           # Newton: also the net force no configured partner explains
            environment = force[:, robot_columns:robot_columns + 2].max(axis=1)
            matrix = np.asarray(sensor.data.normal_force_matrix_w.torch)[:, 0]
            net = np.asarray(sensor.data.net_normal_forces_w.torch)[:, 0]
            environment = np.maximum(environment, np.linalg.norm(net - matrix.sum(axis=1), axis=-1))
        from realm.config.shared import CONTACT_FORCE_EPS

        np.testing.assert_array_equal(env.collision_flags(),
                                      np.stack((self_force > CONTACT_FORCE_EPS, environment > CONTACT_FORCE_EPS), 1))
        journal.clear()


def _pose_0f62d46(self, name):
    "Rubric._pose at 0f62d46: other objects read from the env on first use."
    cached = self._cache.setdefault("poses", {})
    if name not in cached:
        prefix = "m" if name == self.main else "t" if name == self.target else None
        if prefix and prefix + "quat" in self._cache:
            cached[name] = self._cache[prefix + "pos"], self._cache[prefix + "quat"]
        else:
            cached[name] = self.env.object_pose(name)
    return cached[name]


def _box_0f62d46(self, name):
    "Rubric._box at 0f62d46."
    cached = self._cache.setdefault("boxes", {})
    if name not in cached:
        key = "mbox" if name == self.main else "tbox" if name == self.target else None
        cached[name] = (self._cache[key] if key in self._cache
                        else self.env.object_aabb(name, self._pose(name)))
    return cached[name]


def _counting_env(n, rng):
    "A fake scene whose object reads go through FakeArticulation data and are counted."
    from collections import Counter

    from tests.fakes.sim_data import FakeArticulation

    names = ("main", "target", "other", "base")
    assets = {name: FakeArticulation(root_pose_w=np.c_[rng.uniform(-.1, .1, (n, 3)), np.tile([1., 0, 0, 0], (n, 1))])
              for name in names}
    reads = Counter()

    def object_pose(name):
        reads["pose"] += 1
        data = np.asarray(assets[name].data.root_pose_w.torch)
        return data[:, :3].copy(), data[:, 3:].copy()

    def object_aabb(name, pose=None):
        reads["aabb"] += 1
        pos = object_pose(name)[0] if pose is None else pose[0]
        return np.stack((pos - .04, pos + .04), axis=1)

    links = {"left": ["l1", "l2"], "right": ["r1", "r2"]}
    env = SimpleNamespace(num_envs=n, robot=SimpleNamespace(knobs=BimanualKnobs(), control_hz=30.,
                                                            grasp_fingers={s: [[ln] for ln in v] for s, v in links.items()}),
                          contact_cols={name: [k] for k, name in enumerate(names)}, main_contact_n_target=1,
                          origins=np.zeros((n, 3)), objects={}, object_pose=object_pose, object_aabb=object_aabb)
    return env, reads, links


@pytest.mark.parametrize("task_type, opts", [
    ("put_all", dict(placements=[["main", "target"], ["other", "target", "on"]])),
    ("stack_pyramid", dict(pyramid=dict(top="main", bottom=["other", "base"])))])
def test_other_objects_are_read_only_when_a_check_needs_them_as_at_0f62d46(task_type, opts, monkeypatch):
    "Simulator reads per step equal 0f62d46's, with the final stage pending and passed, with and without the driver's placed()."
    from tests import frozen_ladders
    from tests.fakes.pre_package_rules import pre_package_rules

    pre_package_rules(monkeypatch)   # 0f62d46's rules (the reads they make are what this pins)
    from tests.fakes.shared_rubric import reference_of, rubric_of, snapshot_of

    n, rng = 4, np.random.default_rng(9)
    env, reads, links = _counting_env(n, rng)
    env.spec = dict(name="fixture", task_type=task_type, rubric=opts,
                    objects=[dict(name="main", role="main"), dict(name="target", role="target")])
    new, old = rubric_of(env), rubric_of(env, frozen_ladders.Rubric)
    old.env = env
    old._pose, old._box = _pose_0f62d46.__get__(old), _box_0f62d46.__get__(old)
    for rubric in (new, old):
        rubric.reset(reference_of(rubric, env))
    k = len(new.stages)
    counts = {}
    for phase, done in (("earlier", [True] + [False] * (k - 1)), ("pending", [True] * (k - 1) + [False]),
                        ("passed", [True] * k)):
        for driver in (False, True):
            frame = dict(mpos=env.object_pose("main")[0], mquat=np.tile([1., 0, 0, 0], (n, 1)),
                         tpos=env.object_pose("target")[0], tquat=np.tile([1., 0, 0, 0], (n, 1)),
                         mbox=env.object_aabb("main"), tbox=env.object_aabb("target"),
                         contact={ln: rng.random((n, 4)) < .5 for side in links.values() for ln in side},
                         fingers={s: [rng.normal(size=(n, 3)) for _ in range(2)] for s in links},
                         main_contact=rng.random((n, 2)) < .5)
            results = {}
            for name, rubric in (("new", new), ("0f62d46", old)):
                ladder = rubric.one.ladder if name == "new" else rubric.ladder
                ladder.done[:] = done
                ladder.hold[:] = 0
                reads.clear()
                if name == "new":
                    rubric.update(snapshot_of(rubric, frame, env))
                    stages = rubric.done.copy()
                else:
                    rubric._snapshot = snapshot_of(rubric, frame, env)   # its other objects come from _pose / _box
                    rubric._cache = rubric._frame(rubric._snapshot)
                    stages = rubric.ladder.advance(rubric._check_batch, rubric._main_grasped)
                extra = (rubric.placed(), rubric.placed_fraction()) if driver else ()
                results[name] = dict(reads), stages, extra
            assert results["new"][0] == results["0f62d46"][0], (phase, driver, results)
            np.testing.assert_array_equal(results["new"][1], results["0f62d46"][1])
            for a, b in zip(results["new"][2], results["0f62d46"][2]):
                np.testing.assert_array_equal(a, b)
            counts[phase, driver] = sum(results["new"][0].values())
    assert counts["passed", False] == counts["earlier", False] == 0 < counts["pending", False], counts
    assert counts["pending", True] == counts["passed", True] == counts["pending", False], counts


#: The shared (robot, task) pairs the GPU smoke and determinism entries of tests/run_suite.py run.
SMOKE_SCOPE = (("G1D", "G1/put_fruit_on_plate"), ("G1D_waist", "G1/put_fruit_on_plate"),
               ("G1_unitree", "G1/put_fruit_on_plate"), ("G1_unitree_native", "G1/put_fruit_on_plate"),
               ("G1", "G1/put_fruit_on_plate"), ("G1D_g1dsort", "G1D_DATA/sort_cubes_cylinders"),
               ("G1D_waist", "G1D_DATA/conveyor_klt"), ("G1D", "DROID10/pour_from_bottle__g1_yellow"),
               ("G1D", "G1_B/close_toolbox"), ("G1D", "G1_ST/pour_pills_into_box"), ("G1D", "G1_B/hang_mug_on_tree"),
               ("G1D", "DROID10/open_drawer"), ("YAM_crank_bimanual_aligned_pd_control", "G1/put_fruit_on_plate"),
               ("YAM", "DROID10/put_banana_into_box"), ("YAM_crank_bimanual_aligned_pd_control", "DROID10/put_banana_into_box"),
               ("YAM_crank_bimanual_aligned_pd_control", "DROID10/put_banana_into_box"))


def _wave_plans():
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.shared_planner import KINDS
    from realm.environments.waves import wave_size

    for robot, task in SMOKE_SCOPE:
        profile = ROBOTS[robot](knobs=BimanualKnobs())
        for kind in KINDS:
            n = wave_size(kind, "shared", 3)
            try:
                yield robot, kind, build_plan(task, profile, np.random.default_rng(11), list(range(n)), kind), profile
            except (UnsupportedCell, ValueError, NotImplementedError):
                continue


def test_every_smoke_wave_scores_each_env_as_the_legacy_rubric_scores_it_alone(monkeypatch):
    """Real shared plans (several envs per wave where the kind allows it): the wave's rubric equals, row by row,
    the legacy rubric run on that env alone, so nothing assumes env 0's task, objects or stages; and the whole wave
    equals the frozen Rubric of 056dcf5 (tests/frozen_ladders.py) on the same snapshots, bit for bit."""
    from tests.fakes.pre_package_rules import pre_package_rules

    pre_package_rules(monkeypatch)   # the references' rules (tests/fakes/pre_package_rules.py)
    from realm.environments.shared_reader import lazy_extras, wave_facts
    from realm.environments.shared_scoring import ObjectFacts, PourFacts, RobotFacts, SharedSnapshot, shared_scorer
    from realm.environments.task_specs import asset_key, registry
    from tests import frozen_ladders
    from tests.test_scoring_equivalence import LegacyRubric

    entries, cells, multi, passed = registry(), 0, 0, 0
    for robot, kind, plan, profile in _wave_plans():
        from realm.environments.shared_plan import SharedPlan

        spec = load_spec(plan["task"])
        n = len(plan["episodes"])
        assert SharedPlan.from_dict(plan).run_ids == list(range(n))     # what TaskEnv and Perturber read
        names = [o["name"] for o in spec["objects"] + plan["pool"]]
        articulated = {o["name"]: entries.get(asset_key(o["asset"]), {}).get("articulated") for o in spec["objects"]}
        links = [ln for side in profile.hand_links.values() for ln in side]
        pour = PourFacts(40, 1 if (spec.get("rubric") or {}).get("n_foam_balls") else None) \
            if spec["task_type"] == "pour_proxy" else None
        cols = {name: [k] for k, name in enumerate(names)}
        facts = ObjectFacts(n, articulated=articulated, contact_cols=cols, main_contact_n_target=1, table_top_z=.7,
                            origin_z=np.zeros(n), pour=pour)
        try:
            wave = shared_scorer(spec, wave_facts(spec, RobotFacts.of(profile), facts))
        except ValueError:
            continue
        w = wave.facts
        frozen = frozen_ladders.Rubric(spec, RobotFacts.of(profile), facts)
        rng = np.random.default_rng(len(names) + n)
        state = {}

        def draw():
            state["poses"] = {nm: (rng.normal(0, .05, (n, 3)) + [0, 0, .75], np.tile([1., 0, 0, 0], (n, 1)))
                              for nm in names}
            state["q"] = rng.uniform(-1, 2, n)
            state["counts"] = (rng.integers(0, 3, n), rng.integers(0, 40, n))
            state["contact"] = {ln: rng.random((n, len(names))) < .6 for ln in links}
            state["fingers"] = {s: [state["poses"][w.main][0] + rng.normal(0, .03, (n, 3)) for _ in range(2)]
                                for s in profile.hand_links}
            state["main_contact"] = rng.random((n, 2)) < .6

        def box(name, pose=None):
            p = state["poses"][name][0] if pose is None else pose[0]
            return np.stack((p - .03, p + .03), axis=1)

        def legacy_env(i):
            row = lambda a: a[i:i + 1]  # noqa: E731
            return SimpleNamespace(
                num_envs=1, t=0, vectorized_scoring=False, robot=profile, hand_links=profile.hand_links,
                contact_cols=cols, main_contact_n_target=1, table_top_z=.7, origins=np.zeros((1, 3)),
                scene=SimpleNamespace(env_origins=np.zeros((1, 3))), spec=spec,
                objects={k: dict(articulated=v) for k, v in articulated.items()},
                fluid=None if pour is None else SimpleNamespace(
                    n=pour.n, **({} if pour.min_in_target is None else {"min_in_target": 1}),
                    counts=lambda: tuple(row(c) for c in state["counts"])),
                joint_pos=lambda name, joint: row(state["q"]),
                object_pose=lambda name: tuple(row(a) for a in state["poses"][name]),
                object_aabb=lambda name, pose=None: row(box(name)) if pose is None else box(name, pose))

        draw()
        legacy = [LegacyRubric(legacy_env(i)) for i in range(n)]
        main_pose = state["poses"].get(w.main)
        reference = SharedSnapshot(main_pose=main_pose, hinge_q=state["q"] if w.hinge else None,
                                   fluid_counts=state["counts"] if pour else None)
        wave.reset(reference)
        frozen.reset(reference)
        for r in legacy:
            r.reset()
        for t in range(12):
            draw()
            main, target = state["poses"].get(w.main), state["poses"].get(w.target)
            poses, boxes = lazy_extras(w, lambda nm: state["poses"][nm], box, main, target)
            snapshot = SharedSnapshot(
                t=t, contact=state["contact"], fingers=state["fingers"], main_pose=main,
                main_box=box(w.main) if w.reads_main_box else None, target_pose=target,
                target_box=box(w.target) if w.reads_target_box else None, main_contact=state["main_contact"],
                fluid_counts=state["counts"] if pour else None, hinge_q=state["q"] if w.hinge else None,
                toggle_q=state["q"] if w.toggle else None, poses=poses, boxes=boxes)
            wave.update(snapshot)
            done, hold = wave.done.copy(), wave.one.ladder.hold
            np.testing.assert_array_equal(frozen.update(snapshot), done)
            np.testing.assert_array_equal(frozen.hold, hold)
            np.testing.assert_array_equal(frozen.progress(), done.mean(1))
            for name in ("grasped", "placed", "placed_fraction", "success"):
                np.testing.assert_array_equal(getattr(frozen, name)(), getattr(wave, name)())
            for i, r in enumerate(legacy):
                row = lambda a: a[i:i + 1]  # noqa: E731
                frame = dict(contact={ln: row(f) for ln, f in state["contact"].items()},
                             fingers={s: [row(p) for p in ps] for s, ps in state["fingers"].items()},
                             main_contact=row(state["main_contact"]))
                if r.main:
                    frame["mpos"], frame["mquat"] = (row(a) for a in main)
                    frame["mbox"] = row(box(r.main))
                if r.target:
                    frame["tpos"], frame["tquat"] = (row(a) for a in target)
                    frame["tbox"] = row(box(r.target))
                if pour is not None:
                    frame["fluid_target"], frame["fluid_source"] = (row(c) for c in state["counts"])
                if r.hinge:
                    frame["openness"] = r._openness(row(state["q"]))
                if r.toggle:
                    frame["toggle"] = row(state["q"])
                r._frame = lambda frame=frame: frame
                r.env.t = t
                np.testing.assert_array_equal(r.update()[0], done[i], err_msg=f"{robot} {kind} env {i} t={t}")
                np.testing.assert_array_equal(r.hold[0], hold[i])
                assert bool(r.grasped()[0]) == bool(wave.grasped()[i])
                assert bool(r.placed()[0]) == bool(wave.placed()[i])
                assert float(r.placed_fraction()[0]) == float(wave.placed_fraction()[i])
        cells += 1
        multi += n > 1
        passed += int(wave.one.ladder.hold.any() or wave.done.any())
    print(f"{cells} waves, {multi} with several envs, {passed} with a stage passing")
    assert cells > 100 and multi > 50 and passed > cells // 2, (cells, multi, passed)


# ----- the teardown (d2 commit 5, A37.9): DROID's for both engines -----------------------------------------------------

def _cell(monkeypatch, module, journal, task, robot, family):
    "One shared cell on the fakes: build, reset, a blind and a rendered step; (journal entries, written-value digests)."
    from tests.fakes import task_env as harness
    from tests.fakes.sim_data import value_digest

    journal.clear()
    env, _ = harness.open_env(monkeypatch, module, journal, task, robot=robot, family=family, run_ids=(0,))
    env.reset()
    env.step(harness.actions(env), render=False, passes=1)
    env.step(harness.actions(env), render=True, passes=2)
    entries = list(journal)
    digests = [value_digest(args, kwargs) for _, _, args, kwargs in journal.values]
    journal.clear()
    env.close()
    return entries, digests, list(journal)


@pytest.mark.parametrize("family, task", [("physx", "G1/put_fruit_on_plate"),
                                          ("newton", "REALM_DROID10_TWIN/pick_spoon/default.yaml")])
def test_shared_teardown_stops_the_simulation_and_a_second_cell_runs_as_if_first(monkeypatch, family, task):
    """A37.9 on the host: ``close`` stops the simulation before it clears the instance (DROID's ``close_scene``, no GUI);
    two shared cells in one process (G1D, then YAM_crank_bimanual_aligned_pd_control) read and write the simulator as each does run first."""
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    first = {robot: _cell(monkeypatch, module, journal, task, robot, family) for robot in ("YAM_crank_bimanual_aligned_pd_control", "G1D")}
    for robot in ("G1D", "YAM_crank_bimanual_aligned_pd_control"):
        assert _cell(monkeypatch, module, journal, task, robot, family)[:2] == first[robot][:2], robot
    assert first["G1D"][2] == [("sim", "stop"), ("SimulationContext", "clear_instance")]


# ----- a blind wave (--no_render): no cameras, no frames, no blank check ------------------------------------------------

def test_a_blind_shared_wave_runs_through_the_driver_without_a_blank_check(monkeypatch, tmp_path):
    """``--no_render`` on a shared robot (Known-Issues until this test): the wave builds no cameras, so its reset and
    steps take no frames and the blank-frame check never runs; the driver writes a row per env. Before 8980bd0 the
    reset's observation ran the blank check over zero views and broadcast (2,) against (0,)."""
    import realm.shared_eval as engine
    from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS
    from realm.run_config import RunConfig
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    env, _ = harness.open_env(monkeypatch, module, journal, "G1/put_fruit_on_plate", robot="G1D", run_ids=(0, 1),
                              cameras=False)
    assert not env.h.cameras
    checked = []
    monkeypatch.setattr(module, "check_views", lambda *a, **k: checked.append(a) or np.zeros(0, bool))
    monkeypatch.setattr(engine, "append_trajectory", lambda *args: None)
    config = RunConfig.from_evaluate_kwargs(
        dict(robot="G1D", task_cfg_path="G1/put_fruit_on_plate", model_type="debug", max_steps=6, horizon=4,
             no_render=True, no_record=True, log_dir=str(tmp_path)), SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    policy = engine.make_policy("debug", env.robot, engine._policy_options(config, env.num_envs))
    rows = engine._run_wave(env, policy, [0, 1], config, "G1/put_fruit_on_plate")
    assert [row["run_id"] for row in rows] == [0, 1]
    assert not env.blank_faults.any() and env.blank_faults.shape == (2,)
    assert checked == [] and not any(entry[:2] == ("sim", "render") for entry in journal)
    env.close()
