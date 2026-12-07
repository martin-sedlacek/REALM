"""The one engine layout (wiki/Engine-Layout.md), host only: the policy factory reads no BIMAN_* knob, and every
function P6 stage 1 merged across the engines equals both retired bodies exactly on the same inputs."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from tests._registered import needs_shared, profiles, shared_driver

ROOT = Path(__file__).resolve().parents[1]

def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@needs_shared
def test_every_registry_asset_names_a_row_of_the_object_list():
    from realm.assets.registry import registry
    from realm.environments.shared_planner import build_plan
    from realm.environments.task_specs import asset_key, list_tasks, load_spec

    robot = profiles()["G1D"]()
    assets = [o["asset"] for task in list_tasks() for o in load_spec(task)["objects"]]
    planned = 0
    for task in list_tasks():
        try:
            plan = build_plan(task, robot, np.random.default_rng(0), [0, 1], "V-SC")
        except Exception:   # tasks V-SC refuses or does not plan for this robot: their objects are listed above
            continue
        planned += 1
        assets += [o["asset"] for o in plan["pool"]]
    assert (len(list_tasks()), planned) == (87, 58)   # A51: V-SC refuses store_coins, sort_cubes_cylinders, pack_stationery;
    # + the 7 YUBI_REAL2SIM tasks (planned) and the four ABC scenes
    assert {a["source"] for a in assets} == {"registry", "generated", "primitive"}
    assert all(asset_key(a) in registry() for a in assets if a["source"] == "registry")
    assert all(asset_key(a) is None for a in assets if a["source"] != "registry")


@needs_shared
def test_shared_v_bg_rooms_equal_the_retired_draw():
    "Every non-twin task's V-BG plan on two robots, seeds 0-2, four envs: the rooms of the retired inline draw."
    from realm.config.shared import BACKGROUND_ROOMS as ROOMS
    from realm.environments.shared_planner import build_plan
    from realm.environments.seeding import task_stream
    from realm.environments.task_specs import list_tasks

    plans = 0
    for name in ("G1D", "YAM_crank_bimanual_aligned_pd_control"):
        robot = profiles()[name]()
        for task in list_tasks():
            for seed in range(3):
                plan = build_plan(task, robot, np.random.default_rng(seed), [0, 1, 2, 3], "V-BG")
                rng = np.random.default_rng(seed)
                expected = [ROOMS[int(task_stream(rng, task).integers(len(ROOMS)))] for _ in range(4)]
                assert [e["room"] for e in plan["episodes"]] == expected
                plans += 1
    assert plans == 2 * 87 * 3


def test_shared_kinds_are_the_registry_in_public_order():
    "KINDS is derived from the registry, whose order is --perturbation_id's (SUPPORTED_PERTURBATIONS)."
    from realm.environments.shared_planner import KINDS
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.eval import SUPPORTED_PERTURBATIONS

    assert list(PERTURBATION_FNS) == SUPPORTED_PERTURBATIONS
    assert KINDS == tuple(SUPPORTED_PERTURBATIONS) and len(set(KINDS)) == 17


def _droid_render_533764e(rgb, outside, photometry, augs):
    "RealmEnv._render at 533764e, one camera, from the host copy of its RGB output on."
    from realm.environments.perturbations.v_aug import augment_frames

    images = rgb
    if images.dtype != np.uint8:
        images = np.clip(images * (255.0 if images.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    images = np.ascontiguousarray(images)
    if outside is not None:  # black outside the wrist fisheye's image circle
        images[:, outside] = 0
    if photometry is not None:  # the module's falloff and auto-exposure
        images = photometry(images)
    raw = images
    return augment_frames(images, augs), raw


def test_droid_render_post_equals_the_retired_inline_chain(monkeypatch):
    "A pinhole and an f-theta fisheye post (as the shared robots' camera_cfgs build it), V-AUG draws, RGBA views."
    from realm.environments.perturbations import v_aug
    from realm.sim.camera_rules import fisheye_post
    from realm.sim.image_post import post_process, to_uint8

    monkeypatch.setattr(v_aug, "augment_image", lambda image, sigma, alpha: np.clip(   # cv2 is not a host dependency
        np.asarray(image, np.float32)[..., :3] * alpha + sigma, 0, 255).astype(np.uint8))
    rng = np.random.default_rng(3)
    # the f-theta post a fisheye wrist would get, with and without a module's falloff and exposure
    vignetting = {"vignetting": {"theta_deg": [0.0, 60.0, 100.0], "gain": [1.0, 0.8, 0.4]},
                  "exposure": {"target_srgb_mean": 110.0}}
    posts = [(None, None), *(fisheye_post(320, 240, 160.0, 120.0, [0.0, 0.011], np.radians(200.0), photometry)
                             for photometry in (None, vignetting))]
    assert posts[1][0].any() and posts[2][1] is not None
    for outside, photometry in posts:
        for kind in ("uint8", "unit_float", "byte_float"):
            rgba = {"uint8": rng.integers(0, 256, (3, 240, 320, 4), dtype=np.uint8),
                    "unit_float": rng.random((3, 240, 320, 4), dtype=np.float32),
                    "byte_float": rng.random((3, 240, 320, 4), dtype=np.float32) * 300}[kind]
            for augs in ([None] * 3, [v_aug.draw_image_aug(rng), None, v_aug.draw_image_aug(rng)]):
                images = np.ascontiguousarray(to_uint8(rgba[..., :3]))
                delivered, raw = post_process(images, outside, photometry, augs=augs)
                want, want_raw = _droid_render_533764e(rgba[..., :3].copy(), outside, photometry, augs)
                assert _same(delivered, want) and _same(raw, want_raw)


def _wave_object_poses_533764e(env, num_envs):
    "bimanual_eval.SharedWave.object_poses at 533764e."
    poses = {name: env.object_pose(name) for name in env.objects}
    return [{name: (pos[i], quat[i][[1, 2, 3, 0]]) for name, (pos, quat) in poses.items()}
            for i in range(num_envs)]


def _collision_flags_533764e(env):
    "bimanual_eval._collision_flags at 533764e."
    return None if env.collisions is None else np.stack(env.collisions.flags(), axis=1)


@needs_shared
def test_shared_driver_reads_equal_the_retired_copies(monkeypatch):
    "EnvWave / SharedReads on the real shared env (recording stand-ins) after a step, both engines, three tasks."
    SharedReads = shared_driver().SharedReads
    from realm.wave import EnvWave
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    for family in ("physx", "newton"):
        for task in ("G1/put_fruit_on_plate", "G1/collect_eggs", "BIMANUAL/cap_the_pen"):
            env, _ = harness.build(monkeypatch, module, journal, task, family=family, run_ids=(0, 1, 2))
            env.reset()
            env.step(harness.actions(env), render=False, passes=1)
            wave, reads = EnvWave(env), SharedReads(env)
            got, want = wave.object_poses(), _wave_object_poses_533764e(env, wave.num_envs)
            assert [list(r) for r in got] == [list(r) for r in want] and got
            assert all(_same(g[k][j], w[k][j]) for g, w in zip(got, want) for k in g for j in (0, 1))
            assert wave.collision_flags().shape == (3, 2)
            assert _same(wave.collision_flags(), _collision_flags_533764e(env))
            flags, env_force = reads.contacts(None)
            assert _same(flags, _collision_flags_533764e(env)) and np.shape(env_force) == (3,)
            journal.clear()


def test_scripted_task_envs_read_like_task_env():
    "tests/fakes/wave_env.TaskEnvReads is the shared reader's three reads verbatim."
    def methods(path, cls):
        tree = ast.parse((ROOT / path).read_text())
        body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
        return {n.name: ast.dump(n) for n in body if isinstance(n, ast.FunctionDef)
                and n.name in ("object_poses", "collision_flags", "collision_read")}

    assert methods("tests/fakes/wave_env.py", "TaskEnvReads") == methods("realm/environments/env.py", "SharedReader")
    assert len(methods("tests/fakes/wave_env.py", "TaskEnvReads")) == 3


#: config/tasks/task_progressions.yaml at 533764e (the DROID file), in its order: the DROID ladders.
DROID_LADDERS_533764E = {
    "put": ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_INTO"],
    "pick": ["REACH", "GRASP", "LIFT_LARGE"],
    "rotate": ["REACH", "GRASP", "ROTATED"],
    "push": ["REACH", "TOUCH", "TOGGLED_ON"],
    "stack": ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_ONTO"],
    "open_drawer": ["REACH", "TOUCH_AND_MOVE_JOINT", "OPEN_JOINT_SMALL", "OPEN_JOINT_LARGE", "OPEN_JOINT_FULL"],
    "close_drawer": ["REACH", "TOUCH_AND_MOVE_JOINT", "CLOSE_JOINT_SMALL", "CLOSE_JOINT_LARGE", "CLOSE_JOINT_FULL"],
    "pour": ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "POUR"],
    "turn_faucet": ["REACH", "TOUCH_AND_MOVE_JOINT", "MOVE_JOINT_SMALL", "MOVE_JOINT_LARGE", "MOVE_JOINT_FULL"],
}


def test_droid_ladders_of_the_one_table_are_the_retired_droid_file():
    from realm.environments.ladder import unexecutable
    from realm.environments.scoring import DROID_TASK_TYPES, DroidInputs, droid_ladders
    from realm.environments.env_logic import task_progressions
    from realm.environments.utils import load_task_progressions

    table = load_task_progressions()
    assert {k: list(v) for k, v in task_progressions().items()} == DROID_LADDERS_533764E
    assert list(task_progressions()) == list(DROID_LADDERS_533764E)
    assert {k: list(v) for k, v in droid_ladders(table).items()} == DROID_LADDERS_533764E
    # why DROID_TASK_TYPES is listed: these shared-engine types name only stages the DROID inputs can feed
    scorable = {task for task, stages in table.items() if not unexecutable(task, stages, DroidInputs.PROVIDES)}
    # (since the one ladder also UPRIGHT and ON_TARGET: both read only the main object, the target box and a grasp)
    assert scorable - DROID_TASK_TYPES == {"open_lid", "close_lid", "put_into_open", "pick_from_open", "put_and_close",
                                           "upright", "push_to", "place_on_mark"}
    assert DROID_TASK_TYPES <= scorable
    assert len(table) == 27  # + yubi_eval


def test_droid_plan_context_gets_the_retired_ladders(monkeypatch):
    from realm.environments import planner

    contexts = []

    def recording(**fields):
        contexts.append(fields["task_progressions"])
        return planner_context(**fields)

    planner_context = planner.PlanContext
    monkeypatch.setattr(planner, "PlanContext", recording)
    planner.build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "Default", 2, np.random.default_rng(0),
                       robot="DROID", control="joint")
    assert contexts == [DROID_LADDERS_533764E] and list(contexts[0]) == list(DROID_LADDERS_533764E)
