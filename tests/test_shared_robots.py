"""Bimanual contracts that can be verified without Isaac Lab or a GPU."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from realm.assets.wrappers import is_built
from realm.paths import REPO_ROOT
from realm.robots.definition import expand_asset_path
from realm.environments.shared_planner import KINDS, build_plan
from realm.environments.task_specs import list_tasks, load_spec, registry
from realm.inference.chunks import ChunkClient
from realm.inference.openpi_g1 import policy_actions_to_realm, policy_state
from realm.robots.g1 import ROBOTS
from realm.run_config import RunConfig
from realm.wave import StepResult
from tests.fakes.wave_env import TaskEnvReads


def _shared_config(**kwargs):
    "A G1D cell's RunConfig with the former shared-engine API's defaults (task, 1200 steps, horizon 15)."
    from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS

    kwargs = dict(dict(robot="G1D", task_cfg_path="G1/put_fruit_on_plate", max_steps=1200, horizon=15), **kwargs)
    return RunConfig.from_evaluate_kwargs(kwargs, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)


@pytest.mark.parametrize("key", ROBOTS)
def test_robot_joint_layout_and_gripper_round_trip(key):
    robot = ROBOTS[key]()
    state = robot.start_canonical()
    assert state.shape == (robot.action_dim,)
    np.testing.assert_allclose(
        robot.joint_state_to_canonical(robot.canonical_to_joint_targets(state)),
        state,
        atol=1e-6,
    )
    assert Path(robot.usd_path).is_file()
    assert robot.key == key
    cameras = robot.camera_specs(head_stereo=True)
    assert set(cameras) == {"head_left", "head_right", "left_wrist", "right_wrist"}
    for _, _, q, fx, fy, *_ in cameras.values():
        assert np.isclose(np.linalg.norm(q), 1)
        assert min(fx, fy) > 0


@pytest.mark.parametrize("task", list_tasks())
def test_every_task_has_assets_rubric_and_serializable_plan(task):
    spec = load_spec(task)
    stages = yaml.safe_load((REPO_ROOT / "realm/config/tasks/task_progressions.yaml").read_text())
    assert spec["task_type"] in stages
    entries = registry()
    plan = build_plan(spec, ROBOTS["G1D"](), np.random.default_rng(42), [0])
    for obj in spec["objects"]:
        assert len(obj["orientation_torso_xyzw"]) == 4
        assert np.isclose(np.linalg.norm(obj["orientation_torso_xyzw"]), 1, atol=1e-5)
        assert all(x > 0 for x in obj["bounding_box"])
        asset = obj["asset"]
        if asset["source"] == "registry":
            key = asset["key"]
            if key in entries:
                assert is_built(entries[key]) or Path(expand_asset_path(entries[key]["usd"])).is_file()
            else:
                assert obj["name"] in plan["placeholders"], (task, key)
    before = json.dumps(spec, sort_keys=True)
    assert json.loads(json.dumps(plan)) == plan
    assert json.dumps(spec, sort_keys=True) == before


@pytest.mark.parametrize("kind", KINDS)
def test_plans_are_seeded_and_independent_of_wave_size(kind):
    robot = ROBOTS["G1"]()
    task = "DROID10/put_banana_into_box"
    from realm.environments.perturbations.structural import STRUCTURAL

    if kind in STRUCTURAL:
        with pytest.raises(ValueError, match="one environment"):
            build_plan(task, robot, np.random.default_rng(9), [0, 1, 2], kind)
        try:
            one = build_plan(task, robot, np.random.default_rng(9), [0], kind)
        except NotImplementedError:
            return
        assert one == build_plan(task, robot, np.random.default_rng(9), [0], kind)
        return
    whole = build_plan(task, robot, np.random.default_rng(9), [0, 1, 2], kind)
    rng = np.random.default_rng(9)
    singles = [build_plan(task, robot, rng, [i], kind)["episodes"][0] for i in range(3)]
    assert whole["episodes"] == singles
    assert whole == build_plan(task, robot, np.random.default_rng(9), [0, 1, 2], kind)
    if kind == "V-SC":
        names = {o["name"] for o in whole["task"]["objects"] + whole["pool"]}
        assert all(set(e["poses"]) <= names for e in whole["episodes"])


def test_g1_policy_keeps_grippers_continuous_and_waist_separate():
    state = policy_state(np.arange(14), [0.2, 0.7])
    np.testing.assert_allclose(state[[7, 15]], [0.8, 0.3])
    actions = np.arange(34).reshape(2, 17) / 20
    result = policy_actions_to_realm(actions, 17)
    np.testing.assert_array_equal(result[:, 16], actions[:, 16])
    assert np.all(result[:, [7, 15]] <= 1)
    assert actions[1, 15] > 1
    with pytest.raises(ValueError):
        policy_actions_to_realm(np.zeros((2, 16)), 17)


def test_chunk_client_batches_once_and_uses_every_action_in_order():
    from collections import deque

    class Server:
        calls = 0

        def infer(self, request):
            self.calls += 1
            return {"batch": [np.array([[i], [i + 10]]) for i in request["batch"]]}

    class Client(ChunkClient):
        batched = True

        def request(self, i, obs, prompt):
            return i

        def chunk(self, result):
            return result

    client = Client()
    server = Server()
    client.clients, client.queues = [server], [deque(), deque()]
    obs = {"prompt": ["left", "right"]}
    np.testing.assert_array_equal(client.act(obs), [[0], [1]])
    np.testing.assert_array_equal(client.act(obs), [[10], [11]])
    assert server.calls == 1
    client.act(obs)
    assert server.calls == 2


def test_local_imports_resolve_after_relocation():
    roots = [
        REPO_ROOT / p
        for p in (
            "realm/sim",
            "realm/environments",
            "tooling/policies",
        )
    ]
    for path in (p for root in roots for p in root.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("realm.")
            ):
                assert importlib.util.find_spec(node.module) is not None, (
                    path,
                    node.module,
                )


def test_bimanual_task_lookup_requires_a_suite_when_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        load_spec("missing_task")


@pytest.mark.parametrize("skip_before", [0, 1])
@pytest.mark.parametrize("vary_dtype", [False, True])
def test_rollout_holds_finished_envs_and_resume_does_not_duplicate_artifacts(
    monkeypatch, tmp_path, skip_before, vary_dtype
):
    from types import SimpleNamespace

    import realm.shared_eval as engine

    class Env(TaskEnvReads):
        num_envs, cameras, tick = 2, False, 0
        robot = SimpleNamespace(
            start_canonical=lambda: np.zeros(16), action_dim=16, gripper_indices=(7, 15), sides=("left", "right")
        )
        control_hz = 30
        scorer = SimpleNamespace(
            stages=["reach", "place"],
            placed_fraction=lambda: np.ones(2),
            grasped=lambda: np.zeros(2, bool),
            placed=lambda: np.ones(2, bool),
            fingers={side: [np.zeros((2, 3)), np.zeros((2, 3))] for side in ("left", "right")},
            unsupported=[],
        )
        prompts, plan = ["left", "right"], {"robot": "G1D"}
        placeholders, unsupported = [], []
        objects = {"main": {}}
        spec = {"objects": [{"name": "main", "role": "main"}]}
        table_top_z = 0.0
        scene = SimpleNamespace(env_origins=np.zeros((2, 3)))
        collisions = None

        def __init__(self):
            self.commands = []
            self.collisions = SimpleNamespace(flags=lambda: (
                np.full(2, self.tick in (1, 3)), np.full(2, self.tick >= 2)), read=lambda: (
                np.full(2, self.tick in (1, 3)), np.full(2, self.tick >= 2), np.full(2, 5.0 if self.tick >= 2 else 0.0)))

        def policy_state(self):
            dtype = (np.int32 if self.tick == 0 else np.float32 if self.tick == 1 else np.float64) if vary_dtype else int
            return np.full((2, 16), self.tick, dtype=dtype)

        def object_pose(self, name):
            pos = np.ones((2, 3))
            pos[0, 2] = 1.0 if self.tick <= 1 else -1.0
            return pos, np.tile([1, 0, 0, 0], (2, 1))

        def reset(self):
            return {"state": self.policy_state(), "prompt": self.prompts, "images": {}}

        def step(self, action, render, passes=1, ended=None):
            assert render is False
            self.commands.append(action.copy())
            self.tick += 1
            return StepResult(
                None,
                np.array([[True, True], [True, self.tick == 3]]),
                np.array([True, self.tick == 3]),
            )

    class Policy:
        tick = 0

        def act(self, obs):
            self.tick += 1
            dtype = (np.float32 if self.tick == 1 else np.float64) if vary_dtype else int
            return np.full((2, 16), self.tick, dtype=dtype)

        def steps_to_query(self):
            return 10

    trajectories = {}
    monkeypatch.setattr(
        engine,
        "append_trajectory",
        lambda root, task, pert, rid, q, a: trajectories.update({rid: (q, a)}),
    )
    env = Env()
    config = _shared_config(log_dir=tmp_path, model_type="debug", max_steps=5, no_record=True,
                            render_passes=2, video_every=3)
    rows = engine._run_wave(env, Policy(), [0, 1], config, "task", skip_before=skip_before)
    assert [row["run_id"] for row in rows] == list(range(skip_before, 2))
    assert set(trajectories) == set(range(skip_before, 2))
    assert len(trajectories[1][1]) == 3
    if vary_dtype:
        assert trajectories[1][0].dtype == trajectories[1][1].dtype == np.float64
        if skip_before == 0:
            assert trajectories[0][0].dtype == np.int32 and trajectories[0][1].dtype == np.float32
    assert rows[-1]["collisions_self"] == 2 and rows[-1]["collisions_env"] == 1
    if skip_before == 0:
        assert not rows[0]["main_out_of_scene"]
        assert rows[0]["collisions_self"] == 1 and rows[0]["collisions_env"] == 0
    np.testing.assert_array_equal(
        env.commands[-1][0], np.ones(16) if skip_before == 0 else np.zeros(16)
    )


def test_lbm_client_sends_the_views_the_server_names_letterboxed_as_the_server_would(monkeypatch):
    import importlib.util
    import sys
    from collections import deque
    from pathlib import Path
    from types import SimpleNamespace

    from realm.inference import lbm_client

    path = Path(__file__).resolve().parents[1] / "packages/openpi-client/src/openpi_client/image_tools.py"
    spec = importlib.util.spec_from_file_location("realm_test_image_tools", path)
    image_tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(image_tools)
    monkeypatch.setitem(sys.modules, "openpi_client", SimpleNamespace(image_tools=image_tools))

    cameras = ["observation/cam_left_high", "observation/cam_left_wrist", "observation/cam_right_wrist"]

    class Server:
        def get_server_metadata(self):
            return {"cameras": cameras, "image_size": 224, "action_horizon": 30}

    def connect(self, host, port, num_envs, batched):
        self.clients, self.queues, self._observations = [Server()], [deque() for _ in range(num_envs)], None

    monkeypatch.setattr(lbm_client.LBMClient, "_connect", connect)
    client = lbm_client.LBMClient(num_envs=2)
    rng = np.random.default_rng(0)
    images = {v: rng.integers(0, 256, (2, 480, 640, 4), dtype=np.uint8) for v in lbm_client.VIEWS.values()}
    request = client.request(1, {"images": images, "state": np.zeros((2, 16))}, "stack")
    assert sorted(request) == sorted([*cameras, "observation/state", "prompt"])
    for key in cameras:
        raw = images[lbm_client.VIEWS[key]][1][..., :3]
        np.testing.assert_array_equal(request[key], image_tools.resize_with_pad(raw, 224, 224))


def test_a_world_whose_state_goes_nonfinite_ends_as_a_failure_and_the_others_keep_running(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import realm.shared_eval as engine

    class Env(TaskEnvReads):
        num_envs, cameras, tick, control_hz = 2, False, 0, 30
        robot = SimpleNamespace(
            start_canonical=lambda: np.zeros(16), action_dim=16, gripper_indices=(7, 15), sides=("left", "right")
        )
        prompts, plan = ["left", "right"], {"robot": "G1D"}
        placeholders, unsupported, collisions = [], [], None
        objects = {"main": {}}
        spec = {"objects": [{"name": "main", "role": "main"}]}
        table_top_z = 0.0
        scene = SimpleNamespace(env_origins=np.zeros((2, 3)))

        def __init__(self):
            self.commands = []
            self.scorer = SimpleNamespace(
                stages=["reach", "place"],
                placed_fraction=lambda: np.ones(2),
                grasped=lambda: np.zeros(2, bool),
                placed=lambda: np.zeros(2, bool),
                fingers={side: [np.zeros((2, 3)), np.zeros((2, 3))] for side in ("left", "right")},
                unsupported=[],
            )

        def policy_state(self):  # world 1 blows up in its third step
            state = np.full((2, 16), float(self.tick))
            state[1] = np.nan if self.tick >= 3 else state[1]
            return state

        def object_pose(self, name):
            return np.ones((2, 3)), np.tile([1, 0, 0, 0], (2, 1))

        def reset(self):
            return {"state": self.policy_state(), "prompt": self.prompts, "images": {}}

        def step(self, action, render, passes=1, ended=None):
            self.commands.append(action.copy())
            self.tick += 1
            for side in ("left", "right"):  # the hands move, and world 1's go non-finite with it
                self.scorer.fingers[side][0] = np.full((2, 3), 0.01 * self.tick)
                self.scorer.fingers[side][0][1] = np.nan if self.tick >= 3 else 0.01 * self.tick
            return StepResult(None, np.array([[True, False], [False, False]]), np.array([self.tick == 6, False]))

    class Policy:
        def act(self, obs):
            assert np.isfinite(obs["state"]).all()
            return obs["state"] + 1.0

        def steps_to_query(self):
            return 10

    monkeypatch.setattr(engine, "append_trajectory", lambda *args: None)
    env = Env()
    config = _shared_config(log_dir=tmp_path, model_type="debug", max_steps=8, no_record=True,
                            render_passes=2, video_every=3)
    rows = engine._run_wave(env, Policy(), [0, 1], config, "task")
    assert rows[0]["binary_SR"] == 1.0 and rows[0]["stage"] == "SUCCESS" and rows[0]["steps"] == 6
    assert rows[1]["binary_SR"] == 0.0 and rows[1]["stage"] == "PHYSICS_NAN" and rows[1]["steps"] == 2
    assert np.isfinite(rows[1]["cart_path_length"])  # its record ends before the non-finite step
    assert len(env.commands) == 6  # the wave ends when world 0 succeeds
    np.testing.assert_array_equal(env.commands[5][1], env.commands[2][1])  # world 1 is held


def test_tiled_video_frames_reuse_the_existing_recorder(monkeypatch):
    "The shared engine's tiled frames go to the one recorder, streamed to ffmpeg at the recorder's frame rate."
    from realm import video
    from realm.realm_logging import VideoRecorder

    class Pipe:
        def __init__(self, fps):
            self.fps, self.frames, self.closed = fps, [], False

        def append(self, frame):
            self.frames.append(frame)

        def close(self):
            self.closed = True

    monkeypatch.setattr(video, "FfmpegPipe", Pipe)
    recorder = VideoRecorder(30 / 2)
    recorder.add_tiled_frame(np.zeros((120, 640, 3), dtype=np.float32))
    assert recorder.count == 1 and recorder.pipe.fps == 15
    assert recorder.pipe.frames[0].shape == (120, 640, 3) and recorder.pipe.frames[0].dtype == np.uint8
    recorder.cleanup()
    assert recorder.pipe.closed


def test_cached_urdf_is_not_modified_by_simulation_link_renaming():
    from realm.robots.g1_spec import disabled_collision_pairs, kinematics

    kin = kinematics("g1d")
    before = (kin.root, {name: joint["parent"] for name, joint in kin.joints.items()})
    disabled_collision_pairs("g1d")
    assert (
        kin.root,
        {name: joint["parent"] for name, joint in kin.joints.items()},
    ) == before


@pytest.mark.parametrize("interrupted", [False, True])
def test_evaluator_samples_before_building_and_reuses_equal_sized_waves(
    monkeypatch, tmp_path, interrupted
):
    import sys
    from types import ModuleType

    import realm.shared_eval as engine

    created, closed, reset = [], [], []
    module = ModuleType("realm.environments.env")

    class Env:
        def __init__(self, spec, robot, num_envs, plan, **kwargs):
            plans = [
                json.loads(line)
                for line in (tmp_path / "plans/put_fruit_on_plate_Default.jsonl")
                .read_text()
                .splitlines()
            ]
            assert [line["run_id"] for line in plans] == list(range(5))  # one record per rollout
            created.append(num_envs)
            self.num_envs, self.robot = num_envs, ROBOTS[robot]()
            self.plan, self.spec = plan, plan["task"]
            self.room_names, self.background, self.light = [], "studio", None

        def rebind(self, plan):
            self.plan = plan

        def close(self):
            closed.append(self.num_envs)

    class Policy:
        def reset(self):
            reset.append(True)

        def close(self):
            pass

    def run_wave(env, policy, run_ids, *args, **kwargs):
        run_ids = [rid for rid in run_ids if rid >= kwargs["skip_before"]]
        for rid in run_ids:
            engine.append_trajectory(str(tmp_path), "put_fruit_on_plate", "Default", rid,
                                     np.zeros((2, 16)), np.zeros((2, 16)))
        return [dict(run_id=rid, binary_SR=0, task_progression=0, steps=2) for rid in run_ids]

    module.shared_env = Env
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(engine, "make_policy", lambda *args, **kwargs: Policy())
    monkeypatch.setattr(engine, "_run_wave", run_wave)
    from realm.eval import evaluate

    arguments = dict(
        robot="G1D",
        max_steps=1200,
        horizon=15,
        repeats=5,
        num_envs=2,
        log_dir=tmp_path,
        model_type="debug",
        no_record=True,
        no_render=True,
    )
    if interrupted:
        save = engine.save_results

        def stop_after_first(rows, *args, **kwargs):
            save(rows, *args, **kwargs)
            raise RuntimeError("interrupted")

        monkeypatch.setattr(engine, "save_results", stop_after_first)
        with pytest.raises(RuntimeError, match="interrupted"):
            evaluate(task_cfg_path="G1/put_fruit_on_plate", **arguments)
        monkeypatch.setattr(engine, "save_results", save)
    rows = evaluate(task_cfg_path="G1/put_fruit_on_plate", **arguments, resume=interrupted)
    assert len(rows) == 5 and len(reset) == (4 if interrupted else 3)
    assert created == closed == ([2, 2, 1] if interrupted else [2, 1])
    from realm.artifacts import check_run

    check_run(tmp_path, 5)


def test_custom_g1_retains_nominal_dynamics():
    from realm.robots import g1_spec as spec

    dyn = ROBOTS["G1"]().provenance["dynamics"]
    assert dyn["arm_armature"] == list(spec.ARM_ARMATURE)
    assert dyn["arm_friction"] == [0.] * 7
    assert dyn["dynamics_fit"] is None
    assert "arm_viscous" not in dyn and "payload" not in dyn


@pytest.mark.parametrize("key", ["G1D", "G1D_g1dsort", "G1D_waist"])
def test_g1d_uses_full_chiral_identification(key):
    from realm.robots import g1_spec as spec

    dyn = ROBOTS[key]().provenance["dynamics"]
    np.testing.assert_array_equal(dyn["arm_armature"],
        [0.002938, 0.025898, 0.004069, 0.00576, 0.054233, 0.010168, 0.004266])
    np.testing.assert_array_equal(dyn["arm_friction"],
        [0.026381, 0.09202, 0.006678, 0.446967, 0.335505, 0.387704, 0.106298])
    np.testing.assert_array_equal(dyn["arm_viscous"],
        [2.874463, 0.040214, 0.892571, 0.003331, 0.175062, 0.004652, 0.007557])
    assert dyn["arm_kp"] == list(spec.ARM_KP)
    assert dyn["arm_kd"] == list(spec.ARM_KD)
    assert dyn["identified_joint_indices"] == list(range(7))
    assert "554fb5e" in dyn["dynamics_fit"]
    assert dyn["payload"]["mass"] == 0.5022
    assert dyn["payload"]["com_left"] == [-0.07907, -0.00679, -0.04789]


def test_g1d_point_payload_preserves_parallel_axis_inertia():
    from realm.sim.colliders.mass_properties import point_payload

    mass, com, tensor = point_payload(2., np.zeros(3), np.eye(3), 1., np.array([3., 0., 0.]))
    assert mass == 3.
    np.testing.assert_allclose(com, [1., 0., 0.])
    np.testing.assert_allclose(tensor, np.diag([1., 7., 7.]))


def test_g1d_profiles_share_articulated_asset_and_preserve_action_layouts():
    from realm.robots.g1 import WAIST_JOINT
    from realm.robots.joints import JointLayout

    profiles = [ROBOTS[key]() for key in ('G1D', 'G1D_g1dsort', 'G1D_waist')]
    assert len({robot.usd_path for robot in profiles}) == 1
    assert Path(profiles[0].usd_path).name == 'g1d_waist.usd'
    for robot in profiles:
        names = list(dict.fromkeys([*robot.canonical_joint_names(), WAIST_JOINT]))
        layout = JointLayout(robot, names)
        assert robot.action_dim == (17 if robot.waist else 16)
        assert (names.index(WAIST_JOINT) in layout.target_ids) == robot.waist
        assert robot.held_joint_positions == ({} if robot.waist else {WAIST_JOINT: 0.0})
        assert robot.provenance['waist_control'] == ('policy' if robot.waist else 'hold')


def test_supported_embodiments_exclude_parked_g1_profiles_without_deleting_them():
    from realm.robots.manipulators import PARKED_PROFILES, ROBOTS, SUPPORTED_EMBODIMENTS
    from tooling.gallery.embodiments import EMBODIMENTS

    assert SUPPORTED_EMBODIMENTS == ("DROID", "YAM", "G1D")
    assert set(PARKED_PROFILES) <= ROBOTS.keys()
    assert set(PARKED_PROFILES).isdisjoint(EMBODIMENTS)
    assert {"DROID", "YAM", "G1D"} <= set(EMBODIMENTS)
