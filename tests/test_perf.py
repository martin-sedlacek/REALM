"""The performance switches' host-testable parts: parsing, scene reusability, parquet appends, video, the
threaded command fan-out and the shared engine's render decision. The simulator effects are owed
on a GPU (wiki/Performance.md)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from tests.fakes.catalog import FakeCatalog  # noqa: E402
from realm import realm_logging  # noqa: E402
from realm.sim.render_schedule import RenderSchedule  # noqa: E402
from realm.config.perf import PERF_FLAGS, RETIRED_PERF_FLAGS, parse_perf  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from realm.environments.planner import PlanRequest  # noqa: E402
from realm.eval import _replay_completed_waves  # noqa: E402
from realm import rollout  # noqa: E402
from realm.sim.layout import reusable  # noqa: E402
from tests._paths import droid_task_cfg  # noqa: E402
from tests._registered import needs_shared, registered  # noqa: E402


def _plan(perturbation="Default", seed=7, num_envs=2):
    return build_plan(droid_task_cfg("put_green_block_into_bowl"), perturbation, num_envs,
                      np.random.default_rng(seed), catalog=FakeCatalog(), seed=seed)


def test_parse_perf_accepts_known_switches_only():
    assert parse_perf("") == frozenset() and parse_perf(None) == frozenset()
    assert parse_perf(" parallel_inference, profile ") == {"parallel_inference", "profile"}
    with pytest.raises(ValueError, match="--perf reuse_scene was removed: .*--fresh_scenes builds every wave"):
        parse_perf("profile,reuse_scene")
    with pytest.raises(ValueError, match="unknown --perf"):
        parse_perf("warp_speed")
    assert all(":" in doc for doc in PERF_FLAGS.values())


@pytest.mark.parametrize("first_run", [0, 3, 4, 5, 6])
def test_resume_preserves_interrupted_wave_plans_and_following_draws(first_run):
    def plan(rng, start):
        return build_plan(droid_task_cfg("put_green_block_into_bowl"), "VB-POSE", 3,
                          rng, run_ids=range(start, start + 3), catalog=FakeCatalog(), seed=17)

    original_rng = np.random.default_rng(17)
    original = [plan(original_rng, start).to_json(sort_keys=True) for start in (0, 3, 6)]
    resumed_rng = np.random.default_rng(17)
    request = PlanRequest(droid_task_cfg("put_green_block_into_bowl"), "VB-POSE", 3, resumed_rng,
                          catalog=FakeCatalog(), seed=17)
    start = _replay_completed_waves(build_plan, request, first_run)
    assert start == (first_run // 3) * 3
    for wave in range(start, 9, 3):
        assert plan(resumed_rng, wave).to_json(sort_keys=True) == original[wave // 3]


@pytest.mark.parametrize("in_place", [False, True])
def test_reusable_tolerates_reset_time_differences_only(in_place):
    "Without a light draw both ``light_in_place`` values agree."
    a, b = _plan(seed=7), _plan(seed=8)                      # same scene, different VB-POSE-free draws
    assert reusable(a, a, light_in_place=in_place) and reusable(a, b, light_in_place=in_place)
    c = copy.deepcopy(a)
    c.env_specs[0].main_object().position[0] += 0.05       # a pose: rewritten at reset
    c.env_specs[1].instruction = "something else"
    c.env_specs[0].image_aug = {"sigma": 1.0, "alpha": 0.5}
    c.env_specs[0].cameras[0].position[2] += 0.1
    c.env_specs[0].robot.reset_joint_pos[0] += 0.1
    assert reusable(a, c, light_in_place=in_place)
    for mutate in (
        lambda s: setattr(s.lights[0], "intensity", s.lights[0].intensity * 2),
        lambda s: setattr(s.main_object(), "physics", {"mass_scale": 2.0}),
        lambda s: setattr(s.main_object(), "bounding_box", [v * 1.3 for v in s.main_object().bounding_box]),
        lambda s: setattr(s.robot, "control", "ee_delta"),
        lambda s: setattr(s.cameras[0], "width", s.cameras[0].width // 2),
        lambda s: setattr(s.objects[-1], "usd_path", "${REALM_ASSET_ROOT}/elsewhere.usda"),   # a usd object
    ):
        d = copy.deepcopy(a)
        mutate(d.env_specs[1])
        assert not reusable(a, d, light_in_place=in_place)
    assert not reusable(a, _plan(num_envs=1), light_in_place=in_place)


@pytest.fixture
def parquet_mode():
    yield
    realm_logging.close_parquets()


def _rows(path):
    return pd.read_parquet(path).to_dict("records")


def test_rewrite_mode_appends_without_rereading_and_survives_resume(tmp_path, parquet_mode):
    path = str(tmp_path / "videos" / "t.parquet")
    realm_logging._append_parquet_row(path, {"repeat": 0, "video": b"a"})
    realm_logging._append_parquet_row(path, {"repeat": 1, "video": b"bb"})
    realm_logging.close_parquets()                           # a new process: the cache is gone
    realm_logging._append_parquet_row(path, {"repeat": 2, "video": b"ccc"})
    assert [r["repeat"] for r in _rows(path)] == [0, 1, 2]
    assert _rows(path)[2]["video"] == b"ccc"


def test_phase_timing_writes_only_when_enabled_and_records_failures(tmp_path):
    import json

    from realm.performance import Timings

    disabled = Timings()
    with disabled.measure("noop"):
        pass
    disabled.write(tmp_path)
    assert not (tmp_path / "performance.json").exists()
    timer = Timings(True)
    with pytest.raises(RuntimeError), timer.measure("physics"):
        raise RuntimeError("probe")
    timer.write(tmp_path)
    report = json.loads((tmp_path / "performance.json").read_text())
    assert report["elapsed_s"] >= report["phases"]["physics"]["seconds"] >= 0
    assert report["phases"]["physics"]["calls"] == 1


def test_nvtx_ranges_balance_nested_phases_and_exceptions_without_device_sync():
    from types import SimpleNamespace

    from realm.performance import Timings

    calls = []
    ranges = SimpleNamespace(range_push=lambda name: calls.append(name), range_pop=lambda: calls.append("pop"))
    timer = Timings(ranges=ranges)
    with pytest.raises(RuntimeError), timer.measure("step"):
        with timer.measure("physics"):
            raise RuntimeError("failed step")
    assert calls == ["REALM/step", "REALM/physics", "pop", "pop"]
    assert set(timer.sections) == {"step", "physics"}
    assert not Timings.from_perf(()).enabled


def test_sync_profile_synchronizes_around_every_phase_and_records_it(tmp_path):
    import json

    from realm.performance import Timings

    syncs = []
    timer = Timings(sync=lambda: syncs.append(len(syncs)))
    assert timer.enabled
    with pytest.raises(RuntimeError), timer.measure("step"):
        with timer.measure("physics"):
            raise RuntimeError("failed step")
    assert len(syncs) == 4  # before and after each of the two phases, exceptions included
    timer.write(tmp_path)
    report = json.loads((tmp_path / "performance.json").read_text())
    assert report["synchronized"] is True and set(report["phases"]) == {"step", "physics"}
    plain = Timings(True)
    plain.write(tmp_path)
    assert json.loads((tmp_path / "performance.json").read_text())["synchronized"] is False
    assert "sync_profile" in PERF_FLAGS


@pytest.mark.parametrize("stop", [None, [.2,.1]])
def test_vectorized_conveyor_mask_preserves_scalar_contact_and_stop_tests(stop):
    from realm.geometry import conveyor_mask

    rng = np.random.default_rng(14)
    origins = np.c_[rng.uniform(-10,10,(1024,2)), np.zeros(1024)]
    centre = rng.uniform(-.4,.4,(1024,3)) + origins
    centre[:, 2] = .71 + rng.uniform(-.02,.02,1024)
    boxes = np.stack((centre-.01, centre+.01), axis=1)
    belt = dict(top=.7, cx=.1, cy=.05, hw=.3, hl=.3, stop=stop, v=np.array([.01,.05]))
    expected = []
    for box, origin in zip(boxes, origins):
        lo, hi = box
        point = (lo+hi)/2-origin
        expected.append(abs(lo[2]-.7) < .015 and abs(point[0]-.1) < .3 and abs(point[1]-.05) < .3
                        and (stop is None or float(np.dot(point[:2]-stop, belt["v"])) < 0))
    np.testing.assert_array_equal(conveyor_mask(boxes, origins, belt), expected)


def test_parallel_chunk_queries_reuse_workers_and_preserve_slot_order():
    from collections import deque
    from threading import Barrier, get_ident

    from realm.inference.chunks import ChunkClient

    barrier, threads = Barrier(2), set()

    class Socket:
        def infer(self, observation):
            threads.add(get_ident())
            barrier.wait(timeout=5)
            return observation

    class Policy(ChunkClient):
        parallel, batched = True, False
        clients = [Socket(), Socket()]

        def request(self, i, obs, prompt):
            return i

        def chunk(self, response):
            return [np.full(3, response)]

    policy = Policy()
    policy.queues = [deque(), deque()]
    try:
        for _ in range(3):
            np.testing.assert_array_equal(policy.act({"prompt": ["a", "b"]}), [[0]*3, [1]*3])
            policy.reset()
        assert len(threads) == 2
    finally:
        policy.close()
    assert policy._pool is None


@pytest.mark.parametrize("batched", [False, True])
def test_shared_queries_and_render_schedule_ignore_finished_slots(batched):
    from collections import deque

    from realm.inference.chunks import ChunkClient

    calls = []

    class Server:
        def infer(self, request):
            slots = request["batch"] if batched else [request]
            calls.extend(slots)
            actions = [np.full((2, 3), slot) for slot in slots]
            return {"batch": actions} if batched else actions[0]

    class Policy(ChunkClient):
        def request(self, i, obs, prompt):
            return i

        def chunk(self, response):
            return response

    policy = Policy()
    policy.batched, policy.clients = batched, [Server(), Server(), Server()]
    policy.queues = [deque(), deque(), deque()]
    obs = dict(prompt=["a", "b", "c"])
    hold = np.full((3, 3), -1)
    first = policy.act(obs, active=[True, False, True], hold=hold)
    np.testing.assert_array_equal(first[:, 0], [0, -1, 2])
    assert calls == [0, 2] and policy.steps_to_query() == 2
    second = policy.act(obs, active=[True, False, False], hold=first)
    np.testing.assert_array_equal(second, first)
    assert calls == [0, 2] and policy.steps_to_query() == 1
    policy.act(obs, active=[True, False, False], hold=first)
    assert calls == [0, 2, 0]
    policy.reset()
    policy.act(obs)
    assert calls[-3:] == [0, 1, 2]


class _Client:
    def __init__(self, k):
        self.k, self.calls = k, []

    def infer(self, slot):
        self.calls.append(slot)
        return np.full((3, 8), 10 * self.k + slot)


class _Obs:
    ee_pos = ee_quat = [None] * 4

    def member(self, i):
        return i


def _hold(n):
    return -np.arange(n, dtype=float)[:, None] * np.ones((n, 8))


@pytest.mark.parametrize("parallel", [False, True])
def test_droid_policy_keeps_env_order_and_holds_finished_envs(parallel, monkeypatch):
    from realm.inference.client import PolicyChunks

    monkeypatch.setattr(rollout, "inference_request", lambda env, i, extracted, ee: {"slot": extracted})
    active = np.array([True, False, True, True])
    clients = [_Client(k) for k in range(4)]
    chunks = PolicyChunks(clients, 4, 2, parallel=parallel)
    policy = rollout.DroidPolicy(chunks, SimpleNamespace(env=None, count=4, extracted=lambda obs, i: obs.member(i)))
    try:
        actions = policy.act(_Obs(), active=active, hold=_hold(4))
        assert actions.shape == (4, 8)
        assert actions[:, 0].tolist() == [0.0, -1.0, 22.0, 33.0]
        assert policy.steps_to_query() == 2      # horizon 2: one row left
        policy.act(_Obs(), active=active, hold=_hold(4))
        assert policy.steps_to_query() == 1
        assert [c.calls for c in clients] == [[0], [], [2], [3]]
    finally:
        chunks.shutdown()


def test_droid_batch_queries_only_empty_active_slots_and_consumes_chunks(monkeypatch):
    from realm.inference.client import PolicyChunks

    class Batch:
        calls = []

        def infer_batch(self, requests):
            self.calls.append(requests)
            return [np.full((2, 8), r["slot"]+10) for r in requests]

    monkeypatch.setattr(rollout, "inference_request", lambda env, i, extracted, ee: {"slot": extracted})
    active = np.array([True, False, True])
    client = Batch()
    chunks = PolicyChunks([client], 3, 2, batched=True)
    chunks.push(2, np.full(8, 2))                      # a 1-D answer is one action (DROID's contract)
    policy = rollout.DroidPolicy(chunks, SimpleNamespace(env=None, count=3, extracted=lambda obs, i: obs.member(i)))
    first = policy.act(_Obs(), active=active, hold=_hold(3))
    second = policy.act(_Obs(), active=active, hold=_hold(3))
    assert first[:, 0].tolist() == [10, -1, 2]
    assert second[:, 0].tolist() == [10, -1, 12]
    assert client.calls == [[{"slot": 0}], [{"slot": 2}]]


def test_a_wave_spawns_only_the_rooms_it_shows_with_the_nominal_light_scale():
    from realm.sim.rooms import ROOMS, light_scale, rooms_for_plan

    one = dict(perturbation="V-BG", episodes=[dict(room="hospital")])
    assert rooms_for_plan(one, "room:simple_room") == ["hospital"]
    two = dict(perturbation="V-BG", episodes=[dict(room="hospital"), dict(room="hospital")])
    assert rooms_for_plan(two, "room:simple_room") == ["hospital"]
    assert light_scale(one, "room:simple_room") == ROOMS["simple_room"]["light_scale"] == 0.4
    default = dict(perturbation="Default", episodes=[dict(room=None)])
    assert rooms_for_plan(default, "room:office") == ["office"] and light_scale(default, "room:office") == 0.5
    assert rooms_for_plan(default, "hdri:studio") == [] and light_scale(default, "studio") == 1.0



@pytest.mark.parametrize("belt", [False, True])
@needs_shared
def test_scene_updates_after_every_substep_keep_conveyor_poses_fresh(monkeypatch, belt):
    "The scene buffers update after every physics substep (the retired sensor_update_per_control_step deferred them)."
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    task = "G1D_DATA/conveyor_klt" if belt else "G1/put_fruit_on_plate"
    env, _ = harness.build(monkeypatch, module, journal, task)
    env.reset()
    journal.clear()
    env.step(harness.actions(env), render=True, passes=1)
    updates = [entry[2] for entry in journal if entry[:2] == ("scene", "update")]
    assert updates == [1/120]*4
    stepped = fresh = False
    for entry in journal:                       # the belt reads poses only once the last substep is in the buffers
        if entry[:2] == ("sim", "step"):
            stepped, fresh = True, False
        elif entry[:2] == ("scene", "update"):
            fresh = True
        elif entry[1] == "data.root_pose_w" and belt and stepped:
            assert fresh
    belt_reads = [entry for entry in journal[:journal.index(("sim", "step", False))] if entry[1] == "data.root_pose_w"]
    assert bool(belt_reads) == belt


@pytest.mark.parametrize("chunk", [np.empty((0, 8)), np.zeros((1, 1, 8)), np.array([np.nan])])
def test_invalid_action_chunks_fail_instead_of_blocking_on_an_empty_queue(chunk):
    from realm.inference.client import PolicyChunks

    with pytest.raises(ValueError, match="invalid action chunk"):
        PolicyChunks([], 1, 8).push(0, chunk)


def test_action_buffer_owns_only_the_consumed_prefix_and_preserves_order():
    from realm.inference.client import PolicyChunks

    predicted = np.arange(50*8, dtype=np.float32).reshape(50,8)
    chunks = PolicyChunks([], 1, 3)
    chunks.push(0, predicted)
    first = chunks.pop(0)
    assert first.base.shape == (3, 8)
    assert not np.shares_memory(first, predicted)
    predicted[:] = -1
    np.testing.assert_array_equal(np.stack([first, chunks.pop(0), chunks.pop(0)]), np.arange(24).reshape(3,8))
    assert chunks.needs() == [0] and chunks.steps_to_query() == 1


def test_policy_transport_deadlines_and_message_protocol():
    import ast
    import logging
    from types import SimpleNamespace

    path = PROJECT_ROOT / "packages/openpi-client/src/openpi_client/websocket_client_policy.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    clock = [0.]

    def refused(*args, **kwargs):
        raise ConnectionRefusedError()

    transport = SimpleNamespace(connect=refused)
    namespace = dict(_base_policy=SimpleNamespace(BasePolicy=object), override=lambda fn: fn,
                     log=logging.getLogger("test"), time=SimpleNamespace(monotonic=lambda: clock[0],
                     sleep=lambda dt: clock.__setitem__(0, clock[0]+dt)),
                     websockets=SimpleNamespace(sync=SimpleNamespace(client=transport)),
                     msgpack_numpy=SimpleNamespace(Packer=lambda: SimpleNamespace(pack=lambda x: x),
                                                  unpackb=lambda x: x))
    future = ast.parse("from __future__ import annotations").body[0]
    exec(compile(ast.Module(body=[future, cls], type_ignores=[]), str(path), "exec"), namespace)
    Client = namespace["WebsocketClientPolicy"]
    with pytest.raises(TimeoutError, match="did not become ready"):
        Client(connect_timeout=7)
    assert clock[0] == 7
    calls = []
    socket = SimpleNamespace(recv=lambda **kwargs: calls.append(kwargs) or {"actions": [[1]]},
                             send=lambda x: calls.append(x), close=lambda: calls.append("closed"))
    transport.connect = lambda *args, **kwargs: socket
    client = Client(request_timeout=9)
    assert client.infer({"state": [0]}) == {"actions": [[1]]}
    client.close()
    assert calls[-2:] == [{"timeout": 9}, "closed"]


@pytest.mark.parametrize(
    "steps_to_query, passes, film, expected",
    [
        (5, 2, False, (False, 1)),          # blind until the query
        (2, 2, False, (False, 1)),          # no warm-up renders before it any more
        (1, 2, False, (True, 2)),           # the query step captures `passes` deep
        (1, 4, False, (True, 4)),
        (5, 2, True, (True, 1)),            # a filmed step renders once
        (1, 2, True, (True, 2)),            # a filmed query step stays a query step
        (5, -1, False, (True, 1)),          # --no-render_on_demand: every step
    ],
)
def test_render_decision(steps_to_query, passes, film, expected):
    for cameras in (True, False):     # the shared engine's schedule at a step that films or not
        schedule = RenderSchedule(passes, 1 if film else None, fixed_cadence=True, every_step=passes < 0,
                                  cameras=cameras)
        assert schedule.schedule(steps_to_query == 1) == (expected if cameras else (False, 1))
        assert schedule.film == film


@pytest.mark.parametrize("robot", registered("DROID", "G1D"))
def test_the_throughput_sweeps_default_switch_sets_name_live_switches(robot):
    subprocess.run([sys.executable, "tests/test_throughput.py", "--robot", robot, "--envs", "1", "--list"],
                   cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True)


@pytest.mark.parametrize("robot,preset,flag", registered(("DROID", "newton", False), ("DROID", "physx", True),
                                                          ("G1D", "newton", True), ("G1D", "physx", True)))
def test_the_throughput_sweep_runs_droid_on_newton_without_the_dense_deterministic_solver(robot, preset, flag):
    out = subprocess.run([sys.executable, "tests/test_throughput.py", "--robot", robot, "--envs", "1",
                          "--sim_preset", preset, "--list"],
                         cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True)
    assert all(("--deterministic" in cmd) == flag for cmd in json.loads(out.stdout))


@pytest.mark.parametrize("name", ["render_passes", "parallel_dynamics", "minimal_backgrounds", "batched_cameras",
                                  "vectorized_scoring", "reuse_scene", "ffmpeg_video", "rowgroup_parquet",
                                  "skip_warmup_renders", "sensor_update_per_control_step", "keep_context"])
def test_retired_switches_are_refused_loudly(name):
    with pytest.raises(ValueError, match=f"{name} was removed"):
        parse_perf(f"profile,{name}")
    assert name not in PERF_FLAGS


def test_the_remaining_switches_are_diagnostics_or_need_a_policy_server():
    "P4b (2026-11-17): every other switch became the default path or was removed."
    assert set(PERF_FLAGS) == {"profile", "sync_profile", "nvtx", "parallel_inference", "skip_finished_inference"}
    assert "always on" in RETIRED_PERF_FLAGS["ffmpeg_video"]


def test_streaming_video_is_decodable_and_cleans_up(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg binary unavailable on this host")
    recorder = realm_logging.VideoRecorder(10)
    directory = Path(recorder.pipe.directory.name)
    try:
        frame = np.zeros((32,48,3), np.uint8)
        buffers = None
        for value in (20, 60, 100, 140):
            frame[:] = value
            recorder.add_tiled_frame(frame)
            frame[:] = 0
            assert len(recorder.pipe.pending) <= recorder.pipe.queue_depth
            current = tuple(map(id, recorder.pipe.frame_buffers))
            assert buffers is None or current == buffers
            buffers = current
        encoded = recorder.get_video_bytes()
        assert encoded and recorder.pipe.fps == 10 and recorder.count == 4
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "rawvideo",
                                  "-pix_fmt", "rgb24", "pipe:1"], input=encoded,
                                 capture_output=True, check=True).stdout
        frames = np.frombuffer(decoded, np.uint8).reshape(-1, 32, 48, 3)
        assert len(frames) == 4
        np.testing.assert_allclose(frames.mean(axis=(1, 2, 3)), (20, 60, 100, 140), atol=3)
    finally:
        recorder.cleanup()
    assert not directory.exists()


@needs_shared
def test_shared_render_passes_capture_every_camera_each_pass(monkeypatch):
    "A query step's passes are real captures of all views together (the old extra passes never re-rendered)."
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    env, _ = harness.build(monkeypatch, module, journal, "G1/put_fruit_on_plate", perf=("profile",))
    env.reset()
    journal.clear()
    env.step(harness.actions(env), render=True, passes=3)
    rendering = [entry for entry in journal if entry[0] in ("sim", "cameras")]
    # no substep renders; three renders after the state read, each with a batched capture of all views
    first, capture = ("cameras", "update_batch", 3, 1.0 / 30), ("cameras", "update_batch", 3, 0.0)
    assert rendering == [("sim", "step", False)]*4 + [("sim", "render"), first] + [("sim", "render"), capture]*2
    assert env.timings.sections["render"][1] == 2   # the reset's capture and this one, each timed on its own
    # the union of timer scopes (d2b): per substep control / physics, per step score / render / observe; no
    # physics_render. 15 settle steps + this one, four substeps each.
    assert "physics_render" not in env.timings.sections
    assert env.timings.sections["control"][1] == env.timings.sections["physics"][1] == 16 * 4
    assert env.timings.sections["score"][1] == env.timings.sections["observe"][1] == 1
    journal.clear()
    env.step(harness.actions(env), render=False, passes=3)
    assert [entry for entry in journal if entry[0] in ("sim", "cameras")] == [("sim", "step", False)]*4
