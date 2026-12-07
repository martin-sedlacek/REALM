"""PHYSICS_DIVERGED (realm.sim.divergence) and parking, on the host: the rule, both drivers' verdicts and rows, the
DROID env's judge and parking writes on faked simulator data, the shared robots' env's through its recording fakes, and
the reads (no new simulator query: joint velocities ride in the packed snapshot)."""
from __future__ import annotations

import numpy as np
import pytest

from realm.sim.divergence import (DISTANCE, DIVERGENCE_BOUND_M, JOINT_SPEED, JOINT_SPEED_FACTOR, REASONS, Parking,
                                  divergence, fast_joints, far)
from realm.wave import PHYSICS_DIVERGED
from tests._registered import needs_shared
from tests.fakes.sim_data import FakeTensor

N, FAULTY = 4, 2


def test_the_bounds_are_the_justified_data():
    """25 m and 5x (wiki/Status.md "Simulator faults": clean recordings reach 1.94 m and 2.46x, blown-up envs
    75 m+ and 9.26x+); a change of either is a result change and must come with its table."""
    from realm.sim.divergence import JOINT_SPEED_BLOWUP_MIN, JOINT_SPEED_CLEAN_MAX

    assert (DIVERGENCE_BOUND_M, JOINT_SPEED_FACTOR) == (25.0, 5.0)
    assert JOINT_SPEED_CLEAN_MAX < JOINT_SPEED_FACTOR < JOINT_SPEED_BLOWUP_MIN
    assert REASONS == {DISTANCE: "distance", JOINT_SPEED: "joint_speed", 3: "rows_dropped"}


def test_distance_counts_every_link_and_object_against_its_own_env_origin():
    origins = np.array([[0.0, 0, 0], [4, 0, 0], [8, 0, 0], [12, 0, 0]])
    links = origins[:, None, :] + np.array([[0.0, 0, 0.5], [0.3, 0, 1.0]])
    objects = [(origins[[0, 1, 2, 3], :] + [1.2, 0, 0.8], np.arange(4)), (origins[[1, 3]] + [0, 1, 0], [1, 3])]
    assert divergence(links, origins, objects).tolist() == [0, 0, 0, 0]
    edge = [(objects[0][0] + [[DIVERGENCE_BOUND_M - 1.2, 0, -0.8], [0, 0, 0], [0, 0, 0], [0, 0, 0]], np.arange(4))]
    assert divergence(links, origins, edge).tolist() == [0, 0, 0, 0]          # exactly on the bound: inside
    moved = [objects[0], (objects[1][0] + [[0, 0, 0], [0, DIVERGENCE_BOUND_M, 0]], [1, 3])]
    assert divergence(links, origins, moved).tolist() == [0, 0, 0, DISTANCE]  # the instance's env, not its row
    links[FAULTY, 1] = np.nan
    assert divergence(links, origins, objects).tolist() == [0, 0, DISTANCE, 0]  # a non-finite link: distance
    assert far([[np.inf, 0, 0]], [0, 0, 0]).tolist() == [True]


def test_joint_speed_is_k_times_each_joints_own_limit():
    limits = np.array([2.175, 2.175, 2.61, 0.0, np.inf])                    # no positive finite limit: finiteness only
    qd = np.zeros((N, 5))
    qd[0, 0] = JOINT_SPEED_FACTOR * 2.175                                   # on the bound: fine
    qd[1, 2] = -np.nextafter(JOINT_SPEED_FACTOR * 2.61, np.inf)             # just past it, either sign
    qd[2, 3], qd[2, 4] = 1e6, 1e6
    qd[3, 1] = np.nan
    assert fast_joints(qd, limits).tolist() == [False, True, False, True]
    assert fast_joints(qd, np.tile(limits, (N, 1))).tolist() == [False, True, False, True]
    origins = np.zeros((N, 3))
    links = np.zeros((N, 1, 3))
    links[1, 0, 0] = 30.0                                                    # both: distance is named
    assert divergence(links, origins, (), qd, limits).tolist() == [0, DISTANCE, 0, JOINT_SPEED]
    assert divergence(links, origins).tolist() == [0, DISTANCE, 0, 0]       # no velocities: distance only


def test_parking_keeps_each_envs_last_good_rows_and_holds_the_faulted_ones():
    parking = Parking(N)
    q0 = np.arange(N * 2, dtype=float).reshape(N, 2)
    pose0 = np.arange(3 * 7, dtype=float).reshape(3, 7)                      # three instances, of envs 3, 0, 2
    owners = {"pose": np.array([3, 0, 2])}
    assert not parking.observe({"q": q0, "pose": pose0}, np.zeros(N, bool), owners).any()
    faulted = np.arange(N) == FAULTY
    newly = parking.observe({"q": q0 + 100, "pose": pose0 + 100}, faulted, owners)
    assert newly.tolist() == faulted.tolist() and parking.parked.tolist() == faulted.tolist()
    rows, held = parking.held("q")
    assert rows.tolist() == [FAULTY] and held.tolist() == [q0[FAULTY].tolist()]          # the step before the fault
    rows, held = parking.held("pose")
    assert rows.tolist() == [2] and held.tolist() == [pose0[2].tolist()]                # the instance of env 2
    assert not parking.observe({"q": q0 + 200, "pose": pose0 + 200}, faulted, owners).any()   # parked once
    assert parking.good["q"][0].tolist() == (q0[0] + 200).tolist()                       # the others move on
    assert parking.held("q")[1].tolist() == [q0[FAULTY].tolist()]
    parking.clear()
    assert not parking.parked.any() and parking.good == {}


# ----- the wave loop and both drivers' rows -----------------------------------------------------------------------

def _scripted(run, monkeypatch, fake, script):
    monkeypatch.setattr(fake, "DIVERGES_AT", script)
    return run


def test_droid_driver_ends_a_diverged_env_and_the_others_score_as_without_it(monkeypatch, tmp_path):
    from tests.test_driver_replay import FakeRealmEnv, droid_runner

    clean = droid_runner(monkeypatch)(tmp_path / "clean", repeats=4, num_envs=4, no_record=True)
    monkeypatch.setattr(FakeRealmEnv, "DIVERGES_AT", {1: (3, JOINT_SPEED), 2: (5, DISTANCE)})
    rows = droid_runner(monkeypatch)(tmp_path / "fault", repeats=4, num_envs=4, no_record=True)
    assert [(r["stage"], r["sim_fault_reason"], r["steps"]) for r in rows[1:3]] == [
        (PHYSICS_DIVERGED, "joint_speed", 2), (PHYSICS_DIVERGED, "distance", 4)]   # recorded: the steps before
    for i in (0, 3):
        assert {k: v for k, v in rows[i].items() if k != "video"} == {k: v for k, v in clean[i].items() if k != "video"}
    assert all(r["sim_fault_reason"] is None for r in clean)


@needs_shared
def test_shared_driver_ends_a_diverged_env_and_the_others_score_as_without_it(monkeypatch, tmp_path):
    from tests.test_driver_replay import FakeTaskEnv, shared_runner

    monkeypatch.setattr(FakeTaskEnv, "BLOWS_UP", {})
    clean = shared_runner(monkeypatch)(tmp_path / "clean", repeats=3, num_envs=3, no_record=True, no_render=True)
    monkeypatch.setattr(FakeTaskEnv, "DIVERGES_AT", {1: (2, DISTANCE)})
    rows = shared_runner(monkeypatch)(tmp_path / "fault", repeats=3, num_envs=3, no_record=True, no_render=True)
    assert (rows[1]["stage"], rows[1]["sim_fault_reason"], rows[1]["steps"]) == (PHYSICS_DIVERGED, "distance", 1)
    for i in (0, 2):
        assert {k: v for k, v in rows[i].items() if k != "video"} == {k: v for k, v in clean[i].items() if k != "video"}
    import pandas as pd

    from realm.stats import summarize

    report = pd.read_csv(tmp_path / "fault/reports" / next((tmp_path / "fault/reports").glob("*.csv")).name)
    assert report["sim_fault_reason"].fillna("").tolist() == ["", "distance", ""]
    assert summarize(rows)["sim_faults"] == {PHYSICS_DIVERGED: 1}


def test_a_nan_verdict_wins_over_divergence_and_a_success_stands():
    from realm.wave import PHYSICS_NAN, WaveRun

    run = WaveRun(None, None, None, done=np.zeros(3, bool), blown=np.array([True, False, False]),
                  lengths=np.zeros(3, int), placed_at_end=np.zeros(3), diverged=np.array([DISTANCE, JOINT_SPEED, 0],
                                                                                          np.int8))
    assert run.sim_fault(0, False) == (PHYSICS_NAN, None)
    assert run.sim_fault(1, False) == (PHYSICS_DIVERGED, "joint_speed")
    assert run.sim_fault(1, True) == (None, None) and run.sim_fault(2, False) == (None, None)
    assert run.ended.tolist() == [True, True, False]


# ----- DROID: the env's judge and its parking writes (faked simulator data) ---------------------------------------

def _droid(monkeypatch, simulator):
    "The one env over DROID's reader on faked simulator data (tests/test_step_faults.py)."
    import sys
    from types import SimpleNamespace

    from tests.test_step_faults import _droid_env, _env_of

    reader = _droid_env(monkeypatch, simulator)
    reader.h.device = "cpu"
    monkeypatch.setattr(sys.modules["realm.environments.env"], "torch", SimpleNamespace(
        as_tensor=lambda x, **_: np.asarray(x), float32=np.float32, zeros_like=np.zeros_like,
        zeros=lambda *shape, **_: np.zeros(shape)))
    return _env_of(reader)


def _franka(env):
    "The env's DroidFranka over its handles (joint control), nothing parked."
    from realm.robots.droid_franka import DroidFranka

    robot = DroidFranka.__new__(DroidFranka)
    robot.h, robot.parked_arm = env.h, None
    return robot


def _refresh(env):
    "The reader's state read, judged by the env (``DroidReader.read``)."
    from tests.test_scoring_env import refresh

    env._judge(refresh(env.reader))


def test_droid_env_judges_the_snapshot_and_parks_objects_at_the_last_good_state_and_the_robot_at_its_start(monkeypatch, simulator):
    env = _droid(monkeypatch, simulator)
    env._clear_faults()
    data, cube = env.h.robot.data, env.h.objects["cube"].data
    _refresh(env)
    good_pose = cube.root_pose_w.torch.copy()
    env._hold_q = start = data.joint_pos.torch.copy() - 0.1           # reset's start joints (Env.reset)
    assert not env.divergence.any() and not env._parking.parked.any()
    data.joint_vel.torch[FAULTY, 4] = 6.0 * env._joint_vel_limits[FAULTY, 4]
    data.joint_pos.torch[FAULTY] += 0.3                                      # what the blown step moved
    cube.root_pose_w.torch[FAULTY, 0] += 1e6
    _refresh(env)
    assert env.divergence.tolist() == [DISTANCE if i == FAULTY else 0 for i in range(N)]
    assert env._parking.parked.tolist() == [i == FAULTY for i in range(N)]
    robot_calls, cube_calls = len(env.h.robot.calls), len(env.h.objects["cube"].calls)
    ids, q = env._park()
    assert np.asarray(ids).tolist() == [FAULTY] and np.array_equal(q, start[[FAULTY]])
    writes = {name: kwargs for name, _, kwargs in env.h.robot.calls[robot_calls:]}
    assert np.array_equal(writes["write_joint_position_to_sim_index"]["position"], start[[FAULTY]])
    assert not writes["write_joint_velocity_to_sim_index"]["velocity"].any()
    cube_writes = {name: kwargs for name, _, kwargs in env.h.objects["cube"].calls[cube_calls:]}
    assert np.array_equal(cube_writes["write_root_pose_to_sim_index"]["root_pose"], good_pose[[FAULTY]])
    assert np.asarray(cube_writes["write_root_pose_to_sim_index"]["env_ids"]).tolist() == [FAULTY]  # its instance
    assert not cube_writes["write_root_velocity_to_sim_index"]["root_velocity"].any()
    robot = _franka(env)
    assert not robot._held(np.zeros((N, 7)).view(type(data.joint_pos.torch))).any()    # nothing parked this step
    robot.park((None, np.zeros((N, 1))), ids, q)
    held = robot._held(np.zeros((N, 7)).view(type(data.joint_pos.torch)))
    assert np.array_equal(held[FAULTY], start[FAULTY, :7]) and not held[np.arange(N) != FAULTY].any()
    data.joint_vel.torch[FAULTY] = 0.0
    cube.root_pose_w.torch[:] = good_pose
    _refresh(env)
    assert env.divergence[FAULTY] == DISTANCE                                # kept until the next episode
    env._clear_faults()
    assert not env.divergence.any() and not env._parking.parked.any()


def test_droid_joint_speed_and_a_nan_env_is_parked_without_a_divergence_verdict(monkeypatch, simulator):
    env = _droid(monkeypatch, simulator)
    env._clear_faults()
    data = env.h.robot.data
    _refresh(env)
    data.joint_vel.torch[1, 2] = -5.01 * env._joint_vel_limits[1, 2]
    data.joint_vel.torch[0, env.h.gripper_joint_id] = 900.0     # the gripper is not judged (realm.sim.divergence)
    data.joint_pos.torch[FAULTY, 0] = np.nan
    _refresh(env)
    assert env.divergence.tolist() == [0, JOINT_SPEED, 0, 0]                 # the NaN env is PHYSICS_NAN's
    assert env._parking.parked.tolist() == [False, True, True, False]        # both parked


def test_droid_read_states_packs_joint_velocities_into_its_one_transfer(monkeypatch, simulator):
    """No new simulator query per step: the state read is still one packed transfer, now with the robot's
    ``joint_vel`` (a buffer Isaac Lab refreshes at every scene.update; DroidController reads it every substep)."""
    import realm.environments.env as env_module

    reader = _droid(monkeypatch, simulator).reader
    packs = []
    monkeypatch.setattr(env_module, "snapshot_tensors", lambda fields, dtype=None: packs.append(list(fields)) or
                        {k: np.array(v, np.float64) for k, v in fields.items()})
    reader._contact_tensors = lambda: (np.zeros((N, 2)), np.zeros(N), None, np.zeros(N, bool), np.zeros(N, bool))
    journal = []
    reader.h.robot.journal_into(journal, "robot")
    reader._read_states()
    assert len(packs) == 1 and packs[0][:4] == ["body_pos", "body_quat", "joint_pos", "joint_vel"]
    assert sorted(member for _, member in journal) == ["data.body_link_pos_w", "data.body_link_quat_w",
                                                       "data.joint_pos", "data.joint_vel"]


# ----- the shared robots' env (recording fakes) --------------------------------------------------------------

@pytest.fixture
def shared_env(monkeypatch):
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    env, _ = harness.build(monkeypatch, module, journal, "G1/put_fruit_on_plate", family="physx", run_ids=(0, 1, 2))
    env.reset()
    return env, journal, harness


@needs_shared
def test_shared_env_diverges_parks_and_writes_only_the_parked_env(shared_env):
    env, journal, harness = shared_env
    env.step(harness.actions(env), render=False, passes=1)
    assert not env.divergence.any()
    start = env._hold_q.copy()                                           # reset's written joints
    apple = env.scene[env.objects["apple"].key]
    good_apple = apple.data.root_pose_w.torch.copy()
    arm, hand = env._arm_ids[0], env._finger_ids[0]
    env.art.data.joint_vel.torch[0, hand] = 50.0 * env._joint_vel_limits[0, hand]   # a hand joint: not judged
    env.art.data.joint_vel.torch[1, arm] = 6.0 * env._joint_vel_limits[1, arm]
    apple.data.root_pose_w.torch[2, 2] += 30.0
    journal.clear()
    env.step(harness.actions(env), render=False, passes=1)
    assert env.divergence.tolist() == [0, JOINT_SPEED, DISTANCE]
    # parked in the step whose read found them (DROID's order, d2b): held and forwarded after the read
    assert ("sim", "forward") in journal
    assert journal.index(("sim", "forward")) > journal.index(("robot", "write_joint_position_to_sim_index"))
    journal.clear()
    calls = len(env.art.calls)
    env.step(harness.actions(env), render=False, passes=1)
    robot = [(name, kwargs) for name, _, kwargs in env.art.calls[calls:]]
    position = next(kw for name, kw in robot if name == "write_joint_position_to_sim_index")
    assert np.asarray(position["env_ids"]).tolist() == [1, 2]
    assert np.array_equal(position["position"], start[[1, 2]])
    target = next(kw for name, kw in robot if name == "set_joint_position_target_index")["target"]
    assert np.array_equal(np.asarray(target)[[1, 2]], start[[1, 2]])
    pose = next(kw for name, _, kw in apple.calls[::-1] if name == "write_root_pose_to_sim_index")
    assert np.asarray(pose["env_ids"]).tolist() == [1, 2]
    assert np.array_equal(pose["root_pose"], good_apple[[1, 2]])
    # the reset writes the scene back (the fakes' data do not follow writes): its settled read judges nothing
    apple.data.root_pose_w.torch[:] = good_apple
    env.art.data.joint_vel.torch[:] = 0.0
    env.reset()
    assert not env.divergence.any() and not env._parking.parked.any()


def test_droid_step_parks_a_newly_faulted_env_and_syncs_poses_before_the_capture(monkeypatch, simulator):
    """The step reads the state before it renders; an env parked by that read is written back and the transforms
    synced (``sim.forward``) before any env's frame is captured; a step that parks nothing new pays no sync. DROID's
    score is host-only (the scorer's snapshot is the read's host copy): it follows the read (one order for both robots, d2b)."""
    from types import SimpleNamespace

    env = _droid(monkeypatch, simulator)
    env._clear_faults()
    calls = []
    robot = env.drive = _franka(env)
    robot.definition, robot.num_envs, robot.ee_control, robot._ee_command = env.definition, N, False, None
    robot._torch = SimpleNamespace(tensor=lambda x, **_: np.asarray(x, np.float32), float32=np.float32,
                                   as_tensor=lambda x, **_: np.asarray(x, np.float32).view(FakeTensor))
    env.h.preset, env.h.cameras = SimpleNamespace(slews_targets=False), {"external_0": None}
    env.h.robot.set_joint_position_target_index = lambda **_: None
    env.h.sim = SimpleNamespace(forward=lambda: calls.append("forward"))
    monkeypatch.setattr(env, "_physics", lambda render=False, passes=1: calls.append("physics"))
    monkeypatch.setattr(env, "_capture", lambda passes: calls.append("render"))
    monkeypatch.setattr(env.reader.scorer, "update", lambda snapshot: calls.append("score") or np.zeros(N))
    monkeypatch.setattr(env.reader, "observe", lambda render: None)
    monkeypatch.setattr(env, "_park", lambda: calls.append("park") or (np.array([FAULTY]), np.zeros((1, 8))))
    script = iter([np.arange(N) == FAULTY, np.zeros(N, bool)])

    def read():
        calls.append("read")
        env._parked_now = next(script)
        env._parking.parked = env._parking.parked | env._parked_now
    monkeypatch.setattr(env, "_read", read)
    actions = np.zeros((N, 8))
    env.step(actions, render=True)
    assert calls == ["physics", "read", "score", "park", "forward", "render"]
    calls.clear()
    env.step(actions, render=True)              # parked since the last step: held before physics, no sync
    assert calls == ["park", "physics", "read", "score", "render"]


@needs_shared
def test_shared_env_parks_an_articulated_object_at_its_last_good_joints(shared_env, monkeypatch):
    """The parked joint write is DROID's on the shared robots too (d2b, A47.1): the packed read carries an articulated
    object's joint positions, and parking writes the last good ones back with zero joint velocities, to the parked
    env only."""
    from realm.sim.scene_object import SceneObject
    from tests.fakes.sim_data import FakeProxyArray

    env, journal, harness = shared_env
    monkeypatch.setattr(SceneObject, "is_articulation", property(lambda obj: obj.name == "plate"))
    plate = env.scene[env.objects["plate"].key]
    good = np.arange(6, dtype=np.float64).reshape(3, 2) * 0.1
    plate.data.joint_pos = FakeProxyArray(good.copy())
    env.step(harness.actions(env), render=False, passes=1)
    assert ("plate", "data.joint_pos") in journal                                     # in the packed read
    plate.data.joint_pos.torch[:] = 9.0                                                # moved in the faulting step
    env.scene[env.objects["apple"].key].data.root_pose_w.torch[2, 2] += 30.0           # env 2 diverges
    calls = len(plate.calls)
    env.step(harness.actions(env), render=False, passes=1)
    assert env._parking.parked.tolist() == [False, False, True]
    writes = {name: kwargs for name, _, kwargs in plate.calls[calls:]}
    assert np.asarray(writes["write_joint_position_to_sim_index"]["env_ids"]).tolist() == [2]
    assert np.array_equal(writes["write_joint_position_to_sim_index"]["position"], good[[2]])
    assert not np.asarray(writes["write_joint_velocity_to_sim_index"]["velocity"]).any()
