"""``realm.run.wave.run_wave`` on a scripted environment (``tests/fakes/wave_env.FakeWaveEnv``), and DROID's pieces
for it in ``realm.run.rollout`` against what they replace."""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from realm.inference.utils import extract_from_obs
from realm.results.metrics import EpisodeMetrics
from realm.run.rollout import DroidReads, binarize_gripper, droid_commands
from realm.sim.render_schedule import RenderSchedule
from realm.run.wave import EnvWave, StageProgress, StepResult, WaveConfig, WaveSinks, run_wave
from tests.fakes.wave_env import FakeWaveEnv

N, STAGES = 3, ("reach", "grasp", "place")


def _obs(step, nonfinite=()):
    state = np.full((N, 4), float(step)) + np.arange(N)[:, None]
    state[list(nonfinite)] = np.nan
    return {"state": state}


def _script(steps, success_at, nonfinite_from=None):
    out = []
    for t in range(1, steps + 1):
        stages = np.array([[t >= 1, t >= 2 + i, t >= success_at.get(i, 99)] for i in range(N)])
        blown = [nonfinite_from[0]] if nonfinite_from and t >= nonfinite_from[1] else []
        out.append(StepResult(_obs(t, blown) if t % 2 == 0 else None, stages, stages[:, -1]))
    return out


class Reads:
    "Shared-engine-like reads over the scripted env; records what it was asked."

    def __init__(self, env):
        self.env, self.status_calls, self.filmed = env, [], []

    def state(self, obs):
        return obs["state"]

    def hands(self, active):
        return np.full((N, 3), float(len(self.env.actions)))

    def contacts(self, active):
        flags = self.env.collision_flags()
        return None if flags is None else (flags, None)

    def status(self, active):
        self.status_calls.append(len(self.env.actions))
        return np.zeros(N, bool), np.zeros(N, bool)

    def unrendered(self, obs):
        return dict(obs, state=_obs(len(self.env.actions))["state"])

    def held(self, obs, blown):
        return dict(obs, state=np.where(blown[:, None], 0.0, obs["state"]))

    def faults(self):
        return None

    def blanked(self):
        return self.env.blanked[len(self.env.actions)] if getattr(self.env, "blanked", None) else None

    def diverged(self):
        script = getattr(self.env, "diverged", None)
        return script[len(self.env.actions)] if script else np.zeros(N, np.int8)

    def placed_fraction(self):
        return np.full(N, 0.5)

    def film(self, recorder, obs, i):
        recorder.append((len(self.env.actions), i))


class Policy:
    "Two-step chunks; records the masks it is handed."

    def __init__(self):
        self.calls, self._left = [], 0

    def act(self, obs, active=None, hold=None):
        self.calls.append(None if active is None else active.copy())
        self._left = 1 if self._left == 0 else 0
        return np.array(obs["state"], float) + 1.0

    def steps_to_query(self):
        return self._left + 1


def _run(env, config, recorders=None, record_every=None, fixed_cadence=True):
    reads = Reads(env)
    sinks = WaveSinks(EpisodeMetrics(N, 0.1), StageProgress(STAGES, N), reads,
                      RenderSchedule(2, record_every, fixed_cadence=fixed_cadence), recorders or [None] * N)
    return run_wave(env, Policy(), config, sinks), reads


def test_finished_envs_are_held_and_the_wave_stops_when_all_finish():
    env = FakeWaveEnv(_script(12, {0: 3, 1: 5, 2: 4}), STAGES, reset_obs=_obs(0))
    hold = np.full((N, 4), -7.0)
    run, _ = _run(env, WaveConfig([10, 11, 12], 12, hold=hold))
    assert run.steps == 5 and run.done.all() and run.lengths.tolist() == [3, 5, 4]
    np.testing.assert_array_equal(env.actions[4][0], env.actions[2][0])   # env 0 repeats its last command
    assert run.progress.timestamps[1] == {"reach": 0, "grasp": 2, "place": 4}
    np.testing.assert_array_equal(run.trajectory("qpos", 0), np.stack([_obs(t)["state"][0] for t in range(3)]))
    assert run.placed_at_end.tolist() == [0.5] * N


def test_render_requests_follow_the_policy_and_unrendered_steps_keep_the_last_images():
    env = FakeWaveEnv(_script(6, {}), STAGES, reset_obs=_obs(0))
    _run(env, WaveConfig([0, 1, 2], 6))
    assert [c[1] for c in env.calls if c[0] == "step"] == [False, True] * 3
    assert [c[2] for c in env.calls if c[0] == "step"] == [1, 2] * 3


def test_skipped_envs_never_act_and_are_not_recorded():
    env = FakeWaveEnv(_script(4, {}), STAGES, reset_obs=_obs(0))
    hold = np.full((N, 4), -7.0)
    run, _ = _run(env, WaveConfig([0, 1, 2], 4, skip=[True, False, False], hold=hold))
    assert run.lengths.tolist() == [0, 4, 4]
    assert all(np.array_equal(a[0], hold[0]) for a in env.actions)


def test_a_nonfinite_world_is_held_its_state_hidden_and_it_ends_blown(capsys):
    env = FakeWaveEnv(_script(8, {0: 7}, nonfinite_from=(2, 4)), STAGES, reset_obs=_obs(0))
    run, _ = _run(env, WaveConfig([5, 6, 7], 8, hold=np.zeros((N, 4))))
    assert run.blown.tolist() == [False, False, True] and run.lengths[2] == 3
    assert "PHYSICS_NAN step 3 run_ids [7]" in capsys.readouterr().out
    assert all(np.isfinite(a).all() for a in env.actions)
    np.testing.assert_array_equal(env.actions[5][2], env.actions[3][2])


def test_a_world_the_reset_left_nonfinite_ends_blown_before_the_policy_sees_it(capsys):
    env = FakeWaveEnv(_script(4, {}), STAGES, reset_obs=_obs(0, nonfinite=[1]))
    policy = Policy()
    reads = Reads(env)
    sinks = WaveSinks(EpisodeMetrics(N, 0.1), StageProgress(STAGES, N), reads,
                      RenderSchedule(2, None, fixed_cadence=True), [None] * N)
    run = run_wave(env, policy, WaveConfig([5, 6, 7], 4, hold=np.zeros((N, 4))), sinks)
    assert run.blown.tolist() == [False, True, False] and run.lengths.tolist() == [4, 0, 4]
    assert "PHYSICS_NAN step reset run_ids [6]" in capsys.readouterr().out
    assert all(np.isfinite(a).all() for a in env.actions) and not policy.calls[0][1]


def test_status_is_read_after_each_step_and_qpos_before_it():
    "Both engines: grasps, contacts and hands of the state step t produced; qpos of the one shown."
    env = FakeWaveEnv(_script(3, {}), STAGES, reset_obs=_obs(0))
    run, reads = _run(env, WaveConfig([0, 1, 2], 3))
    assert reads.status_calls == [1, 2, 3]
    np.testing.assert_array_equal(run.trajectory("hands", 0)[:, 0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(run.trajectory("qpos", 0)[:, 0], [0.0, 1.0, 2.0])


def test_query_inactive_hands_the_policy_no_mask():
    env = FakeWaveEnv(_script(3, {}), STAGES, reset_obs=_obs(0))
    reads = Reads(env)
    policy = Policy()
    sinks = WaveSinks(EpisodeMetrics(N, 0.1), StageProgress(STAGES, N), reads, RenderSchedule(2), [None] * N)
    run_wave(env, policy, WaveConfig([0, 1, 2], 3, hold=np.zeros((N, 4)), query_inactive=True), sinks)
    assert policy.calls == [None] * 3


def test_the_schedule_films_after_the_step_on_its_cadence_or_each_fresh_frame_the_policy_is_shown():
    env = FakeWaveEnv(_script(4, {}), STAGES, reset_obs=_obs(0))
    frames = [[], [], []]
    _run(env, WaveConfig([0, 1, 2], 4), recorders=frames, record_every=2)
    assert frames[0] == [(1, 0), (3, 0)]
    env = FakeWaveEnv(_script(4, {}), STAGES, reset_obs=_obs(0))
    frames = [[], None, []]
    _run(env, WaveConfig([0, 1, 2], 4), recorders=frames, fixed_cadence=False)   # DROID's rule
    assert frames[0] == [(0, 0), (2, 0)] and frames[2] == [(0, 2), (2, 2)]   # the reset frame, then each render


def test_stage_progress_keeps_each_stage_s_first_step_of_active_envs_only():
    "Both engines: ``{stage: first step}``; two stages passed on one step share it; an inactive env's are dropped."
    progress = StageProgress(("a", "b", "c"), 2)
    for step, rows in enumerate([((1, 0, 0), (1, 0, 0)), ((1, 1, 1), (1, 1, 0)), ((1, 1, 1), (1, 1, 1))]):
        stages = np.array(rows, bool)
        success = progress.update(step, StepResult(None, stages, stages[:, -1]), np.array([True, step < 2]))
    assert progress.timestamps == [{"a": 0, "b": 1, "c": 1}, {"a": 0, "b": 1}]
    assert success.tolist() == [True, True]          # the env's own; EpisodeMetrics.finished masks the inactive


@pytest.mark.parametrize("inverted", [False, True])
def test_droid_commands_binarise_each_row_as_before(inverted):
    rng = np.random.default_rng(0)
    actions = rng.random((6, 8)).astype(np.float32)
    actions[0, -1], actions[1, -1] = 0.5, np.nan
    expected = []
    for action in actions:
        command = np.array(action, dtype=np.float64, copy=True)
        command[-1] = binarize_gripper(action[-1], inverted)
        expected.append(command)
    np.testing.assert_array_equal(droid_commands(actions, inverted), np.stack(expected))


def test_droid_state_is_what_extract_from_obs_gives_each_env():
    from realm.environments.spec import Observation

    rng = np.random.default_rng(1)
    image = np.zeros((2, 4, 4, 3), np.uint8)
    obs = Observation(base_im=image, base_im_second=None, wrist_im=image, joint_pos=rng.normal(size=(2, 7)),
                      gripper=np.array([1.3, 0.2]), ee_pos=np.zeros((2, 3)), ee_quat=np.zeros((2, 4)),
                      images_fresh=True)
    reads = DroidReads(SimpleNamespace(plan=SimpleNamespace(num_envs=2), definition=SimpleNamespace(name="DROID")))
    for i in range(2):
        *_, robot_state, gripper_state = extract_from_obs(obs.member(i))
        np.testing.assert_array_equal(reads.state(obs)[i], np.r_[robot_state, gripper_state])


def _droid_reader():
    "``DroidWaveLogic`` (the reader's host half) whose per-env reads are scripted and recorded in ``reads[i]``."
    from realm.environments.env_logic import DroidWaveLogic

    class Reader(DroidWaveLogic):
        def poses_of(self, i):
            self.reads[i].append("object_poses")
            return {"main": i}

        def contact_pair(self, i):
            self.reads[i].append("check_collisions")
            return i == 1, False

    reader = Reader()
    reader.num_envs, reader.reads = 2, [[], []]
    reader._env_force = np.array([4.0, 2.5])   # what the last state read assembled (``_assemble_states``)
    return reader


class _DroidEnv:
    """The one env's DROID face (``realm.environments.env.Env``): its per-env reads through the reader's host half
    (``DroidWaveLogic.object_poses`` / ``collision_flags``); the step's stages and success from its scorer."""
    plan = SimpleNamespace(num_envs=2)
    num_envs, control_hz, sent = 2, 15.0, None

    def __init__(self, stage_names=("reach", "grasp")):
        self.reader = _droid_reader()
        self.reads = self.reader.reads
        self.stage_names = stage_names

    def contact_pair(self, i):
        return self.reader.contact_pair(i)

    def object_poses(self):
        return self.reader.object_poses()

    def collision_flags(self, active=None):
        return self.reader.collision_flags(active)

    def collision_read(self, active=None):
        return self.reader.collision_read(active)

    def step(self, actions, render, passes, ended=None):
        self.sent = (actions, render, passes)
        done = np.arange(len(self.stage_names)) < np.array([[1], [len(self.stage_names)]])
        return StepResult("obs", done, np.array([0.5, 1.0]) >= 1.0)


def test_the_droid_wave_maps_commands_and_reads_only_the_envs_it_needs():
    env = _DroidEnv()
    wave = EnvWave(env, 3, partial(droid_commands, inverted=True), render=False)
    result = wave.step(np.array([[0.1] * 8, [0.9] * 8]), True, 2)
    assert env.sent[1:] == (False, 2) and env.sent[0][:, -1].tolist() == [1.0, -1.0]
    assert wave.stage_names == ("reach", "grasp")
    assert result.success.tolist() == [False, True] and result.stages.tolist() == [[True, False], [True, True]]
    poses = wave.object_poses()
    assert poses[1] == {"main": 1} and env.reads[0] == []                # read per env, when used
    assert wave.collision_flags(np.array([False, True])).tolist() == [[False, False], [True, False]]
    assert env.reads[0] == [] and env.reads[1] == ["object_poses", "check_collisions"]
    assert wave.collision_flags().tolist() == [[False, False], [True, False]]
    flags, env_force = DroidReads(env).contacts(np.array([True, False]))
    assert flags.tolist() == [[False, False], [False, False]] and env_force.tolist() == [4.0, 0.0]


def test_the_wave_takes_the_stages_of_a_mixed_wave_from_its_env():
    names = ("reach", "grasp", "stack", "place")
    wave = EnvWave(_DroidEnv(names), 3)
    assert wave.stage_names == names and wave.step(np.full((2, 8), 0.9), False, 1).stages.shape == (2, 4)


def test_stage_flags_of_a_mixed_wave_follow_each_env_s_own_ladder():
    from realm.environments.scoring import droid_scorer
    from realm.environments.env_logic import task_progressions

    types, ladders = ["pick", "stack", "pick", "put"], task_progressions()
    scorer = droid_scorer(types, ladders, [False, True, False, True])
    scorer.reset()
    names, done = scorer.flags()
    assert names[:2] == ("REACH", "GRASP") and len(names) == len(set(names)) and not done.any()
    for _rows, _, group in scorer.groups:
        group.ladder.done[:] = True
    names, done = scorer.flags()
    for i, task_type in enumerate(types):
        assert [stage for stage, passed in zip(names, done[i]) if passed] == list(ladders[task_type])


def test_an_env_whose_views_stay_blank_ends_blank_frames_and_the_wave_goes_on(capsys):
    "One env of N is blanked by its step 1 (the env's check_blank result): it ends BLANK_FRAMES, the others run on."
    env = FakeWaveEnv(_script(6, {}), STAGES, reset_obs=_obs(0))
    env.blanked = [None, None, np.array([False, True, False]), np.array([False, True, False]),
                   np.array([False, True, False]), np.array([False, True, False]), None]
    run, _ = _run(env, WaveConfig([20, 21, 22], 6, hold=np.full((N, 4), -7.0)))
    assert run.blanked.tolist() == [False, True, False] and not run.blown.any()
    assert run.lengths.tolist() == [6, 1, 6] and run.steps == 6
    assert "BLANK_FRAMES step 1 run_ids [21]" in capsys.readouterr().out
    assert all(np.array_equal(a[1], env.actions[1][1]) for a in env.actions[2:])    # held: its last command
    assert "grasp" not in run.progress.timestamps[1]          # nothing is recorded after it ended



def _schedule_rows(schedule, steps, query_every):
    out = []
    for step in range(steps):
        render, passes = schedule.schedule((step + 1) % query_every == 0)
        out.append((render, passes, schedule.film, schedule.films_shown))
    return out


def test_fixed_cadence_films_every_nth_step_only():
    "DROID's --video_every: the fixed-cadence film rule."
    rows = _schedule_rows(RenderSchedule(2, 3, fixed_cadence=True), 12, query_every=4)
    assert [i for i, r in enumerate(rows) if r[2]] == [0, 3, 6, 9]
    assert not any(r[3] for r in rows)                 # no shown-frame filming on the fixed cadence
    assert all(r[0] for r in rows if r[2])             # a film step renders
    assert [r[1] for i, r in enumerate(rows) if (i + 1) % 4 == 0] == [2, 2, 2]   # query steps keep their passes


def test_default_schedule_is_unchanged_by_the_fixed_rule():
    "video_every None: DROID's 1.5.0 call (record_every = max_render_interval, shown frames filmed)."
    rows = _schedule_rows(RenderSchedule(2, 8), 20, query_every=4)
    assert not any(r[2] for r in rows)
    assert [i for i, r in enumerate(rows) if r[0]] == [3, 7, 11, 15, 19]
