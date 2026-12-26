"""Action timing on the wave loop (``realm.run.wave.run_wave``), host only: DROID's 15 Hz control over 120 Hz
physics, chunk boundaries at the model horizon (no dropped, repeated or reordered action), render on demand only on
the steps whose observation feeds a query, and each query handed the frame rendered at the step before it."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.inference.client import PolicyChunks
from realm.results.metrics import EpisodeMetrics
from realm.run import rollout
from realm.sim.presets import BUILT_IN_PRESETS, DROID_DECIMATION, DROID_PHYSICS_DT
from realm.sim.render_schedule import RESET_PASSES, RenderSchedule
from realm.run.wave import StageProgress, StepResult, WaveConfig, WaveSinks, run_wave

N, STEPS = 2, 48
RESET_FRAME = -1


def test_droid_control_is_15_hz_over_120_hz_physics_on_every_preset():
    assert pytest.approx(1 / 120) == DROID_PHYSICS_DT and DROID_DECIMATION == 8
    for name in ("physx", "newton"):
        preset = BUILT_IN_PRESETS[name]
        assert preset.physics_dt * preset.decimation == pytest.approx(1 / 15), name


class Obs(dict):
    "An observation by key, with the EE pose attributes ``DroidPolicy`` reads (unused here)."
    ee_pos = ee_quat = [None] * N


class FrameEnv:
    """A wave env whose rendered observation carries the step that rendered it (``frame``); an unrendered step
    returns no observation, as the DROID env does on a step without a query."""

    def __init__(self):
        self.num_envs, self.stage_names, self.control_hz = N, ("done",), 15.0
        self.actions, self.renders = [], []

    def reset(self):
        return Obs(frame=np.full(N, RESET_FRAME), state=np.zeros((N, 1)), prompt=["p"] * N)

    def step(self, actions, render, passes, ended=None):
        t = len(self.actions)
        self.actions.append(np.array(actions, copy=True))
        self.renders.append((bool(render), int(passes)))
        obs = Obs(frame=np.full(N, t), state=np.full((N, 1), float(t)), prompt=["p"] * N) if render else None
        stages = np.zeros((N, 1), bool)
        return StepResult(obs, stages, stages[:, 0])

    def object_poses(self):
        return [{} for _ in range(N)]

    def collision_flags(self):
        return None


class Reads:
    def __init__(self, env):
        self.env = env

    def state(self, obs):
        return obs["state"]

    def hands(self, active):
        return np.zeros((N, 3))

    def contacts(self, active):
        return None

    def status(self, active):
        return np.zeros(N, bool), np.zeros(N, bool)

    def unrendered(self, obs):
        "The last rendered images (and their frame stamp) with this step's state."
        return Obs(obs, state=np.full((N, 1), float(len(self.env.actions))))

    def held(self, obs, blown):
        return obs

    def faults(self):
        return None

    def blanked(self):
        return None

    def diverged(self):
        return np.zeros(N, np.int8)


    def film(self, recorder, obs, i):
        pass


class NumberedChunks(PolicyChunks):
    """Answers query ``k`` of env ``i`` with ``rows`` actions numbered ``(k, row)`` (more rows than the horizon, as
    pi0.5 answers 10 for a horizon of 8); records the frame each query was handed."""

    def __init__(self, horizon, rows):
        super().__init__([], N, horizon)
        self.rows = rows
        self.queries = [[] for _ in range(N)]

    def infer_one(self, i, request):
        self.queries[i].append(request["frame"])
        k = len(self.queries[i]) - 1
        return np.array([[k, row, i] for row in range(self.rows)], float)


@pytest.mark.parametrize("horizon", [1, 8, 15, 16, 32])
def test_chunk_boundaries_render_on_demand_and_the_query_frame(horizon, monkeypatch):
    env = FrameEnv()
    policy = NumberedChunks(horizon, rows=max(horizon + 2, 10))
    monkeypatch.setattr(rollout, "inference_request", lambda env, i, frame, ee: {"frame": frame})
    droid = rollout.DroidPolicy(policy, SimpleNamespace(env=env, count=N, extracted=lambda obs, i: int(obs["frame"][i])))
    sinks = WaveSinks(EpisodeMetrics(N, 0.1), StageProgress(("done",), N), Reads(env),
                      RenderSchedule(RESET_PASSES), [None] * N)
    run_wave(env, droid, WaveConfig(list(range(N)), STEPS, hold=np.zeros((N, 3))), sinks)
    applied = np.stack(env.actions)                                   # (STEPS, N, 3): (query, row, env)
    for i in range(N):
        # every step applies the next row of the current chunk: no row dropped, repeated or reordered, and only
        # the first ``horizon`` rows of each answer
        expected = [(t // horizon, t % horizon, i) for t in range(STEPS)]
        assert [tuple(int(v) for v in row) for row in applied[:, i]] == expected
        # query k is made before step k * horizon, on the frame rendered at the step before it (the reset's first)
        assert policy.queries[i] == [RESET_FRAME] + [k * horizon - 1 for k in range(1, -(-STEPS // horizon))]
    # renders only on a step whose observation feeds the next query, with the schedule's passes
    renders = [t for t, (render, _) in enumerate(env.renders) if render]
    assert renders == [t for t in range(STEPS) if (t + 1) % horizon == 0]
    assert all(passes == RESET_PASSES for render, passes in env.renders if render)
