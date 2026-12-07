"""Render on demand, the same for every embodiment (realm/sim/render_schedule.py). Host-only."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from realm.inference.chunks import HoldPolicy
from realm.inference.client import PolicyChunks
from realm.sim.render_schedule import RENDER_SCHEDULE, RESET_PASSES, RenderSchedule, films, render_decision as decide

ROOT = Path(__file__).resolve().parents[1]


class VariableChunks:
    "steps_to_query like ChunkClient: actions left after this step's, plus one; chunk lengths vary."

    def __init__(self, lengths):
        self.lengths, self.left = list(lengths), 0

    def act(self, obs):
        if self.left == 0:
            self.left = self.lengths.pop(0)
        self.left -= 1

    def steps_to_query(self):
        return self.left + 1


def rendered_steps(policy, steps, passes=2, film_every=None):
    "The shared engine's schedule (shared_eval._run_wave): fixed-cadence video frames."
    schedule, out = RenderSchedule(passes, film_every, fixed_cadence=True, every_step=passes < 0), []
    for t in range(steps):
        policy.act({"prompt": ["hold", "hold"]})
        render, n = schedule.schedule(policy.steps_to_query() == 1)
        assert schedule.film == films(t, film_every)
        if render:
            out.append((t, n))
    return out


@pytest.mark.parametrize("horizon", [1, 4, 8, 32])
def test_debug_hold_policy_renders_once_per_chunk(horizon):
    policy = HoldPolicy(np.zeros((2, 16)), horizon)
    steps = rendered_steps(policy, 4 * horizon)
    # the last step of each chunk renders: its observation feeds the next query
    assert steps == [(k * horizon + horizon - 1, 2) for k in range(4)]
    policy.reset()
    assert policy.steps_to_query() == 1


def test_variable_chunk_lengths_render_exactly_at_each_query():
    steps = rendered_steps(VariableChunks([3, 5, 2, 1, 4]), 15)
    assert [t for t, _ in steps] == [2, 7, 9, 10, 14]
    assert all(n == 2 for _, n in steps)


def test_recording_adds_single_pass_frames_between_queries():
    steps = rendered_steps(VariableChunks([8, 8]), 16, film_every=3)
    assert steps == [(0, 1), (3, 1), (6, 1), (7, 2), (9, 1), (12, 1), (15, 2)]


def test_every_step_and_no_cameras():
    assert decide(False, False, True, 2, every_step=True) == (True, 1)
    assert decide(True, True, False, 2) == (False, 1)
    assert films(0, None) is False and films(6, 3) is True and films(7, 3) is False


def test_droid_schedule_follows_the_action_buffer_whatever_the_horizon():
    for horizon in (1, 5, 8, 32):
        chunks, s, renders = PolicyChunks([], 1, horizon), RenderSchedule(2), []
        for t in range(3 * horizon):
            if chunks.needs():   # step_commands: query, queue the chunk
                chunks.push(0, np.zeros((1024, 8)))
            chunks.pop(0)
            render, n = s.schedule(chunks.steps_to_query() == 1)
            if render:
                renders.append(t)
        assert renders == [k * horizon + horizon - 1 for k in range(3)]


def _calls(path, func):
    tree = ast.parse((ROOT / path).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func)
    return [ast.unparse(c) for c in ast.walk(fn) if isinstance(c, ast.Call)]


def test_first_observation_after_reset_is_rendered_converged():
    droid = _calls("realm/environments/env.py", "warmup")
    assert any("passes=RESET_PASSES" in c for c in droid)
    assert RESET_PASSES >= 2 and RENDER_SCHEDULE


def test_shared_first_observation_after_reset_is_rendered_converged(monkeypatch):
    "The shared env's reset ends with RESET_PASSES renders, each capturing every camera, before its observation."
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    env, _ = harness.build(monkeypatch, module, journal, "G1/put_fruit_on_plate")
    obs = env.reset()
    tail = journal[journal.index(("sim", "forward")):]
    rendering = [entry for entry in tail if entry[0] in ("sim", "cameras")]
    first, further = ("cameras", "update_batch", 3, 1.0 / 30), ("cameras", "update_batch", 3, 0.0)   # clock: + control dt
    assert rendering == [("sim", "forward"), ("sim", "render"), first] + [("sim", "render"), further] * (RESET_PASSES - 1)
    last_capture = max(k for k, entry in enumerate(tail) if entry[0] == "cameras")
    reads = [entry[0] for entry in tail if entry[1] == "data" and entry[0].startswith("cam_")]
    assert reads == [f"cam_{key}" for key in harness.CAMERAS] and tail.index((reads[0], "data")) > last_capture
    assert sorted(obs["images"]) == sorted(harness.CAMERAS)


def test_render_mode_is_part_of_both_resume_identities():
    source = (ROOT / "realm/run_config.py").read_text()
    assert source.count("render_schedule=RENDER_SCHEDULE") == 2   # droid_identity and shared_identity


def test_one_schedule_class_serves_both_engines():
    # DROID with --no-render_on_demand: every step renders once and its observation is fresh.
    droid = RenderSchedule(2, 8, every_step=True)
    assert all(droid.schedule(False) == (True, 1) and droid.obs_is_fresh for _ in range(5))
    # DROID films after at most `record_every` blind steps since ANY render; the shared engine films every
    # `record_every`-th step whatever rendered in between.
    droid, shared = RenderSchedule(2, 3), RenderSchedule(2, 3, fixed_cadence=True)
    queries = [False, True, False, False, False, False, False]
    assert [(droid.schedule(q)[0], droid.film, droid.films_shown) for q in queries] == \
        [(r, False, r) for r in (False, True, False, False, True, False, False)]   # DROID films what it shows
    assert [shared.schedule(q)[0] for q in queries] == [True, True, False, True, False, False, True]
