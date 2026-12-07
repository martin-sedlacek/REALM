"""Render on demand, counted (A47.1): the renders of one episode of a chunked policy, on both envs over their recording
fakes, pinned; and no render on a step whose observation feeds no query.

An episode: reset, warm-up, then ``STEPS`` control steps scheduled by ``RenderSchedule`` for a policy that queries
every ``CHUNK`` steps (no recorder), as the drivers schedule them. A render is a ``sim.render()`` or a physics step
that renders (``sim.step(render=True)``); a capture is a batched camera update. The pinned counts are those of
stage2-all ``da2c93b`` (before d2b), and d2b's ``render_in_step`` row must keep them.
"""
from __future__ import annotations

import pytest

from realm.sim.render_schedule import RESET_PASSES, RenderSchedule

CHUNK, STEPS = 8, 32
#: (renders, captures) per episode phase: reset + warm-up (WARMUP_RENDERS renders before it), then the policy's
#: steps (four queries, RESET_PASSES deep). Shared: G1D (no warm-up steps); DROID: the twin's Franka.
PINNED = {
    "shared/physx": dict(reset=(32, 2), steps=(8, 8)),
    "shared/newton": dict(reset=(32, 2), steps=(8, 8)),
    "droid/physx": dict(reset=(34, 4), steps=(8, 8)),   # d2b reset_passes: 33/3 -> 34/4
    "droid/newton": dict(reset=(34, 4), steps=(8, 8)),  # R3.4: the same counts on Newton + OVRTX
}


def renders(journal):
    "(renders, captures) in ``journal``."
    entries = [tuple(e) if not isinstance(e, str) else e for e in journal]
    n_render = sum(1 for e in entries if e[:2] == ("sim", "render") or (e[:2] == ("sim", "step") and e[2] is True))
    n_capture = sum(1 for e in entries if e[:2] == ("cameras", "update_batch"))
    return n_render, n_capture


def episode(env, journal, actions):
    "Reset (+ warm-up), then STEPS scheduled steps; {phase: (renders, captures)} and the per-step check."
    out = {}
    env.reset()
    env.warmup()
    out["reset"] = renders(journal)
    journal.clear()
    schedule = RenderSchedule(RESET_PASSES)
    total = [0, 0]
    for t in range(STEPS):
        render, passes = schedule.schedule(query_next=(t + 1) % CHUNK == 0)
        env.step(actions(env, t), render=render, passes=passes)
        n_render, n_capture = renders(journal)
        if not render:
            assert (n_render, n_capture) == (0, 0), f"step {t} renders without a query"
        else:
            assert (n_render, n_capture) == (passes, passes), f"step {t}: {n_render} renders for {passes} passes"
        total[0] += n_render
        total[1] += n_capture
        journal.clear()
    out["steps"] = tuple(total)
    return out


@pytest.mark.parametrize("family", ["physx", "newton"])
def test_shared_episode_renders_only_at_queries(monkeypatch, family):
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    task = "G1/put_fruit_on_plate" if family == "physx" else "REALM_DROID10_TWIN/pick_spoon/default.yaml"
    env, _ = harness.build(monkeypatch, module, journal, task, family=family,
                           run_ids=(0, 1) if family == "physx" else (0,))   # a twin on G1D: one env per wave
    got = episode(env, journal, lambda env, t: harness.actions(env))
    pinned = PINNED[f"shared/{family}"]
    assert got == pinned, got


@pytest.mark.parametrize("family", ["physx", "newton"])
def test_droid_episode_renders_only_at_queries(monkeypatch, family):
    from tests.fakes import droid_env as harness
    from tests.test_droid_env_order import TASK, actions

    module, journal = harness.load(monkeypatch)
    env = harness.open_env(monkeypatch, module, journal, harness.plan_of(TASK, "joint"), family)
    journal.clear()
    got = episode(env, journal, lambda env, t: actions(env, "joint", t))
    assert got == PINNED[f"droid/{family}"], got


@pytest.mark.parametrize("family", ["physx", "newton"])
@pytest.mark.parametrize("horizon", [8, 16, 32])
def test_droid_physics_steps_per_policy_step_and_query_steps(monkeypatch, family, horizon):
    """R3.4: every policy step runs the preset's decimation in physics steps (8 at 120 Hz: 15 Hz control), none of
    them rendering, and the renders fall only on the steps whose observation feeds the next query, for horizons 8, 16
    and 32 (the R3.4 GPU cells' 32 and 8)."""
    from realm.sim.presets import BUILT_IN_PRESETS, DROID_DECIMATION
    from tests.fakes import droid_env as harness
    from tests.test_droid_env_order import TASK, actions

    steps = 64
    module, journal = harness.load(monkeypatch)
    env = harness.open_env(monkeypatch, module, journal, harness.plan_of(TASK, "joint"), family)
    env.reset()
    env.warmup()
    journal.clear()
    schedule = RenderSchedule(RESET_PASSES)
    rendered = []
    for t in range(steps):
        render, passes = schedule.schedule(query_next=(t + 1) % horizon == 0)
        env.step(actions(env, "joint", t), render=render, passes=passes)
        physics = [tuple(e) for e in journal if not isinstance(e, str) and tuple(e)[:2] == ("sim", "step")]
        assert len(physics) == DROID_DECIMATION == BUILT_IN_PRESETS[family].decimation, (t, len(physics))
        assert not any(e[2] for e in physics), f"step {t}: a physics substep rendered"
        if renders(journal)[0]:
            rendered.append(t)
        journal.clear()
    assert rendered == [t for t in range(steps) if (t + 1) % horizon == 0]
    # the queries those renders feed: policy steps 0 (the reset's frame), horizon, 2 horizon, ...
    assert [0] + [t + 1 for t in rendered if t + 1 < steps] == list(range(0, steps, horizon))
