"""R3.4's GPU fidelity shim (tooling/render/rod_shim.py), host only: importing it patches nothing; its debug-policy
wrapper queries at the horizon's steps and keeps the first ``horizon`` rows (8, 16, 32); its step wrapper records the
physics state on rendered steps only; the comparison passes on the noise floor and equal physics, and fails otherwise."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from tooling.render import rod_shim as R

STEPS = 160


def test_import_patches_nothing():
    """Importing the shim installs no import hook and leaves the debug adapter as REALM defines it; the env module
    (simulator imports, not importable on the host) is only ever wrapped through the hook :func:`R.run` installs."""
    from realm.inference import client as C

    assert C._DebugAdapter.infer.__qualname__ == "_DebugAdapter.infer"
    assert C._DebugAdapter.__init__.__qualname__ == "_DebugAdapter.__init__"
    assert not any(type(f).__module__ == R.__name__ for f in sys.meta_path)
    assert set(R.PATCHES) == {"realm.inference.client", "realm.environments.env"}


def _client(tmp_path, horizon, num_envs=4, wiggle=True):
    from realm.inference.client import _DebugAdapter

    rec = R.Recorder(None, tmp_path / "frames", wiggle, horizon, num_envs)
    module = types.SimpleNamespace(_DebugAdapter=type("A", (_DebugAdapter,), {}))
    R.patch_client(module, rec)
    return rec, [module._DebugAdapter(None, None) for _ in range(num_envs)]


@pytest.mark.parametrize("horizon", [8, 16, 32])
def test_debug_policy_queries_at_the_horizon(tmp_path, horizon):
    from realm.inference.client import _DebugAdapter

    infer0 = _DebugAdapter.infer
    rec, adapters = _client(tmp_path, horizon)
    q = np.arange(7, dtype=float) / 10
    img = np.zeros((4, 4, 3), np.uint8)
    for _env, a in enumerate(adapters):
        executed = []
        while len(executed) < STEPS:
            chunk = a.infer("p", img, img, img, q, 0.0)
            assert chunk.shape == (horizon, 8)          # 1024 rows answered, the first ``horizon`` kept
            executed += list(chunk)
        executed = np.array(executed[:STEPS])
        want = np.r_[q, 1.0]
        for t in (0, 5, horizon, STEPS - 1):            # the sweep is a function of the policy step only
            np.testing.assert_allclose(executed[t], R.sweep(want, t))
    saved = sorted(p.name for p in (tmp_path / "frames").glob("q*.npz"))
    steps = R.query_steps(STEPS, horizon)
    assert steps == list(range(0, STEPS, horizon)) and len(steps) == -(-STEPS // horizon)
    assert saved == sorted(f"q{t:04d}_e{e}.npz" for t in steps for e in (0, 3))   # envs 0 and N-1 only
    assert _DebugAdapter.infer is infer0                 # the real class is untouched


def test_env_step_records_physics_state_on_rendered_steps_only(tmp_path):
    class Env:
        t = 0

        def step(self, actions, render=False, passes=1, ended=None):
            self.t += 1
            return ("result", render, passes)

        def object_poses(self):
            return [{"cube": (np.array([i, 0, self.t], float), np.array([0, 0, 0, 1.0]))} for i in range(2)]

    rec = R.Recorder(str(tmp_path / "rod" / "steps.jsonl"), tmp_path / "frames", False, 8, 2)
    R.patch_env(types.SimpleNamespace(Env=Env), rec)
    env = Env()
    for t in range(16):
        assert env.step(None, render=(t + 1) % 8 == 0, passes=2) == ("result", (t + 1) % 8 == 0, 2)
    assert sorted(p.name for p in (tmp_path / "frames").glob("s*.npz")) == ["s0008.npz", "s0016.npz"]
    s = np.load(tmp_path / "frames" / "s0016.npz")
    assert s["pos"].shape == (2, 1, 3) and s["pos"][1, 0, 0] == 1 and s["pos"][0, 0, 2] == 16
    assert len((tmp_path / "rod" / "steps.jsonl").read_text().splitlines()) == 16


def _run(root, name, noise=0.0, shift=0.0, outcome="REACH"):
    frames = root / name / "rod" / "frames"
    frames.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for t in (0, 8, 16):
        base = np.full((4, 4, 3), 100, np.uint8) + (rng.integers(0, 2, (4, 4, 3)) * noise).astype(np.uint8)
        np.savez(frames / f"q{t:04d}_e0.npz", base=base, wrist=base, q=np.zeros(7) + shift)
        np.savez(frames / f"s{t:04d}.npz", pos=np.zeros((2, 1, 3)) + shift, quat=np.zeros((2, 1, 4)), names=["c"])
    reports = root / name / "run" / "reports"
    reports.mkdir(parents=True)
    (reports / "r.csv").write_text(f"run_id,stage,binary_SR\n0,{outcome},0.0\n")
    return root / name


def test_compare_passes_on_the_floor_and_equal_physics(tmp_path):
    every, every2 = _run(tmp_path, "every"), _run(tmp_path, "every2", noise=3)
    assert R.compare(every, every2, _run(tmp_path, "od", noise=2), "physx")["verdict"] == "pass"
    assert R.compare(every, every2, _run(tmp_path, "od_noisy", noise=9), "physx")["verdict"] == "fail"
    moved = R.compare(every, every2, _run(tmp_path, "od_moved", noise=2, shift=1e-9), "physx")
    assert moved["verdict"] == "fail" and not moved["physics_equal"]
    # Newton: physics by outcomes, not by bits
    assert R.compare(every, every2, _run(tmp_path, "od_newton", noise=2, shift=1e-3), "newton")["verdict"] == "pass"
    assert R.compare(every, every2, _run(tmp_path, "od_other", outcome="GRASP"), "newton")["verdict"] == "fail"
