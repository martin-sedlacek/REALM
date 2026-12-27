"""The driver's Timings object is the one its environment measures with from construction on.

The DROID env hands it to ``DroidController`` and the shared env to its scorer at construction, so a driver that
replaced ``env.timings`` afterwards lost their ``control_*`` / ``score_*`` buckets. The scripted environments of
tests/test_driver_replay.py stand in, each with a part that keeps the object it saw at construction.
"""
from __future__ import annotations

import json

import realm.run.eval as droid_driver
from realm.assets.catalog import Catalog
from realm.environments.planner import build_plan
from realm.common.performance import Timings
from realm.sim.presets import resolve_preset
from tests.test_driver_replay import FakeRealmEnv, droid_runner


class TimedRealmEnv(FakeRealmEnv):
    "As ``droid_env``: ``timings`` or its own; the controller keeps what it was given."

    def __init__(self, plan, preset, cameras, device, perf=(), timings=None, **kwargs):
        super().__init__(plan, preset, cameras, device, perf, **kwargs)
        self.timings = Timings.from_perf(perf) if timings is None else timings
        self.controller_timings = self.timings

    def step(self, actions, render, passes, ended=None):
        with self.controller_timings.measure("control_effort"):
            return super().step(actions, render, passes)


def _phases(root):
    return json.loads((root / "performance.json").read_text())["phases"]


def test_droid_control_buckets_reach_performance_json(monkeypatch, tmp_path):
    run = droid_runner(monkeypatch)
    monkeypatch.setattr(droid_driver, "_import_stack",
                        lambda: (Catalog, TimedRealmEnv, build_plan, resolve_preset, lambda catalog: lambda spec: 1))
    run(tmp_path, repeats=4, num_envs=2, no_record=True, perf=("profile",))
    phases = _phases(tmp_path)
    assert phases["control_effort"]["calls"] > 0
