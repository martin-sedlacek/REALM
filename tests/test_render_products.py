"""Renderer history on a rebind (realm.sim.render_products) and the fresh-build fall-back of
``realm.run.eval._DroidRun._scene``: host only, renderers and environments faked."""
from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from realm.run import eval as realm_eval
from realm.run.run_config import RunConfig
from realm.sim.render_products import PINNED_VERSIONS, RebindRefused, installed_versions, reset_render_history

ROOT = Path(__file__).resolve().parents[1]


def _scene(journal, fail=False):
    """(sim, cameras): two cameras sharing one renderer config's backend, a third on another config."""
    def renderer(name):
        def reset(time):
            journal.append((name, time))
            if fail:
                raise RuntimeError("renderer gone")
        return SimpleNamespace(backend=SimpleNamespace(renderer=SimpleNamespace(reset=reset)))

    backends = {"rgb": renderer("rgb"), "depth": renderer("depth")}
    sim = SimpleNamespace(get_or_create_backend=lambda cfg: backends[cfg])
    cameras = {name: SimpleNamespace(cfg=SimpleNamespace(renderer_cfg=cfg))
               for name, cfg in (("external_0", "rgb"), ("wrist", "rgb"), ("external_1", "depth"))}
    return sim, cameras


def test_only_a_history_keeping_renderer_is_reset_once_per_backend_on_the_pinned_versions():
    journal = []
    sim, cameras = _scene(journal)
    assert reset_render_history(sim, cameras, "isaacsim_rtx", dict(PINNED_VERSIONS)) == 0
    assert reset_render_history(sim, {}, "ovrtx", dict(PINNED_VERSIONS)) == 0
    assert journal == []
    with pytest.raises(RebindRefused, match="reset only with"):
        reset_render_history(sim, cameras, "ovrtx", dict(PINNED_VERSIONS, ovrtx="0.6.0"))
    assert journal == []                                  # refused before any reset
    assert reset_render_history(sim, cameras, "ovrtx", dict(PINNED_VERSIONS)) == 2
    assert journal == [("rgb", 0.0), ("depth", 0.0)]      # to time 0, the clock a fresh build starts at


def test_a_reset_that_raises_refuses_the_rebind():
    journal = []
    sim, cameras = _scene(journal, fail=True)
    with pytest.raises(RebindRefused, match="renderer history reset failed: RuntimeError: renderer gone"):
        reset_render_history(sim, cameras, "ovrtx", dict(PINNED_VERSIONS))


def test_installed_versions_names_every_pinned_package():
    assert set(installed_versions()) == set(PINNED_VERSIONS)


def test_nothing_in_realm_touches_a_camera_s_private_render_data():
    names = {"_render_data", "_create_buffers", "_renderer"}
    users = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "realm").rglob("*.py")
                   for node in ast.walk(ast.parse(path.read_text()))
                   if isinstance(node, ast.Attribute) and node.attr in names)
    assert users == []


class FakeEnv:
    """A RealmEnv stand-in: ``rebind`` refuses with ``refusal`` (None: rebinds)."""
    builds, refusal = [], None

    def __init__(self, plan, preset, cameras, device, perf=(), full_res=False, timings=None):
        self.built_plan, self.closed, self.rebound = plan, False, []
        FakeEnv.builds.append(plan)

    def rebind(self, plan):
        if FakeEnv.refusal is not None:
            raise RebindRefused(FakeEnv.refusal)
        self.rebound.append(plan)

    def close(self):
        self.closed = True


def _run(tmp_path):
    FakeEnv.builds, FakeEnv.refusal = [], None
    config = RunConfig(log_dir=str(tmp_path))
    return realm_eval._DroidRun(config, "task", SimpleNamespace(renderer="ovrtx", light_in_place=True), FakeEnv, [],
                                realm_eval.Timings(), start=0)


def test_a_refused_rebind_builds_the_wave_fresh_and_warns_once_per_reason(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(realm_eval, "reusable", lambda built, plan, light_in_place: True)
    run = _run(tmp_path)
    first, built, reason = run._scene("A")
    assert (built, reason) == ("built", None)
    assert run._scene("B") == (first, "rebound", None) and first.rebound == ["B"]    # rebinds by default
    FakeEnv.refusal = "camera wrist: render product rebuild failed"
    with caplog.at_level(logging.WARNING, logger="realm"):
        second, built, reason = run._scene("C")
        third = run._scene("D")[0]
    assert (built, reason) == ("built", FakeEnv.refusal)
    assert first.closed and second.closed and second is not first and third is not second
    assert FakeEnv.builds == ["A", "C", "D"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["[eval] scene reuse: building this wave fresh: camera wrist: render product rebuild failed"]


def test_fresh_scenes_builds_every_wave_and_nothing_rebinds(tmp_path, monkeypatch):
    monkeypatch.setattr(realm_eval, "reusable", lambda built, plan, light_in_place: True)
    run = _run(tmp_path)
    run.config = RunConfig(log_dir=str(tmp_path), fresh_scenes=True)
    first = run._scene("A")[0]
    assert run._scene("B")[1] == "built" and first.closed and first.rebound == []
    assert FakeEnv.builds == ["A", "B"]
