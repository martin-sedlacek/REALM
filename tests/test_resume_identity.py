"""``full_res`` is part of both engines' resume identity: a resume at the same resolution continues the cell, one at
another resolution is refused by name. Driven through the drivers on the scripted envs of tests/test_driver_replay.py.
"""
from __future__ import annotations

import pytest

import realm.eval as droid_driver
from tests._registered import needs_shared, shared_driver
from tests.test_driver_replay import Interrupted, _interrupt_after, droid_runner, shared_runner

DRIVERS = {"droid": (droid_runner, droid_driver, {}), "shared": (shared_runner, shared_driver(), dict(no_render=True))}
#: The engines a resume runs on: the shared one only in a tree that carries it.
ENGINES = [pytest.param(e, marks=needs_shared) if e == "shared" else e for e in sorted(DRIVERS)]


def _interrupted(engine, monkeypatch, tmp_path):
    "A cell of three rollouts in waves of two, interrupted after its first row at full_res False; its runner."
    runner, module, options = DRIVERS[engine]
    run = runner(monkeypatch)
    save = _interrupt_after(monkeypatch, module, 1)
    with pytest.raises(Interrupted):
        run(tmp_path, repeats=3, num_envs=2, no_record=True, full_res=False, **options)
    monkeypatch.setattr(module, "save_results", save)
    return lambda **kwargs: run(tmp_path, repeats=3, num_envs=2, no_record=True, resume=True, **options, **kwargs)


@pytest.mark.parametrize("engine", ENGINES)
def test_the_same_arguments_resume(engine, monkeypatch, tmp_path):
    resume = _interrupted(engine, monkeypatch, tmp_path)
    assert [int(row["run_id"]) for row in resume(full_res=False)] == [0, 1, 2]


@pytest.mark.parametrize("engine", ENGINES)
def test_another_full_res_is_refused_by_name(engine, monkeypatch, tmp_path):
    resume = _interrupted(engine, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=r"differs in full_res;"):
        resume(full_res=True)
