"""The solvers a preset adds through the engine registry (``realm/config/engines.yaml`` ``presets``) are reached by
name only (``realm.sim.solvers``): importing the env, the scene builders or the Newton setup loads none of them, a
run loads one when it selects its physics, its probe knobs are recorded with the engine knobs, and the CLIs offer
exactly the registry's presets.

The checks read the registry, so they hold on every tree: on one that lists no solver preset (the DROID release cut)
the solver cases are empty and the import checks still run.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from realm.robots import registry
from realm.sim import solvers

ROOT = Path(__file__).resolve().parents[1]
#: The modules that reach a solver's hooks (the env, both scene builders, the Newton setup).
IMPORTERS = ("realm.environments.env", "realm.sim.scene_builder", "realm.sim.newton_setup", "realm.sim.shared_scene")
#: Every module a solver preset names: none is loaded unless that solver runs.
SOLVER_MODULES = frozenset(module for entry in registry.solver_presets().values()
                           for module in (entry["solver"], entry["settings"], entry["builder"]))
#: Imports the modules named on the command line under the simulator stand-ins (tests/fakes/simulator.py) in a fresh
#: interpreter, then prints the ``realm`` modules loaded.
PROBE = """
import importlib, json, sys
from _pytest.monkeypatch import MonkeyPatch
from tests.fakes.simulator import stand_ins
next(stand_ins(MonkeyPatch()))
for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps(sorted(name for name in sys.modules if name.startswith("realm."))))
"""


def _loaded(*modules) -> set:
    proc = subprocess.run([sys.executable, "-c", PROBE, *modules], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return set(json.loads(proc.stdout.splitlines()[-1]))


@pytest.mark.parametrize("module", IMPORTERS)
def test_importing_a_solver_seam_loads_no_solver_module(module):
    loaded = _loaded(module)
    assert module in loaded and "realm.sim.solvers" in loaded
    assert not loaded & SOLVER_MODULES, sorted(loaded & SOLVER_MODULES)


@pytest.mark.parametrize("name", list(registry.solver_presets()))
def test_selecting_a_solver_loads_its_host_module_only(name):
    entry = registry.solver_presets()[name]
    loaded = _loaded("realm.sim.solvers", "realm.environments.env")
    assert entry["solver"] not in loaded
    probe = PROBE.replace("for name in sys.argv[1:]:\n    importlib.import_module(name)",
                          f"from realm.sim import solvers\nsolvers.module({entry['physics']!r})")
    proc = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, check=True)
    loaded = set(json.loads(proc.stdout.splitlines()[-1]))
    assert entry["solver"] in loaded and entry["builder"] not in loaded


def test_no_solver_runs_until_one_is_imported():
    assert solvers.physics() == tuple(entry["physics"] for entry in registry.solver_presets().values())
    if not any(entry["solver"] in sys.modules for entry in registry.solver_presets().values()):
        assert solvers.active() is None and solvers.world_overflow(3) is None
    assert solvers.module("newton_mjwarp") is None and solvers.module("isaacsim_physx") is None


@pytest.mark.parametrize("name", list(registry.solver_presets()))
def test_a_solvers_probe_knobs_are_recorded_with_the_engine_knobs(name):
    from realm.config.engine import EngineSettings
    from realm.sim.launcher import engine_settings_line

    knobs = registry.preset_settings(name).SETTINGS
    assert knobs.from_env({}) == knobs()
    field = next(f for f in dataclasses.fields(knobs) if f.type in ("int", int))
    env = {field.metadata["env"]: str(field.default + 1)}
    assert engine_settings_line(EngineSettings.from_env(env), env) == (
        f"[realm.sim] engine settings: NON-DEFAULT {{{field.metadata['env']!r}: {field.default + 1}}} other {{}}")
    assert engine_settings_line(EngineSettings(), {}) == "[realm.sim] engine settings: defaults"


def test_the_preset_choices_are_the_registry_presets():
    from realm import eval as realm_eval
    from realm.evaluation_cli import build_evaluation_parser
    from realm.sim import launcher, presets

    names = tuple(registry.presets())
    assert presets.PRESET_NAMES == tuple(realm_eval.SIM_PRESET_NAMES) == names
    for parser in (build_evaluation_parser(), build_evaluation_parser(vectorized=True, entry="cli_vector")):
        assert tuple(next(a.choices for a in parser._actions if "--sim_preset" in a.option_strings)) == names
    parser = argparse.ArgumentParser()
    launcher.add_args(parser)
    help_text = {a.dest: a.help for a in parser._actions}
    assert help_text["sim_preset"].startswith(" | ".join(names) + " (realm.sim.presets)")
    physics = ("isaacsim_physx", "newton_mjwarp", *solvers.physics())
    assert help_text["physics"].startswith(f"{', '.join(physics[:-1])} or {physics[-1]};")
