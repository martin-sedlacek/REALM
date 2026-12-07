"""The simulation presets this tree carries: ``realm/config/engines.yaml``.

``presets`` names the simulation presets the tree carries. A preset that adds a Newton solver Isaac Lab does not
build itself (:func:`solver_presets`) names its physics selector, renderer and modules: the solver's host module
(``realm.sim.solvers``), its probe knobs and its physics-config builder, each imported by name on first use, so
``realm.sim`` imports no solver the registry does not list and none the run does not select.
"""
from __future__ import annotations

import importlib
from pathlib import Path

from realm.config.io import load_yaml

ENGINES = Path(__file__).resolve().parents[1] / "config" / "engines.yaml"


def presets() -> dict:
    """The simulation presets this tree carries: ``name -> None`` (a preset Isaac Lab builds the physics of) or the
    solver entry of a preset that adds a solver (:func:`solver_presets`)."""
    data = load_yaml(ENGINES.read_text()) or {}
    listed = data.get("presets")
    if not isinstance(listed, dict) or not listed:
        raise ValueError(f"{ENGINES}: presets maps each carried preset to null or its solver entry")
    for name, entry in listed.items():
        if entry is not None and (not isinstance(entry, dict) or set(entry) != set(SOLVER_KEYS)):
            raise ValueError(f"{ENGINES}: preset {name!r} names {list(SOLVER_KEYS)}, got {entry!r}")
    return dict(listed)


#: What a preset that adds a solver names (``engines.yaml``): its Isaac Lab physics selector, its renderer, its host
#: module (options and read-backs), its probe-knob module and its physics-config builder module.
SOLVER_KEYS = ("physics", "renderer", "solver", "settings", "builder")


def solver_presets() -> dict:
    "``name -> {physics, renderer, solver, settings, builder}`` of the presets that add a solver, in registry order."
    return {name: dict(entry) for name, entry in presets().items() if entry is not None}


def _solver_entry(name: str) -> dict:
    listed = presets()
    if name not in listed:
        raise ValueError(f"this tree carries no {name!r} preset ({ENGINES}: presets lists {sorted(listed)})")
    if listed[name] is None:
        raise ValueError(f"preset {name!r} has no builder module: Isaac Lab builds its physics config")
    return listed[name]


def preset_builder(name: str):
    "The module that builds preset ``name``'s physics config, imported now; a preset this tree does not carry raises."
    return importlib.import_module(_solver_entry(name)["builder"])


def preset_settings(name: str):
    "The probe-knob module of preset ``name``'s solver (its ``SETTINGS`` class), imported now."
    return importlib.import_module(_solver_entry(name)["settings"])
