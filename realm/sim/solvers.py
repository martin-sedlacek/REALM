"""The Newton solvers a preset adds through the engine registry (``realm/config/engines.yaml`` ``presets``), reached by
their physics selector: the scene builders, the env and the Newton setup import none of them at module scope.

A solver's host module (``solver`` in its registry entry) is imported when a run selects its physics (:func:`module`),
never otherwise. A process that has not imported a solver's module runs no such solver, so the read-backs
(:func:`active`, :func:`world_overflow`) look only at the imported ones and import nothing. A solver module provides
``SOLVER_NAME`` (its name in logs), ``solver_active()``, ``world_overflow(count)`` and ``set_gripper_joints(patterns)``.
Host-importable.
"""
from __future__ import annotations

import functools
import importlib
import sys

from realm.robots import registry


@functools.lru_cache(maxsize=1)
def entries() -> dict:
    "``physics selector -> registry entry`` (with its preset's ``name``) of every preset that adds a solver."
    return {entry["physics"]: dict(entry, name=name) for name, entry in registry.solver_presets().items()}


def physics() -> tuple:
    "The physics selectors the registry's solver presets add, in registry order."
    return tuple(entries())


def module(physics_name: str):
    "The host module of the solver that runs ``physics_name``, imported now; None for a physics Isaac Lab builds."
    entry = entries().get(physics_name)
    return None if entry is None else importlib.import_module(entry["solver"])


def builder(physics_name: str):
    "The module that builds the physics config of the solver that runs ``physics_name`` (container only), imported now."
    return registry.preset_builder(entries()[physics_name]["name"])


def active():
    "The imported solver module whose solver this process built, else None."
    for entry in entries().values():
        loaded = sys.modules.get(entry["solver"])
        if loaded is not None and loaded.solver_active():
            return loaded
    return None


def settings(env=None) -> tuple:
    """The probe knobs of every solver the registry's presets add (each settings module's ``SETTINGS``) from ``env``
    (default ``os.environ``), in registry order: what a run records with the engine knobs. Standard-library modules,
    imported now; the solvers themselves are not."""
    return tuple(importlib.import_module(entry["settings"]).SETTINGS.from_env(env) for entry in entries().values())


def world_overflow(count: int):
    "(count,) bool: worlds whose rows the active solver dropped for capacity, or None when no such solver runs."
    solver = active()
    return None if solver is None else solver.world_overflow(count)


def set_gripper_joints(physics_name: str, patterns) -> None:
    "Hand the gripper joints the robot config declares to the solver that runs ``physics_name`` (none: nothing)."
    solver = module(physics_name)
    if solver is not None:
        solver.set_gripper_joints(patterns)
