"""Execution gates independent of simulator imports; parked tasks remain inspectable offline.

Which DROID-suite task types a robot executes is robot data, ``realm/config/robot_tasks.yaml``: a robot's list, or
the file's ``default``. A task type outside the robot's list is parked for that robot.
"""
from __future__ import annotations

import functools
from pathlib import Path, PurePath

from realm.config.io import load_yaml
from realm.config.shared import TASK_TYPES
from realm.robots.definition import load_definition, load_robot_settings

ROBOT_TASKS = Path(__file__).resolve().parents[1] / "config" / "robot_tasks.yaml"


def is_twin(task) -> bool:
    "Whether ``task`` (a task config path, not a spec dict) is a REALM10 twin (``REALM_DROID10_TWIN/<task>/...``)."
    return not isinstance(task, dict) and "REALM_DROID10_TWIN" in Path(str(task)).parts


@functools.lru_cache(maxsize=1)
def _robot_tasks() -> tuple:
    data = load_yaml(ROBOT_TASKS.read_text()) or {}
    lists = dict(default=data.get("default"), **{str(k): v for k, v in (data.get("robots") or {}).items()})
    for key, types in lists.items():
        unknown = sorted(set(types or ()) - set(TASK_TYPES))
        if types is None or unknown:
            raise ValueError(f"{ROBOT_TASKS}: {key} lists unknown task types {unknown} (known: {list(TASK_TYPES)})"
                             if unknown else f"{ROBOT_TASKS}: {key} has no task type list")
    default = tuple(lists.pop("default"))
    return default, {key: tuple(types) for key, types in lists.items()}


def accepted_task_types(robot: str) -> tuple:
    "The DROID-suite task types ``robot`` (a definition name or a shared profile key) executes."
    default, robots = _robot_tasks()
    return robots.get(str(robot), default)


def droid_robot(settings: str, config_root=None) -> str:
    "A DROID ``--robot`` settings name (``<config_root>/robots/<name>.yaml``) -> its definition's ``name``."
    return _definition_name(load_robot_settings(settings, config_root).definition)


@functools.lru_cache(maxsize=None)
def _definition_name(definition: str) -> str:
    return load_definition(definition).name


def plan_robot(spec) -> str:
    "The robot an ``EnvSpec`` is planned for: a shared robot's transfer key, else its DROID definition's ``name``."
    return spec.transfer.robot if spec.transfer is not None else _definition_name(spec.robot.definition)


def require_droid_task_execution(task=None, task_type=None, *, robot):
    """Refuse a DROID-suite task ``robot`` does not execute, named by ``task_type`` or by a path component / stem of
    ``task`` (a twin's directory is named after its task type for the drawers)."""
    accepted = accepted_task_types(robot)
    parked_types = [name for name in TASK_TYPES if name not in accepted]
    path = PurePath(str(task or ""))
    names = {*path.parts, path.stem}
    parked = task_type if task_type in parked_types else next(
        (name for name in parked_types if name in names), None)
    if parked:
        raise NotImplementedError(
            f"DROID {parked} is parked and not implemented for execution yet. "
            "Drawer tasks are disabled on every simulator preset.")


def require_droid_plan_execution(plan):
    for spec in plan.env_specs:
        require_droid_task_execution(spec.task, spec.task_type, robot=plan_robot(spec))
