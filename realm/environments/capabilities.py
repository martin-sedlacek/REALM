"""Explicit task/embodiment compatibility; unavailable cells never run as inevitable failures."""

from __future__ import annotations


class UnsupportedCell(NotImplementedError):
    """A physically inapplicable cell, with a stable, reviewable reason."""


TWO_HAND_TASK_TYPES = ("carry_two_hands", "handover_put_all", "cap_pen")
#: Task types that operate a mechanism of the main object: ``push`` its toggle, the others its opening.
MECHANISM_TASK_TYPES = ("push", "open_lid", "close_lid", "open_drawer", "close_drawer")


def check_task(spec, robot):
    if spec["task_type"] in TWO_HAND_TASK_TYPES and len(robot.sides) < 2:
        raise UnsupportedCell(f"{spec['name']}: this task requires two independently controlled hands")
    # a task whose policies need both hands, whatever its type (``bimanual: true``; YUBI_REAL2SIM: UMI policies
    # read both hand cameras and the hands' relative pose)
    if spec.get("bimanual") and len(robot.sides) < 2:
        raise UnsupportedCell(f"{spec['name']}: this task's policies need a bimanual robot")
    main = next((o for o in spec["objects"] if o["role"] == "main"), None)
    if main is None:
        raise ValueError(f"{spec['name']}: task needs a main object")
    if spec["task_type"] not in MECHANISM_TASK_TYPES + ("pour_proxy",):
        return
    from realm.environments.task_specs import asset_key, registry

    entry = registry().get(asset_key(main["asset"]), {})
    if spec["task_type"] == "pour_proxy":
        if not entry.get("vessel"):
            raise UnsupportedCell(f"{spec['name']}: pouring requires a registered hollow source vessel")
        return
    mechanism = "toggle" if spec["task_type"] == "push" else "openable"
    if mechanism not in entry.get("articulated", {}):
        raise UnsupportedCell(f"{spec['name']}: main object has no {mechanism} mechanism")
