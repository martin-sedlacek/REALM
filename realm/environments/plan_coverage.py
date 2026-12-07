"""Compile task × perturbation × embodiment cells and validate every scoring dependency."""

from __future__ import annotations

import numpy as np

from realm.environments.shared_reader import wave_facts
from realm.environments.shared_scoring import ObjectFacts, PourFacts, RobotFacts, shared_scorer

#: The seed every coverage cell is planned with.
COVERAGE_SEED = 1234


def cells(robot_names=None, task_names=None, kinds=None):
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.perturbations.structural import STRUCTURAL
    from realm.environments.shared_planner import KINDS, build_plan
    from realm.environments.task_specs import asset_key, list_tasks, registry
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    entries = registry()
    for name in robot_names or ROBOTS:
        robot = ROBOTS[name]()
        hands = robot.planning_hand_positions()
        for task in task_names or list_tasks():
            for kind in kinds or KINDS:
                cell = dict(robot=name, task=task, perturbation=kind, status="ready", reason="")
                try:
                    plan = build_plan(task, robot, np.random.default_rng(COVERAGE_SEED),
                                      [0] if kind in STRUCTURAL else [0, 1], kind, hand_positions=hands)
                    spec = plan["task"]
                    objects = {obj["name"]: entries.get(asset_key(obj["asset"]), {}).get("articulated")
                               for obj in spec["objects"]}
                    pour = PourFacts(n=6) if spec["task_type"] == "pour_proxy" else None
                    facts = ObjectFacts(1, articulated=objects, pour=pour)
                    shared_scorer(spec, wave_facts(spec, RobotFacts.of(robot), facts))
                    if plan["placeholders"]:
                        raise ValueError(f"placeholder objects: {plan['placeholders']}")
                except UnsupportedCell as exc:
                    cell.update(status="refused", reason=str(exc))
                except Exception as exc:
                    cell.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                yield cell
