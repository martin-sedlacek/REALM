"""Validate repository inputs and seeded plans without a simulator or downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: The DROID robot settings checked besides the shared-engine ROBOTS.
DROID_ROBOTS = ("DROID",)
#: Seed of the validation plans (any fixed seed: the check is that a plan builds).
VALIDATION_SEED = 1234


def validate(*, assets=False, matrix=False):
    from realm.assets.catalog import Catalog
    from realm.config.shared import DROID_SUITE, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.shared_planner import build_plan as shared_plan
    from realm.environments.task_specs import list_tasks, load_spec
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.environments.planner import CONFIG_ROOT, build_plan, load_task_config
    from realm.robots.definition import load_definition, load_robot_settings
    from realm.robots.registry import shared_embodiments, shared_profiles

    ROBOTS = shared_profiles()
    SUPPORTED_EMBODIMENTS, PARKED_PROFILES = shared_embodiments()

    report = dict(errors=[], droid_cells=0, gated_cells=0, shared_tasks=0, robots=len(ROBOTS) + len(DROID_ROBOTS),
                  placeholders={}, supported_embodiments=list(SUPPORTED_EMBODIMENTS or ("DROID",)),
                  parked_profiles=list(PARKED_PROFILES))

    def check(label, fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
            report["errors"].append(f"{label}: {exc}")

    catalog = Catalog.load()
    for entry in catalog:
        if entry.extent is None or not np.isfinite(entry.extent).all() or min(entry.extent) <= 0:
            report["errors"].append(f"catalogue/{entry.package}: missing or invalid measured extent")
    for robot in DROID_ROBOTS:
        check(robot, lambda: load_definition(load_robot_settings(robot).definition))
    for path in sorted((CONFIG_ROOT / "tasks" / DROID_SUITE).glob("*/default.yaml")):
        cfg = check(str(path), lambda: load_task_config(path))
        if cfg is None:
            continue
        for kind in PERTURBATION_FNS:
            if cfg["task_type"] in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
                report["gated_cells"] += 1
                continue
            plan = check(f"{path.parent.name}/{kind}", lambda: build_plan(
                path, kind, 2, np.random.default_rng(VALIDATION_SEED), catalog=catalog))
            if plan is not None:
                report["droid_cells"] += 1
    for name, factory in ROBOTS.items():
        robot = check(name, factory)
        if robot is not None:
            state = check(name, robot.start_canonical)
            if state is not None and (len(state) != robot.action_dim or not np.isfinite(state).all()):
                report["errors"].append(f"{name}: invalid canonical start state")
            if assets and not Path(robot.usd_path).is_file():
                report["errors"].append(f"{name}: missing {robot.usd_path}")
    robot = ROBOTS["G1D"]() if ROBOTS else None
    for task in list_tasks() if robot is not None else ():
        spec = check(task, lambda: load_spec(task))
        if spec is None:
            continue
        plan = check(task, lambda: shared_plan(spec, robot, np.random.default_rng(VALIDATION_SEED), [0, 1]))
        if plan is not None:
            report["shared_tasks"] += 1
            if plan["placeholders"]:
                report["placeholders"][task] = plan["placeholders"]
    if matrix:
        from collections import Counter
        from realm.environments.plan_coverage import cells

        coverage = list(cells())
        report["shared_matrix"] = dict(Counter(cell["status"] for cell in coverage))
        report["refused_cells"] = [cell for cell in coverage if cell["status"] == "refused"]
        report["errors"].extend(cell for cell in coverage if cell["status"] == "error")
    if assets:
        from realm.assets.registry_fetch import verify_offline_assets

        report["errors"].extend(verify_offline_assets())
        for entry in catalog:
            path = Path(catalog.resolve_usd(entry.package))
            if not path.is_file():
                report["errors"].append(f"{entry.package}: missing {path}")
    report["valid"] = not report["errors"]
    return report
