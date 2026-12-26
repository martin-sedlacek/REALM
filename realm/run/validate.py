"""Validate repository inputs and seeded plans without a simulator or downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: The DROID robot settings checked.
DROID_ROBOTS = ("DROID",)
#: Seed of the validation plans (any fixed seed: the check is that a plan builds).
VALIDATION_SEED = 1234


def validate(*, assets=False):
    from realm.assets.catalog import Catalog
    from realm.config.shared import DROID_SUITE, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.environments.planner import CONFIG_ROOT, build_plan, load_task_config
    from realm.robots.definition import load_definition, load_robot_settings

    report = dict(errors=[], droid_cells=0, gated_cells=0)

    def check(label, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
            report["errors"].append(f"{label}: {exc}")

    catalog = Catalog.load()
    for entry in catalog:
        if entry.extent is None or not np.isfinite(entry.extent).all() or min(entry.extent) <= 0:
            report["errors"].append(f"catalogue/{entry.package}: missing or invalid measured extent")
    for robot in DROID_ROBOTS:
        check(robot, lambda name: load_definition(load_robot_settings(name).definition), robot)
    for path in sorted((CONFIG_ROOT / "tasks" / DROID_SUITE).glob("*/default.yaml")):
        cfg = check(str(path), load_task_config, path)
        if cfg is None:
            continue
        for kind in PERTURBATION_FNS:
            if cfg["task_type"] in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
                report["gated_cells"] += 1
                continue
            plan = check(f"{path.parent.name}/{kind}", build_plan, path, kind, 2,
                         np.random.default_rng(VALIDATION_SEED), catalog=catalog)
            if plan is not None:
                report["droid_cells"] += 1
    if assets:
        from realm.assets.registry_fetch import verify_offline_assets

        report["errors"].extend(verify_offline_assets())
        for entry in catalog:
            path = Path(catalog.resolve_usd(entry.package))
            if not path.is_file():
                report["errors"].append(f"{entry.package}: missing {path}")
    report["valid"] = not report["errors"]
    return report
