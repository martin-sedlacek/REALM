"""R0.1 DROID matrix (host): every (twin, setting) cell of ``python -m realm validate --matrix``'s DROID loop, one row each.

    uv run python -m tooling.release.droid_matrix --out wiki/r15/matrix.json

``realm.validate`` counts the DROID cells (``droid_cells`` / ``gated_cells``); this records each one: ``ready`` (the
plan builds at the validation seed) or ``refused`` with its reason. Drawer cells that plan carry ``execution_gate``
(``realm/environments/availability.py`` refuses them at run time) and count as executable for track R. A ready
SB-VRB cell of a task type with no verb alternative carries ``twin_matrix``: the twin matrix calls it
``not_applicable`` (the plan equals Default but for its notes).

A setting whose draw reproduces Default (``tooling.physics.twin_checks.plan_effect``) is ``not_applicable``, never a
pass: the whole cell when every one of :data:`NO_EFFECT_ENVS` planned envs is Default's (close_drawer V-VIEW: its
cameras are the pinned drawer pair), and the twin family only (``twin_matrix`` field) when the twin matrix's one-rollout
plan is (drawer SB-NOUN drawing the task's own drawer at the validation seed; its 16-env holds still mix both drawers).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

#: Why each declared (setting, task type) refusal of ``UNSUPPORTED_BY_PERTURBATION`` exists (realm/config/shared.py).
REASONS = {
    ("SB-VRB", "drawer"): "no target object on a cabinet task; no placeable receiver (1.x refusal)",
    ("SB-VRB", "push"): "no compatible skill for push",
    ("SB-NOUN", "push"): "switch task has no distractor to promote to main object (1.x refusal)",
    ("VB-MOBJ", "drawer"): "gated to keep the 1.x verdict; scaling the cabinet is a maintainer decision",
    ("VSB-NOBJ", "push"): "SimReady ships no second articulated switch to draw",
    ("VSB-NOBJ", "drawer"): "SimReady ships no second articulated cabinet to draw",
}


#: Envs of the plan that decides a whole cell ``not_applicable`` (the R8 hold's env count).
NO_EFFECT_ENVS = 16


def default_draws(kind, plan, default) -> bool:
    "Whether every env spec of ``plan`` (``kind``) reproduces the same env of the Default ``plan`` ``default``."
    from tooling.physics import twin_checks

    return kind != "Default" and not any(twin_checks.plan_effect(kind, base, cell)["applied"]
                                         for base, cell in zip(default["env_specs"], plan["env_specs"]))


def cells():
    import numpy as np

    from realm.assets.catalog import Catalog
    from realm.config.shared import COMPATIBILITY_MATRIX, DRAWER_TASK_TYPES, DROID_SUITE, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.availability import require_droid_task_execution
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.environments.planner import CONFIG_ROOT, build_plan, load_task_config
    from realm.validate import VALIDATION_SEED
    from tooling.physics.twin_matrix import declare_no_effect, plan_cell

    catalog = Catalog.load()
    for path in sorted((CONFIG_ROOT / "tasks" / DROID_SUITE).glob("*/default.yaml")):
        task_type = load_task_config(path)["task_type"]
        task = path.parent.name
        try:
            require_droid_task_execution(task, task_type, robot="DROID")
            gated = False
        except NotImplementedError:
            gated = True
        for kind in PERTURBATION_FNS:
            cell = dict(task=task, setting=kind)
            if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
                family = "drawer" if task_type in DRAWER_TASK_TYPES else task_type
                cell.update(status="refused", reason=REASONS[(kind, family)])
            else:
                try:
                    build_plan(path, kind, 2, np.random.default_rng(VALIDATION_SEED), catalog=catalog)
                    cell.update(status="ready")
                except NotImplementedError as exc:
                    cell.update(status="refused", reason=f"planner: {exc}")
                except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
                    cell.update(status="error", reason=f"{type(exc).__name__}: {exc}")
            if cell["status"] == "ready" and kind != "Default":
                many = [build_plan(path, k, NO_EFFECT_ENVS, np.random.default_rng(VALIDATION_SEED),
                                   catalog=catalog).to_dict() for k in (kind, "Default")]
                twin = declare_no_effect(plan_cell("DROID", task, kind, VALIDATION_SEED),
                                         plan_cell("DROID", task, "Default", VALIDATION_SEED))
                if default_draws(kind, *many):
                    cell.update(status="not_applicable",
                                reason=f"every one of {NO_EFFECT_ENVS} planned envs reproduces Default "
                                       f"({'; '.join(sorted({n for s in many[0]['env_specs'] for n in s['notes']}))})")
                elif twin["status"] == "not_applicable":
                    cell["twin_matrix"] = f"not_applicable: {twin['reason']}"
            if cell["status"] == "ready" and kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]:
                cell["twin_matrix"] = (f"not_applicable: declared verb opt-out for {task_type}; "
                                       "the plan equals Default but for its notes")
            if cell["status"] == "ready" and gated:
                cell["execution_gate"] = "drawers parked: realm/environments/availability.py"
            yield cell


def report(rows):
    from realm.config.shared import DROID_SUITE
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.validate import VALIDATION_SEED

    status = Counter(row["status"] for row in rows)
    gated = sum("execution_gate" in row for row in rows)
    return dict(
        source="python -m tooling.release.droid_matrix (the DROID loop of python -m realm validate --matrix, per cell)",
        robot="DROID", suite=DROID_SUITE, plan_seed=VALIDATION_SEED, envs_per_plan=2,
        settings=list(PERTURBATION_FNS), tasks=sorted({row["task"] for row in rows}),
        totals=dict(cells=len(rows), ready=status["ready"], refused=status["refused"],
                    not_applicable=status["not_applicable"], error=status["error"],
                    ready_execution_gated=gated, ready_executable_today=status["ready"] - gated,
                    ready_no_op=sum("twin_matrix" in row for row in rows),
                    twin_ready=status["ready"] - sum("twin_matrix" in row for row in rows)),
        note="Drawer cells that plan are ready and counted executable for track R; today execution raises "
             "NotImplementedError on every preset until R1.7 removes the gate.")


def dumps(summary, rows) -> str:
    "The report as JSON with one line per cell, so the committed file diffs by cell."
    head = json.dumps(dict(summary, cells=[]), indent=1)
    assert head.endswith('"cells": []\n}')
    body = ",\n".join("  " + json.dumps(row) for row in rows)
    return head[:-len("[]\n}")] + "[\n" + body + "\n ]\n}\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the JSON here (default: print the totals only)")
    args = parser.parse_args(argv)
    rows = list(cells())
    summary = report(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(dumps(summary, rows))
    print(json.dumps(summary["totals"]))
    return 0 if summary["totals"]["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
