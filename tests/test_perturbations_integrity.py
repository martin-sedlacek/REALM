"""Does EVERY perturbation still build a plan and a scene, on one task?

Sweeps all 16 entries of SUPPORTED_PERTURBATIONS through examples/02_evaluate.py, one process
each, 1 repeat x 1 step with the debug client on the smoke preset, rendering ON (so V-AUG,
V-VIEW and V-LIGHT exercise the camera and light paths). PASS / FAIL per cell, then one verdict.

    ./scripts/run_apptainer.sh python -u tests/test_perturbations_integrity.py --task_id 0

A cell whose child raised ONLY NotImplementedError is a REFUSED cell when the planner is supposed
to refuse it -- `UNSUPPORTED_BY_PERTURBATION[perturbation]` contains the task's task_type -- and
a failure otherwise. The expected refusals are derived from realm/config/shared.py and the task
YAML rather than listed here, so they cannot go stale.

WHAT THIS DOES NOT COVER: that a perturbation changed anything. A perturbation that silently
no-ops passes every check below. tests/test_planner.py pins the draws; this pins that the result
builds.
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from realm.config.shared import UNSUPPORTED_BY_PERTURBATION  # noqa: E402
from tests._paths import (  # noqa: E402
    DEFAULT_SIM_PRESET, crash_lines, droid_task_cfg, eval_const_list, print_verdict, run_eval_cell,
    scratch_log_root, summarize,
)

SUPPORTED_TASKS = eval_const_list("SUPPORTED_TASKS")
SUPPORTED_PERTURBATIONS = eval_const_list("SUPPORTED_PERTURBATIONS")
DEFAULT_ROBOT = "DROID"
NOT_IMPL_LINE = re.compile(r"(?:^|\]: )(?:\w+\.)*NotImplementedError(?::|\s*$)", re.M)


def task_type_of(task_name):
    cfg = yaml.safe_load((PROJECT_ROOT / "realm/config/tasks" / droid_task_cfg(task_name)).read_text())
    return cfg["task_type"]


def expected_refusals(task_name):
    tt = task_type_of(task_name)
    return {p for p, task_types in UNSUPPORTED_BY_PERTURBATION.items() if tt in task_types}


def child_only_refused(child_log):
    """True when the child's crash lines are a NotImplementedError traceback and nothing else."""
    text = Path(child_log).read_text(errors="replace")
    crashes = [ln for ln in crash_lines(text) if "Traceback (most recent call last)" not in ln]
    return bool(NOT_IMPL_LINE.search(text)) and not crashes


def run_test(task_id, repeats, max_steps, robot, sim_preset):
    experiment_name = "pert_integrity_test"
    task_name = SUPPORTED_TASKS[task_id]
    refusals = expected_refusals(task_name)
    base_log_dir = scratch_log_root("pert_integrity_test_tmp")
    if os.path.exists(base_log_dir):
        shutil.rmtree(base_log_dir)
    os.makedirs(base_log_dir, exist_ok=True)

    print(f"Perturbation integrity: task {task_id} ({task_name}, {task_type_of(task_name)}), "
          f"{repeats} repeat(s) x {max_steps} step(s), preset {sim_preset}, "
          f"{len(SUPPORTED_PERTURBATIONS)} perturbations; expected refusals: "
          f"{sorted(refusals) or 'none'}")
    print(f"log root: {base_log_dir}", flush=True)

    failures = []
    for pert_id, pert_name in enumerate(SUPPORTED_PERTURBATIONS):
        print(f"\n--- perturbation {pert_id}: {pert_name} ---", flush=True)
        # check_artifacts (inside run_eval_cell) filters the parquets to THIS perturbation: every
        # perturbation in this sweep appends into the SAME qpos/<task>.parquet.
        checks = run_eval_cell(
            pert_name, base_log_dir,
            task_id=task_id, pert_id=pert_id, task_name=task_name, pert_name=pert_name,
            repeats=repeats, max_steps=max_steps,
            experiment_name=experiment_name, robot=robot, no_render=False,
            run_id="test_run", model_name="debug", model_type="debug", port=8000,
            sim_preset=sim_preset,
        )
        if checks == "EXECUTION_FAILED":
            refused = child_only_refused(os.path.join(base_log_dir, f"{pert_name}.log"))
            if refused and pert_name in refusals:
                print("  -> REFUSED (declared NotImplementedError)", flush=True)
                continue
            print("  -> EXECUTION_FAILED", flush=True)
            failures.append(f"{pert_name}: crashed" + (" (undeclared refusal)" if refused else ""))
            continue
        ok, detail = summarize(checks)
        if ok and pert_name in refusals:
            print("  -> REFUSAL_GONE", flush=True)
            failures.append(f"{pert_name}: ran, but UNSUPPORTED_BY_PERTURBATION says it should refuse")
            continue
        print(f"  -> {'PASS' if ok else 'FAIL'}: {detail}", flush=True)
        if not ok:
            failures.append(f"{pert_name}: {detail}")

    return print_verdict(failures, f"all {len(SUPPORTED_PERTURBATIONS)} perturbations built and ran on "
                                   f"{task_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run every perturbation for a short rollout.")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=1)
    parser.add_argument("--robot", type=str, default=DEFAULT_ROBOT)
    parser.add_argument("--sim_preset", type=str, default=DEFAULT_SIM_PRESET)
    args = parser.parse_args()
    sys.exit(run_test(args.task_id, args.repeats, args.max_steps, args.robot, args.sim_preset))
