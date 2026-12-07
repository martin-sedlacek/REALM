"""One task through examples/02_evaluate.py end to end, on the cheapest preset. Or all ten.

    ./scripts/run_apptainer.sh python -u tests/test_single_task.py --task_id 4
    ./scripts/run_apptainer.sh python -u tests/test_single_task.py --all

`--model_type debug` commands a hold-still action with the gripper open, `--max_steps 1` skips
every metric formula, `--sim_preset smoke` is Newton + the Warp rasterizer (no Kit, no RTX) and
`--no_render` builds no cameras at all, so the recorded video is black frames. This checks that
the plumbing runs -- plan, scene build, reset, warmup, one step, every artifact including the
plan line -- and nothing about the task itself. Every report row has task_progression 0.

WHAT THIS DOES NOT COVER: grasping, placement, progression, success, the photoreal renderers,
Kit. tests/test_vector_integrity.py runs with rendering on; tests/test_pi0_integration.py is the
only test with a real policy.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from tests._paths import (  # noqa: E402
    DEFAULT_SIM_PRESET, droid_task_available, eval_const_list, print_verdict, run_eval_cell, scratch_log_root,
    summarize,
)

SUPPORTED_TASKS = eval_const_list("SUPPORTED_TASKS")

REPEATS = 1
MAX_STEPS = 1
DEFAULT_ROBOT = "DROID"


def run_task(task_id, robot, sim_preset, base_log_dir, experiment_name):
    task_name = SUPPORTED_TASKS[task_id]
    print(f"\n--- task {task_id} ({task_name}) ---", flush=True)
    checks = run_eval_cell(
        task_name, base_log_dir,
        task_id=task_id, pert_id=0, task_name=task_name, pert_name="Default",
        repeats=REPEATS, max_steps=MAX_STEPS,
        experiment_name=experiment_name, robot=robot, no_render=True,
        run_id=f"t{task_id}", model_name="debug", model_type="debug", port=8000,
        sim_preset=sim_preset,
    )
    if checks == "EXECUTION_FAILED":
        print("  -> EXECUTION_FAILED", flush=True)
        return f"task {task_id} ({task_name}): the child crashed (see its log)"
    ok, detail = summarize(checks)
    print(f"  -> {'PASS' if ok else 'FAIL'}: {detail}", flush=True)
    return None if ok else f"task {task_id} ({task_name}): {detail}"


def main():
    parser = argparse.ArgumentParser(description="Single-task (or all-task) integrity test")
    parser.add_argument("--task_id", type=int, default=0, help="Task ID to test (0-9)")
    parser.add_argument("--all", action="store_true", help="run every task in SUPPORTED_TASKS")
    parser.add_argument("--robot", type=str, default=DEFAULT_ROBOT)
    parser.add_argument("--sim_preset", type=str, default=DEFAULT_SIM_PRESET)
    args = parser.parse_args()

    task_ids = list(range(len(SUPPORTED_TASKS))) if args.all else [args.task_id]
    parked = [t for t in task_ids if not droid_task_available(SUPPORTED_TASKS[t])]
    if parked and args.all:   # the parked drawers: no cell, not a failure
        print("skipping parked tasks (realm/environments/availability.py): "
              + ", ".join(f"{t} {SUPPORTED_TASKS[t]}" for t in parked), flush=True)
        task_ids = [t for t in task_ids if t not in parked]
    experiment_name = "all_tasks_test" if args.all else "single_task_test"
    base_log_dir = scratch_log_root(experiment_name + "_tmp")
    if os.path.exists(base_log_dir):
        shutil.rmtree(base_log_dir)
    os.makedirs(base_log_dir, exist_ok=True)

    print(f"Running {len(task_ids)} task(s) x {REPEATS} repeat x {MAX_STEPS} step on preset "
          f"{args.sim_preset}, robot {args.robot}")
    print(f"log root: {base_log_dir}", flush=True)

    failures = [f for f in (run_task(t, args.robot, args.sim_preset, base_log_dir, experiment_name)
                            for t in task_ids) if f]
    return print_verdict(failures, f"{len(task_ids)} task(s) ran and wrote every artifact")


if __name__ == "__main__":
    sys.exit(main())
