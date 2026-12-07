"""End-to-end check that a REAL policy drives the task somewhere: an openpi policy on put_banana_into_box.

This is the ONLY test in tests/ that runs a real policy. Everything else uses `--model_type debug`,
which returns a hardcoded zero action with the gripper open, so this is the only place the suite
can observe task_progression > 0 -- i.e. the only place any of the grasping, placement or success
machinery is exercised at all.

    # in one shell: bring up the openpi policy server on :8000
    # in another:
    ./scripts/run_apptainer.sh python -u tests/test_pi0_integration.py

PRECONDITION, checked up front instead of discovered 15 minutes in: a live openpi websocket
policy server on HOST:PORT (default 127.0.0.1:8000; override with REALM_POLICY_HOST /
REALM_POLICY_PORT). There is no such server in this repo and no fixture that starts one; it is
brought up by hand from the model checkout. The client blocks forever retrying a dead port, so
the socket is probed first. No server -> SKIP (exit 2), a distinct verdict from PASS and FAIL.

Runs on the evaluator's default preset (`realm.sim.presets.DEFAULT_PRESET`, photoreal) because the
policy sees the images. Pass --sim_preset to change that.
"""
import argparse
import os
import shutil
import socket
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from realm.paths import run_log_dir  # noqa: E402
from tests._paths import eval_const_list, print_verdict, run_eval_cell, scratch_log_root  # noqa: E402

SUPPORTED_TASKS = eval_const_list("SUPPORTED_TASKS")
TASK_ID = 1   # put_banana_into_box
HOST = os.environ.get("REALM_POLICY_HOST", "127.0.0.1")
PORT = int(os.environ.get("REALM_POLICY_PORT", "8000"))


def preflight():
    try:
        with socket.create_connection((HOST, PORT), timeout=5):
            return []
    except OSError as exc:
        return [f"no policy server accepting connections on {HOST}:{PORT} ({exc}). "
                f"Start the openpi server for the checkpoint first."]


def run_test(max_steps, sim_preset, model_type):
    print(f"Starting {model_type} integration test on task {TASK_ID} ({SUPPORTED_TASKS[TASK_ID]})...")

    blockers = preflight()
    if blockers:
        # NOT a pass and NOT a failure of the code under test.
        print("SKIP: preconditions not met, the policy was never run:")
        for b in blockers:
            print(f"  - {b}")
        sys.exit(2)

    base_log_dir = scratch_log_root("pi0_integration_tmp")
    if os.path.exists(base_log_dir):
        shutil.rmtree(base_log_dir)
    task_name = SUPPORTED_TASKS[TASK_ID]
    checks = run_eval_cell(
        task_name, base_log_dir,
        task_id=TASK_ID, pert_id=0, task_name=task_name, pert_name="Default",
        repeats=1, max_steps=max_steps,
        experiment_name="pi0_integration", robot="DROID", no_render=False,
        run_id="test_run", model_name=model_type, model_type=model_type, port=PORT,
        sim_preset=sim_preset, extra_args=("--host", HOST),
    )
    failures = []
    if checks == "EXECUTION_FAILED":
        failures.append("the evaluation crashed (see the child log)")
    else:
        failures += [f"{k}: {v}" for k, v in checks.items() if v != "PASS"]
        import pandas as pd
        report = os.path.join(run_log_dir(base_log_dir, "pi0_integration", model_type, "test_run"),
                              "reports", f"{task_name}_Default.csv")
        try:
            progression = float(pd.read_csv(report)["task_progression"].iloc[-1])
            print(f"Task progression: {progression}")
            if progression <= 0:
                failures.append("task_progression is 0: the policy never reached the first stage")
        except Exception as exc:
            failures.append(f"could not read the report: {exc}")
    return print_verdict(failures, f"{model_type} drove {task_name} to task_progression > 0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="real-policy integration test")
    parser.add_argument("--max_steps", type=int, default=500)
    from realm.sim.presets import DEFAULT_PRESET

    parser.add_argument("--sim_preset", type=str, default=DEFAULT_PRESET)
    parser.add_argument("--model_type", type=str, default="openpi")
    args = parser.parse_args()
    sys.exit(run_test(args.max_steps, args.sim_preset, args.model_type))
