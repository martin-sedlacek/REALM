"""The task x perturbation matrix through examples/04_vector_evaluate.py at num_envs=2.

    ./scripts/run_apptainer.sh python -u tests/test_vector_integrity.py --matrix tasks
    ./scripts/run_apptainer.sh python -u tests/test_vector_integrity.py --cells 8:Default,0:V-SC

Each cell runs 2 repeats in one wave of 2 envs (so one scene holds two heterogeneous EnvSpecs --
the case a single env cannot see), 5 steps, the debug client, rendering ON on the smoke preset.
A cell PASSes when every artifact carries exactly `repeats` rows for that perturbation, including
plans/*.jsonl. The SUPPORTED_* lists are AST-parsed out of realm/eval.py, never imported.

Verdict classification (shared with tests/test_cell_classification.py, which pins it on the host):
a child log with crash signatures is CRASH, unless its only exception is NotImplementedError, in
which case it is NOT_IMPL when the cell is declared in EXPECTED_NOT_IMPLEMENTED and
UNDECLARED_NOT_IMPL otherwise. A declared cell that RUNS is REFUSAL_GONE. The last line printed is
the suite verdict: `PASSED -- ...` or `FAILED -- N problem(s)`.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from tests._paths import (  # noqa: E402
    CRASH_MARKERS, DEFAULT_SIM_PRESET, TEARDOWN_NOISE, VECTOR_EVALUATE_SCRIPT, check_artifacts,
    droid_task_available, eval_const_list, print_verdict, scratch_log_base,
)

SUPPORTED_TASKS = eval_const_list("SUPPORTED_TASKS")
SUPPORTED_PERTURBATIONS = eval_const_list("SUPPORTED_PERTURBATIONS")

KNOWN_BROKEN_TASKS = {}

# Deliberate unsupported combinations -- realm/config/shared.py UNSUPPORTED_BY_PERTURBATION, raised
# as NotImplementedError by perturbations/_context.py refuse_if_unsupported and, before any
# perturbation runs, by planner.py gate_perturbation -- kept distinct from regressions. Each reason
# cites the in-perturbations raise site first (tests/test_cell_classification.py checks it exists).
_REFUSAL_SITE = "_context.py:39 refuse_if_unsupported (also planner.py gate_perturbation)"
EXPECTED_NOT_IMPLEMENTED = {
    "8:SB-VRB": f"{_REFUSAL_SITE} -- SB-VRB x open_drawer",
    "9:SB-VRB": f"{_REFUSAL_SITE} -- SB-VRB x close_drawer",
    "8:VB-MOBJ": f"{_REFUSAL_SITE} -- VB-MOBJ x open_drawer",
    "9:VB-MOBJ": f"{_REFUSAL_SITE} -- VB-MOBJ x close_drawer",
    "7:SB-NOUN": f"{_REFUSAL_SITE} -- SB-NOUN x push",
    # 2.0 gate: SimReady has no second articulated switch / cabinet to draw a new main object from.
    "7:VSB-NOBJ": f"{_REFUSAL_SITE} -- VSB-NOBJ x push",
    "8:VSB-NOBJ": f"{_REFUSAL_SITE} -- VSB-NOBJ x open_drawer",
    "9:VSB-NOBJ": f"{_REFUSAL_SITE} -- VSB-NOBJ x close_drawer",
}
# Anchor to the final exception line, not the echoed source line.
NOT_IMPL_LINE = re.compile(r"^(?:\w+\.)*NotImplementedError(?::|\s*$)")
TRACEBACK_LINE = re.compile(r"Traceback \(most recent call last\)")
# Kit routes Python's stderr through its logger, stamping every line; a kitless (Newton + OVRTX /
# Warp) run prints bare tracebacks. Strip the prefix when present before matching the exception.
LOG_PREFIX = re.compile(r"^\S+ \[[\d,]+ms\] \[\w+\] \[[\w.]+\] \[py std(?:err|out)\]: ")


def cell_id(task_id, pert):
    return f"{task_id}:{pert}"


def classify_log(text, cid, returncode):
    crash_lines = [ln for ln in text.splitlines()
                   if CRASH_MARKERS.search(ln) and not TEARDOWN_NOISE.search(ln)]
    if not crash_lines:
        return None

    # A mixed traceback remains a crash even in an unsupported cell.
    other = [ln for ln in crash_lines if not TRACEBACK_LINE.search(ln)]
    not_impl = [s for s in (LOG_PREFIX.sub("", ln) for ln in text.splitlines())
                if NOT_IMPL_LINE.match(s)]
    if not_impl and not other:
        msg = not_impl[-1].strip()[:150]
        if cid in EXPECTED_NOT_IMPLEMENTED:
            return "NOT_IMPL", msg
        return "UNDECLARED_NOT_IMPL", msg
    return "CRASH", f"exit={returncode} :: {crash_lines[0].strip()[:150]}"


def artifact_verdict(results_dir, task, pert, repeats):
    art = check_artifacts(str(results_dir), task, pert, repeats)
    missing = [k for k, v in art.items()
               if v == "FAIL_MISSING" or v == "FAIL_EMPTY" or v.startswith("FAIL_UNREADABLE")]
    if missing:
        return "NO_ARTIFACTS", "missing/empty/unreadable: " + ",".join(missing)
    wrong = {k: v for k, v in art.items() if v != "PASS"}
    if wrong:
        return "PARTIAL", ", ".join(f"{k}: {v}" for k, v in wrong.items())
    return None


def run_cell(task_id, pert, args, log_root):
    pert_id = SUPPORTED_PERTURBATIONS.index(pert)
    task = SUPPORTED_TASKS[task_id]
    run_id = f"t{task_id}_{pert.replace('-', '')}"
    log_path = Path(log_root) / f"{run_id}.log"

    # Clear the cell because parquet output is append-only. Restrict deletion to the expected
    # nested scratch path.
    results_dir = Path(args.log_dir) / args.experiment_name / "debug" / run_id
    parts = (args.experiment_name, "debug", run_id)
    if (all(parts) and not any("/" in x or x in (".", "..") for x in parts)
            and results_dir.is_dir() and len(results_dir.parts) > 4):
        shutil.rmtree(results_dir)

    cmd = [
        sys.executable, "-u", str(VECTOR_EVALUATE_SCRIPT),
        "--num_envs", str(args.num_envs),
        "--task_id", str(task_id),
        "--perturbation_id", str(pert_id),
        "--repeats", str(args.repeats),
        "--max_steps", str(args.max_steps),
        "--model_type", "debug", "--model_name", "debug", "--port", "8000",
        "--experiment_name", args.experiment_name,
        "--run_id", run_id,
        "--log_dir", str(args.log_dir),
        "--robot", args.robot,
        "--sim_preset", args.sim_preset,
        "--viz", "none",
    ]

    with open(log_path, "w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              cwd=str(PROJECT_ROOT), text=True)

    crash_verdict = classify_log(log_path.read_text(errors="replace"),
                                 cell_id(task_id, pert), proc.returncode)
    if crash_verdict:
        return crash_verdict

    bad = artifact_verdict(results_dir, task, pert, args.repeats)
    if bad:
        return bad
    return "PASS", f"{args.repeats} rollouts, all artifacts present"


def extract_videos(args, run_ids):
    tool = PROJECT_ROOT / "tooling/realm_viewer/videos_parquet_to_mp4.py"
    for run_id in run_ids:
        d = Path(args.log_dir) / args.experiment_name / "debug" / run_id
        if not (d / "videos").is_dir():
            continue
        subprocess.run([sys.executable, str(tool), str(d)], cwd=str(PROJECT_ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", choices=["tasks", "perturbations", "both"], default="tasks",
                   help="tasks: every task under Default. perturbations: every perturbation on "
                        "--pert-task.")
    p.add_argument("--cells", default=None,
                   help="explicit comma-separated <task_id>:<PERT> cells, overrides --matrix")
    p.add_argument("--pert-task", type=int, default=0, help="task used for the perturbation matrix")
    p.add_argument("--num_envs", type=int, default=2,
                   help="2 is the cheapest count that can see a cross-env bug.")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=5)
    p.add_argument("--robot", type=str, default="DROID")
    p.add_argument("--sim_preset", type=str, default=DEFAULT_SIM_PRESET)
    p.add_argument("--experiment_name", type=str, default="vector_integrity")
    p.add_argument("--log_dir", type=str, default=None,
                   help="root for this run's artifacts and per-cell logs "
                        "(default: $REALM_TEST_LOG_DIR, else /logs if writable, else <repo>/logs)")
    p.add_argument("--shard", type=str, default=None,
                   help="'i/n' -- run only every n-th cell, for fanning across allocations")
    p.add_argument("--extract-videos", action="store_true",
                   help="write each cell's mp4s out of the video parquet for visual inspection")
    args = p.parse_args()
    if args.log_dir is None:
        args.log_dir = scratch_log_base()

    if args.cells:
        cells = []
        for spec in args.cells.split(","):
            t, pert = spec.split(":")
            cells.append((int(t), pert))
    else:
        cells = []
        if args.matrix in ("tasks", "both"):
            cells += [(t, "Default") for t in range(len(SUPPORTED_TASKS))]
        if args.matrix in ("perturbations", "both"):
            cells += [(args.pert_task, pert) for pert in SUPPORTED_PERTURBATIONS]

    parked = sorted({t for t, _ in cells if not droid_task_available(SUPPORTED_TASKS[t])})
    if parked and not args.cells:   # the parked drawers: no cell, not a failure
        print("skipping parked tasks (realm/environments/availability.py): "
              + ", ".join(f"{t} {SUPPORTED_TASKS[t]}" for t in parked), flush=True)
        cells = [c for c in cells if c[0] not in parked]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        cells = [c for k, c in enumerate(cells) if k % n == i]

    log_root = Path(args.log_dir) / args.experiment_name / "_runlogs"
    log_root.mkdir(parents=True, exist_ok=True)

    print(f"=== vector integrity: {len(cells)} cell(s), num_envs={args.num_envs}, "
          f"repeats={args.repeats}, max_steps={args.max_steps}, robot={args.robot}, "
          f"preset={args.sim_preset} ===", flush=True)

    results, run_ids = {}, []
    for task_id, pert in cells:
        cid = cell_id(task_id, pert)
        print(f"\n--- {cid} ({SUPPORTED_TASKS[task_id]}) ---", flush=True)
        status, detail = run_cell(task_id, pert, args, log_root)
        if status != "PASS" and task_id in KNOWN_BROKEN_TASKS:
            status, detail = "KNOWN_BROKEN", KNOWN_BROKEN_TASKS[task_id]
        elif status == "PASS" and cid in EXPECTED_NOT_IMPLEMENTED:
            # The declaration went stale: this cell was supposed to refuse and it ran. Good news,
            # but it must not pass silently, or EXPECTED_NOT_IMPLEMENTED rots.
            status, detail = "REFUSAL_GONE", (
                f"ran and produced artifacts, but is declared a refusal: {EXPECTED_NOT_IMPLEMENTED[cid]}"
                " -- if that is now implemented, delete the entry")
        results[cid] = (status, detail)
        run_ids.append(f"t{task_id}_{pert.replace('-', '')}")
        print(f"  -> {status}: {detail}", flush=True)

    if args.extract_videos:
        extract_videos(args, run_ids)

    print("\n" + "=" * 78)
    print(f"{'cell':<22}{'status':<22}detail")
    print("-" * 78)
    for cid, (status, detail) in results.items():
        print(f"{cid:<22}{status:<22}{detail}")

    # NOT_IMPL is an expected result. REFUSAL_GONE and UNDECLARED_NOT_IMPL both ARE failures:
    # both mean EXPECTED_NOT_IMPLEMENTED and the code disagree about which cells refuse.
    ok = ("PASS", "KNOWN_BROKEN", "NOT_IMPL")
    bad = {c: r for c, r in results.items() if r[0] not in ok}
    n_known = sum(1 for r in results.values() if r[0] == "KNOWN_BROKEN")
    n_refused = sum(1 for r in results.values() if r[0] == "NOT_IMPL")
    print(f"{len(results) - len(bad) - n_known - n_refused} passed, {n_refused} refused "
          f"(intentional NotImplementedError), {n_known} known-broken, {len(bad)} failed")
    failures = [f"{c} [{r[0]}]: {r[1]}" for c, r in bad.items()]
    return print_verdict(failures, f"{len(results)} cell(s) through the vector path at "
                                   f"num_envs={args.num_envs}")


if __name__ == "__main__":
    raise SystemExit(main())
