"""Where a test's scratch artifacts go, and how a test decides a child eval really ran.

Shared by the script-style tests that drive an eval example in a subprocess (test_single_task,
test_perturbations_integrity, test_pi0_integration, test_vector_integrity) so the rules below are
stated once instead of four times, and cannot drift apart. run_eval_cell is the whole single-env
cell -- launch, log, crash-classify, artifact-check.

Import-light on purpose: nothing here imports the simulator stack (pandas is deferred into
check_artifacts), so the DRIVERS stay host-importable and boot no simulator -- only their child
processes need the container. eval_const_list is what makes that possible for the drivers'
SUPPORTED_TASKS / SUPPORTED_PERTURBATIONS needs.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from realm.config.shared import DROID_SUITE  # noqa: E402  (numpy only)
from realm.environments.availability import require_droid_task_execution  # noqa: E402  (numpy only)
from realm.paths import run_log_dir  # noqa: E402  (import-light: realm/__init__.py is empty)

#: The script every single-env cell drives. A module constant so a test harness can substitute a
#: stub (the real one cannot run outside the container), and so the choice is stated once.
EVALUATE_SCRIPT = PROJECT_ROOT / "examples" / "02_evaluate.py"
VECTOR_EVALUATE_SCRIPT = PROJECT_ROOT / "examples" / "04_vector_evaluate.py"

#: The preset the smoke tests run on: Newton physics + the Warp rasterizer, no Kit, no RTX. It is
#: what makes a 1-step cell cost seconds rather than minutes. Override with REALM_TEST_SIM_PRESET
#: to run the same drivers on the photoreal presets.
DEFAULT_SIM_PRESET = os.environ.get("REALM_TEST_SIM_PRESET", "smoke")


def eval_const_list(name):
    """Read a top-level list literal out of realm/eval.py WITHOUT importing it.

    realm/eval.py is host-importable in 2.0, but the drivers still read the two lists as text: it
    keeps them independent of anything realm.eval imports, and ast.parse fails loudly if the
    lists ever stop being plain literals -- which the batch scripts (scripts/*) also rely on.
    """
    import ast
    tree = ast.parse((PROJECT_ROOT / "realm" / "eval.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == name for t in node.targets):
            return [ast.literal_eval(e) for e in node.value.elts]
    raise RuntimeError(f"{name} not found as a top-level list in realm/eval.py")


def droid_task_cfg(task):
    """The config path `--task_id` resolves a task name to (realm.rollout.resolve_task)."""
    return f"{DROID_SUITE}/{task}/default.yaml"


def droid_task_built(task):
    """Whether the twin's config exists: what the planner plans on the host, parked or not."""
    return (PROJECT_ROOT / "realm" / "config" / "tasks" / droid_task_cfg(task)).exists()


def droid_task_skip(task, task_type=None):
    """Why a simulator suite does not run ``task``, else None: its twin is not built, or
    ``realm.environments.availability`` parks it (the drawers)."""
    if not droid_task_built(task):
        return f"no config {droid_task_cfg(task)}"
    try:
        require_droid_task_execution(droid_task_cfg(task), task_type, robot="DROID")
    except NotImplementedError as exc:
        return f"parked: {exc}"
    return None


def droid_task_available(task):
    """Whether a simulator suite runs ``task``; drivers skip the others by name instead of counting a failure."""
    return droid_task_skip(task) is None


def droid_scene_cells(tasks):
    """The scene suite's ``(label, config)`` cells for ``tasks`` (SUPPORTED_TASKS order) and the
    ``(label, reason)`` of each task it skips."""
    cells, skipped = [], []
    for i, name in enumerate(tasks):
        label, reason = f"[{i}] task {i} {name}", droid_task_skip(name)
        if reason:
            skipped.append((label, reason))
        else:
            cells.append((f"task {i} {name}", droid_task_cfg(name)))
    return cells, skipped


def scratch_log_root(name):
    """Absolute path for a test's throwaway log tree.

    Order: an explicit REALM_TEST_LOG_DIR wins, then the container's bound log tree at /logs, then
    PROJECT_ROOT/logs for a plain host checkout.

    TWO SUITE RUNS CANNOT SHARE THIS PATH: the name has no per-invocation discriminator, and the
    parquets are appended to, so a concurrent run makes whichever finishes second report
    FAIL_ROWS -- which reads exactly like a regression and is not one. Set REALM_TEST_LOG_DIR to a
    distinct path per concurrent invocation, or serialize. Every driver clears its own tree
    before writing it.
    """
    return os.path.join(scratch_log_base(), name)


def scratch_log_base():
    """The ROOT that scratch_log_root(name) puts `name` under, resolved the same way."""
    override = os.environ.get("REALM_TEST_LOG_DIR")
    if override:
        return override
    if os.path.isdir("/logs") and os.access("/logs", os.W_OK):
        return "/logs"
    return os.path.join(PROJECT_ROOT, "logs")


# Signatures that mean a child eval died even if its exit status says otherwise. Same list as
# tests/test_vector_integrity.py's CRASH_MARKERS -- kept identical on purpose.
CRASH_MARKERS = re.compile(
    r"Traceback \(most recent call last\)|AssertionError|AttributeError|KeyError|TypeError|"
    r"IndexError|RuntimeError|Segmentation fault|CUDA error|out of memory", re.I)
# Kit tears down with a segfault after all work is done, on passing runs as well as failing ones.
# Counting that as a crash would fail every cell.
TEARDOWN_NOISE = re.compile(r"Fatal Python error: Segmentation fault|"
                            r"srun: error:.*Segmentation fault|core dumped")


def crash_lines(output):
    return [ln for ln in (output or "").splitlines()
            if CRASH_MARKERS.search(ln) and not TEARDOWN_NOISE.search(ln)]


def check_artifacts(task_log_dir, task, perturbation, repeats):
    """Status of the five artifacts one (task, perturbation) cell must produce.

    ROW COUNTS, not just "the file exists and is non-empty". Two reasons, both of which make the
    weaker check unable to fail:

      1. The parquets are APPENDED to. realm_logging.append_trajectory/append_video write ONE file
         per task -- qpos/<task>.parquet -- with a row per (perturbation, repeat). So in a sweep
         over perturbations against a single task, "qpos/<task>.parquet is non-empty" is satisfied
         for perturbation 15 by whatever perturbation 0 wrote.
      2. realm_logging.save_results rewrites the report after EVERY rollout, so a run that dies half
         way leaves a complete-LOOKING prefix. Row count is what separates it from a finished run.

    So: filter each parquet to THIS cell's perturbation, and require exactly @repeats rows in the
    parquets, the report and the plans file. The plans file is additionally checked line by line:
    every line must be a JSON object whose env_spec rebuilds into an EnvSpec (realm.environments.spec
    is pure Python, so this runs on the host too).

    Returns {artifact_name: status}, where status is "PASS" or a FAIL_* string naming the reason.
    """
    import pandas as pd

    paths = {
        "report_csv": (os.path.join(task_log_dir, "reports", f"{task}_{perturbation}.csv"), "csv"),
        "plans_jsonl": (os.path.join(task_log_dir, "plans", f"{task}_{perturbation}.jsonl"), "jsonl"),
        "qpos_parquet": (os.path.join(task_log_dir, "qpos", f"{task}.parquet"), "parquet"),
        "actions_parquet": (os.path.join(task_log_dir, "actions", f"{task}.parquet"), "parquet"),
        "video_parquet": (os.path.join(task_log_dir, "videos", f"{task}.parquet"), "parquet"),
    }

    out = {}
    for key, (path, kind) in paths.items():
        if not os.path.exists(path):
            out[key] = "FAIL_MISSING"
            continue
        if kind == "jsonl":
            out[key] = _check_plans(path, perturbation, repeats)
            continue
        try:
            df = pd.read_csv(path) if kind == "csv" else pd.read_parquet(path)
        except Exception as exc:
            out[key] = f"FAIL_UNREADABLE({type(exc).__name__})"
            continue
        if df.empty:
            out[key] = "FAIL_EMPTY"
            continue
        # The report is already per-perturbation (its filename carries it); the parquets are not.
        if kind == "csv":
            rows = len(df)
        elif "perturbation" not in df.columns:
            # realm_logging changed its parquet schema. Say so; do not fall back to a row count
            # that would silently start counting other perturbations' rows as this one's.
            out[key] = f"FAIL_NO_PERTURBATION_COLUMN({list(df.columns)})"
            continue
        else:
            rows = int((df["perturbation"] == perturbation).sum())
        out[key] = "PASS" if rows == repeats else f"FAIL_ROWS({rows}!={repeats})"
    return out


def _check_plans(path, perturbation, repeats):
    from realm.environments.spec import ScenePlan

    try:
        with open(path) as fh:
            lines = [json.loads(ln) for ln in fh if ln.strip()]
    except Exception as exc:
        return f"FAIL_UNREADABLE({type(exc).__name__})"
    mine = [ln for ln in lines if ln.get("perturbation") == perturbation]
    if len(mine) != repeats:
        return f"FAIL_ROWS({len(mine)}!={repeats})"
    required = {"run_id", "task", "perturbation", "seed", "version", "wave_index", "num_envs",
                "env_spec"}
    for ln in mine:
        missing = required - set(ln)
        if missing:
            return f"FAIL_SCHEMA(missing {sorted(missing)})"
        try:
            ScenePlan.from_dict({"env_specs": [ln["env_spec"]], "perturbation": perturbation,
                                 "seed": ln["seed"], "version": ln["version"]})
        except Exception as exc:
            return f"FAIL_ENV_SPEC({type(exc).__name__}: {str(exc)[:80]})"
    run_ids = sorted(ln["run_id"] for ln in mine)
    if run_ids != list(range(repeats)):
        return f"FAIL_RUN_IDS({run_ids})"
    return "PASS"


def summarize(cell_results):
    ok = all(v == "PASS" for v in cell_results.values())
    return ok, ", ".join(f"{k}: {v}" for k, v in cell_results.items())


def run_eval_cell(label, base_log_dir, *, task_id, pert_id, task_name, pert_name,
                  repeats, max_steps, experiment_name, robot, no_render,
                  run_id="test_run", model_name="debug", model_type="debug", port=8000,
                  sim_preset=DEFAULT_SIM_PRESET, num_envs=1, extra_args=()):
    """Run one (task, perturbation) cell through EVALUATE_SCRIPT and check what it produced.

    Launch the child, save its combined output to ``<base_log_dir>/<label>.log``, decide
    crash-vs-ran from the output (NOT the exit status -- Kit tears down with a segfault after all
    work is done, on passing runs as much as failing ones, so gating on returncode marked every
    cell failed regardless of what it produced), then row-count the artifacts with
    check_artifacts.

    Returns "EXECUTION_FAILED" or check_artifacts' {artifact: status} dict.

    The progress lines printed here are extracted by run_suite.py's `cells` regexes for its detail
    column ("CRASHED during evaluation for ...", "Ran evaluation for ...", "  <artifact>: <status>")
    -- change them together.
    """
    cmd = [
        sys.executable, "-u", str(EVALUATE_SCRIPT),
        "--num_envs", str(num_envs),
        "--task_id", str(task_id),
        "--perturbation_id", str(pert_id),
        "--repeats", str(repeats),
        "--max_steps", str(max_steps),
        "--model_name", model_name,
        "--model_type", model_type,
        "--port", str(port),
        "--experiment_name", experiment_name,
        "--run_id", run_id,
        "--log_dir", base_log_dir,
        "--robot", robot,
        "--sim_preset", sim_preset,
        "--viz", "none",
        *extra_args,
    ]
    if no_render:
        cmd.append("--no_render")

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    child_log = os.path.join(base_log_dir, f"{label}.log")
    os.makedirs(base_log_dir, exist_ok=True)
    with open(child_log, "w") as fh:
        fh.write(proc.stdout or "")
        fh.write(proc.stderr or "")

    crashes = crash_lines((proc.stdout or "") + (proc.stderr or ""))
    if crashes:
        print(f"CRASHED during evaluation for {label} (exit={proc.returncode})")
        print(f"  first crash line: {crashes[0].strip()[:200]}")
        print(f"  full child log: {child_log}")
        return "EXECUTION_FAILED"
    print(f"Ran evaluation for {label} (exit={proc.returncode}, no crash signature)")

    task_log_dir = run_log_dir(base_log_dir, experiment_name, model_name, run_id)
    cell_results = check_artifacts(task_log_dir, task_name, pert_name, repeats)
    for key, status in cell_results.items():
        print(f"  {key}: {status}")
    if any(v != "PASS" for v in cell_results.values()):
        print(f"  full child log: {child_log}")
    return cell_results


def print_verdict(failures, passed_message):
    """The suite-wide verdict lines run_suite.py matches: `PASSED -- ...` / `FAILED -- N problem(s)`."""
    print("\n" + "=" * 78)
    if failures:
        print(f"FAILED -- {len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
    else:
        print(f"PASSED -- {passed_message}")
    print("=" * 78)
    return 1 if failures else 0
