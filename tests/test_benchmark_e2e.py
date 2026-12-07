"""GPU artifact gate for the supported benchmark matrix; sharded runs use fresh processes.

    python tests/test_benchmark_e2e.py --scope smoke --out /logs/protocol
    python tests/test_benchmark_e2e.py --scope matrix --shards 32 --shard 0 --out /logs/matrix-0

The JSON manifest contains every ready/refused cell. Smoke selects one ready task per robot and
perturbation; matrix runs every ready cell. Unsupported cells never count as GPU passes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from realm.artifacts import check_run as check_artifacts  # noqa: E402
from tests._paths import droid_task_available, droid_task_cfg  # noqa: E402


def manifest(scope, robots=None, runnable=droid_task_available):
    from realm.config.shared import UNSUPPORTED_BY_PERTURBATION
    from realm.environments.plan_coverage import cells
    from realm.environments.planner import load_task_config
    from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()
    droid_profiles = ("DROID",)
    names = robots or [*droid_profiles, *ROBOTS]
    unknown = set(names) - {*droid_profiles, *ROBOTS}
    if unknown:
        raise ValueError(f"unknown robot profiles: {sorted(unknown)}")
    all_cells = list(cells([name for name in names if name in ROBOTS])) if any(n in ROBOTS for n in names) else []
    for robot in (name for name in names if name in droid_profiles):
        for control in ("joint", "ee_absolute", "ee_delta"):
            for task in SUPPORTED_TASKS:
                if not runnable(task):   # a parked twin: no cell, not a failure
                    continue
                path = droid_task_cfg(task)
                task_type = load_task_config(path)["task_type"]
                for kind in SUPPORTED_PERTURBATIONS:
                    refused = task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ())
                    all_cells.append(dict(robot=robot, task=path, perturbation=kind, control=control,
                                          status="refused" if refused else "ready",
                                          reason="declared DROID task/perturbation gate" if refused else ""))
    errors = [cell for cell in all_cells if cell["status"] == "error"]
    if errors:
        raise ValueError(f"host matrix has implementation errors: {errors[:10]}")
    if scope == "matrix":
        return all_cells
    seen, selected = set(), []
    for cell in all_cells:
        key = cell["robot"], cell["perturbation"], cell.get("control", "joint")
        if cell["status"] == "ready" and key not in seen:
            selected.append(cell)
            seen.add(key)
    return selected + [cell for cell in all_cells if cell["status"] == "refused"]


def main(args):
    root = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="realm-e2e-"))
    root.mkdir(parents=True, exist_ok=True)
    print(f"Artifacts: {root.resolve()}", flush=True)
    cases = manifest(args.scope, args.robots.split(",") if args.robots else None)
    (root / "manifest.json").write_text(json.dumps(cases, indent=2) + "\n")
    if args.list:
        print(json.dumps(dict(ready=sum(c["status"] == "ready" for c in cases),
                              refused=sum(c["status"] == "refused" for c in cases))))
        return 0
    selected = [cell for i, cell in enumerate(c for c in cases if c["status"] == "ready")
                if i % args.shards == args.shard]
    results = []
    for index, cell in enumerate(selected):
        label = f"cell_{index:05d}"
        path = root / label / "debug"
        if path.exists():
            raise FileExistsError(f"use a fresh output directory: {path}")
        argv = [sys.executable, "-u", "examples/02_evaluate.py", "--robot", cell["robot"],
                "--model_type", "debug", "--model_name", "debug", "--port", "0", "--viz", "none",
                "--experiment_name", label, "--log_dir", str(root), "--perturbation", cell["perturbation"],
                "--repeats", str(args.repeats), "--num_envs", "2", "--max_steps", str(args.steps), "--horizon", "1",
                "--no_record", "--seed", "1234"]
        if args.fresh_scenes:
            argv += ["--fresh_scenes"]
        if args.sim_preset:
            argv += ["--sim_preset", args.sim_preset]
        if cell["robot"] == "DROID":
            argv += ["--task_cfg_path", cell["task"], "--control", cell["control"]]
        else:
            argv += ["--task", cell["task"]]
        try:
            with (root / f"{label}.log").open("w") as stream:
                subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
            if "Traceback (most recent call last)" in (root / f"{label}.log").read_text():
                raise RuntimeError("child traceback (exit code is not a verdict)")
            check_artifacts(path, args.repeats)
            result = dict(cell, verdict="PASS")
        except Exception as exc:
            result = dict(cell, verdict="FAIL", error=str(exc))
        results.append(result)
        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"E2E {label} {cell['robot']} {cell['perturbation']}: {result['verdict']}", flush=True)
    failures = sum(result["verdict"] == "FAIL" for result in results)
    if not results:
        failures += 1
    print(f"FAILED -- {failures} problem(s)" if failures else f"PASSED -- {len(results)} end-to-end cells", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("smoke", "matrix"), default="smoke")
    parser.add_argument("--robots", help="comma-separated profiles; default: every profile")
    parser.add_argument("--out")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3,
                        help="rollouts per cell, two envs per wave (4: two full waves, so DROID scenes are rebound)")
    parser.add_argument("--fresh_scenes", action="store_true", help="pass --fresh_scenes: every wave builds")
    parser.add_argument("--sim_preset", default=None,
                        help="omit for the evaluator's default (realm.sim.presets.DEFAULT_PRESET: PhysX + Kit RTX); "
                             "newton for Newton + OVRTX")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards or args.steps < 1:
        parser.error("require positive steps/shards and 0 <= shard < shards")
    raise SystemExit(main(args))
