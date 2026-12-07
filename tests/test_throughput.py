"""GPU-cluster-only throughput sweep: compare identical workloads before accepting a speedup.

Use --list on a host to inspect commands without launching a simulator.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from realm.config.perf import parse_perf  # noqa: E402
from realm.realm_logging import read_plan_lines  # noqa: E402
from realm.sim.presets import DEFAULT_PRESET  # noqa: E402
from realm.stats import compare_runs  # noqa: E402
from tests.test_benchmark_e2e import check_artifacts  # noqa: E402
from tests.test_determinism import comparison_rule  # noqa: E402


def rule(args):
    """(pass ``--deterministic``, ``compare_runs`` keywords): test_determinism's rule, so DROID on Newton (dense
    solver refuses nv = 73 > 60) runs without the flag and is judged against Newton's fresh spread."""
    deterministic, keywords = comparison_rule(args.robot, args.sim_preset or DEFAULT_PRESET, 1e-6)
    return deterministic, ({} if deterministic else keywords)


def command(args, root, envs, mode, trial):
    shared = not args.robot.startswith("DROID")
    flags = args.perf if args.perf is not None else "parallel_inference"
    selected = parse_perf(flags)
    instrument = {"profile"} | (selected & {"nvtx"})
    runtime_flags = instrument | selected if trial == "optimized" else instrument
    cmd = [sys.executable, "-u", "examples/02_evaluate.py", "--robot", args.robot,
           "--model_type", "debug", "--model_name", "debug", "--port", "0", "--viz", "none",
           "--experiment_name", f"n{envs}_{mode}", "--run_id", trial, "--log_dir", str(root),
           "--repeats", str(envs*args.waves), "--num_envs", str(envs), "--max_steps", str(args.steps),
           "--horizon", "8", "--seed", "1234", *(["--deterministic"] if rule(args)[0] else []),
           "--background", args.background, "--perturbation", args.perturbation,
           "--perf", ",".join(sorted(runtime_flags))]
    if args.sim_preset:
        cmd += ["--sim_preset", args.sim_preset]
    if mode != "stream":
        cmd += ["--no_record"]
    if mode == "blind":
        cmd += ["--no_render"]
    if shared:
        cmd += ["--task", args.task or "G1/put_fruit_on_plate"]
    elif args.task:
        cmd += ["--task_cfg_path", args.task]
    return cmd


def main(args):
    root = Path(args.out).resolve() if args.out else Path(tempfile.mkdtemp(prefix="realm-throughput-"))
    cases = [(n, mode) for n in args.envs for mode in args.modes]
    if args.list:
        print(json.dumps([command(args, root, n, mode, trial) for n, mode in cases
                          for trial in ("baseline", "optimized")], indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"Artifacts: {root}", flush=True)
    for envs, mode in cases:
        record = dict(robot=args.robot, num_envs=envs, mode=mode, runs={})
        targets, plans = [], []
        try:
            for trial in ("baseline", "optimized"):
                target = root/f"n{envs}_{mode}"/"debug"/trial
                if target.exists():
                    raise FileExistsError(f"use a fresh output directory: {target}")
                cmd = command(args, root, envs, mode, trial)
                started = time.perf_counter()
                log = root/f"n{envs}_{mode}_{trial}.log"
                with log.open("w") as stream:
                    subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=7200)
                wall = time.perf_counter()-started
                if "Traceback (most recent call last)" in log.read_text():
                    raise RuntimeError(f"child traceback: {log}")
                check_artifacts(target, envs*args.waves)
                profile = json.loads((target/"performance.json").read_text())
                rows = []
                for path in (target/"reports").glob("*.csv"):
                    with path.open() as stream:
                        rows.extend(csv.DictReader(stream))
                steps = sum(int(row["steps"]) for row in rows)
                record["runs"][trial] = dict(process_wall_s=wall, env_steps=steps,
                                              env_steps_per_s=steps/profile["elapsed_s"], **profile)
                lines = [line for path in (target/"plans").glob("*.jsonl") for line in read_plan_lines(path)]
                simulation = lines[0]["simulation"]
                control_hz = simulation.get("control_hz") or 1/(simulation["physics_dt"]*simulation["decimation"])
                record["runs"][trial]["env_sim_seconds_per_s"] = steps/control_hz/profile["elapsed_s"]
                plans.append([{k: v for k, v in line.items() if k not in ("simulation", "execution")} for line in lines])
                targets.append(target)
            comparison = compare_runs(*targets, **rule(args)[1])
            if not comparison["identical"] or plans[0] != plans[1]:
                raise ValueError(f"speedup rejected: plans/results/trajectories differ: {comparison}")
            record["speedup"] = record["runs"]["optimized"]["env_steps_per_s"]/record["runs"]["baseline"]["env_steps_per_s"]
            record["verdict"] = "PASS"
        except Exception as exc:
            record.update(verdict="FAIL", error=str(exc))
        results.append(record)
        (root/"throughput.json").write_text(json.dumps(results, indent=2) + "\n")
        rate = (f" {record['runs']['optimized']['env_steps_per_s']:.1f} env steps/s, {record['speedup']:.2f}x"
                if record["verdict"] == "PASS" else "")
        print(f"THROUGHPUT {args.robot} n={envs} {mode}: {record['verdict']}{rate}", flush=True)
    failed = sum(result["verdict"] == "FAIL" for result in results)
    print(f"FAILED -- {failed} problem(s)" if failed else f"PASSED -- {len(results)} throughput comparisons", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="G1D")
    parser.add_argument("--task")
    parser.add_argument("--envs", type=lambda s: [int(n) for n in s.split(",")], default=[1,4,16])
    parser.add_argument("--modes", type=lambda s: s.split(","), default=["blind","cameras","stream"])
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--sim_preset", default=None,
                        help="omit for the evaluator's default (realm.sim.presets.DEFAULT_PRESET: PhysX + Kit RTX); "
                             "newton for Newton + OVRTX")
    parser.add_argument("--background", default="studio")
    parser.add_argument("--perturbation", default="Default")
    parser.add_argument("--perf", help="override the optimized switches")
    parser.add_argument("--out")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if min([args.waves, args.steps, *args.envs]) < 1 or not set(args.modes) <= {"blind","cameras","stream"}:
        parser.error("counts must be positive; modes are blind,cameras,stream")
    raise SystemExit(main(args))
