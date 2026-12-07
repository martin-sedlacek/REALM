"""GPU gate: fresh processes, identical seeds, complete reports and trajectories.

Run through tests/run_suite.py --level determinism on the GPU cluster. No policy server is needed.

PhysX and the shared robots run ``--deterministic`` and must match exactly (``--atol``). DROID on a Newton preset
cannot: ``--deterministic`` pins MuJoCo-Warp's dense Jacobian, which refuses nv > 60, and the DROID scene has
nv = 73. It runs without the flag and is judged against Newton's fresh-vs-fresh spread (:data:`NEWTON_DROID`).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from realm.config.perf import parse_perf  # noqa: E402
from realm.realm_logging import read_plan_lines  # noqa: E402
from realm.robots.registry import is_shared_robot  # noqa: E402
from realm.sim.presets import PRESETS  # noqa: E402
from realm.stats import compare_runs, continuous_report_columns  # noqa: E402

#: DROID on Newton: two same-seed runs without --deterministic, judged against Newton's fresh-vs-fresh spread.
#: Plans and every discrete report column (stage, success, progression and its timestamps, steps, contact / drop /
#: scene counts) must be equal. One rule for this gate and the throughput sweep (tests/test_throughput.py).
#: Spread, 5 fresh same-seed pairs of this test's own cell (L40S, smoke preset, the debug hold policy), largest
#: |a - b|. Main e329e0f (240 Hz, 2026-11-17): qpos / actions 9.5e-7; cart_jerk 3.9e-4, joint_jerk 2.6e-4, other
#: motion columns <= 6.4e-6; ee_sparc 0.079, joint_sparc_mean 0.049. Since the 120 Hz tick (d0322a3, 2026-11-18):
#: qpos / actions 1.3e-6; cart_jerk 5.4e-4, joint_jerk 3.1e-4, other motion columns <= 3.3e-6; ee_sparc 0.137,
#: joint_sparc_mean 0.016 (SPARC normalizes the speed spectrum by its peak and a held arm's speed is float noise).
#: Bounds about 3x the larger maximum: trajectories 1e-5 (7.6x), motion columns 1.6e-3 + 1e-4 relative (3.0x on
#: cart_jerk; also above T9's 33 longer pairs on bd531bc, <= 1.4e-4), SPARC 0.4 (2.9x; above T9's 0.21 / 0.07).
#: Newton 1.9 (realm_a57b989.sif, 2026-11-26, 8 fresh pairs): ncon_peak 140-148, a pair up to 8 apart, nefc_peak
#: up to 1 (Newton 1.6.1: 150 and 0 every time), every overflow / drop column 0; bounds 3x: 24 and 3, the overflow
#: and drop columns exact (L40S; re-measure on the next engine bump instead of widening).
#: ``continuous_spread`` in comparison.json reports a run's own.
NEWTON_DROID = dict(
    atol=0.0, trajectory_atol=1e-5,
    continuous={**{column: (1.6e-3, 1e-4) for column in continuous_report_columns()},
                "ee_sparc": (0.4, 0.0), "joint_sparc_mean": (0.4, 0.0), "ncon_peak": (24.0, 0.0), "nefc_peak": (3.0, 0.0)})


def comparison_rule(robot, sim_preset, atol):
    """(pass ``--deterministic``, ``compare_runs`` keywords) for one robot and preset."""
    if not is_shared_robot(robot) and PRESETS[sim_preset].physics_family == "newton":
        return False, dict(NEWTON_DROID)
    return True, dict(atol=atol)


def run(args):
    root = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="realm-determinism-"))
    root.mkdir(parents=True, exist_ok=True)
    deterministic, rule = comparison_rule(args.robot, args.sim_preset, args.atol)
    failures, runs, plans = [], [], []
    for trial in ("a", "b"):
        target = root / "determinism/debug" / trial
        if target.exists():
            raise FileExistsError(f"use a fresh --out directory: {target}")
        runs.append(target)
        cmd = [sys.executable, "-u", "examples/02_evaluate.py", "--model_type", "debug",
               "--model_name", "debug", "--port", "8000", "--experiment_name", "determinism",
               "--log_dir", str(root), "--run_id", trial, "--robot", args.robot,
               "--sim_preset", args.sim_preset, "--repeats", "4", "--num_envs", "2",
               "--max_steps", "30", "--perturbation", "VB-POSE", "--seed", "1234", "--no_record",
               "--viz", "none", "--perf", args.perf if trial == "b" else ""] + (["--deterministic"] if deterministic else [])
        if args.task:
            cmd += ["--task", args.task]
        with (root / f"{trial}.log").open("w") as stream:
            subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        if "Traceback (most recent call last)" in (root / f"{trial}.log").read_text():
            failures.append(f"{trial}: child traceback; see {root / (trial + '.log')}")
        reports = sorted((target / "reports").glob("*.csv"))
        rows = []
        for path in reports:
            with path.open() as stream:
                rows.extend(csv.DictReader(stream))
        if len(rows) != 4 or {int(row["run_id"]) for row in rows} != set(range(4)):
            failures.append(f"{trial}: incomplete rollout reports")
        for sub in ("qpos", "actions"):
            frames = [pd.read_parquet(path) for path in (target / sub).glob("*.parquet")]
            if len(frames) != 1 or len(frames[0]) != 4 or set(frames[0]["repeat"]) != set(range(4)):
                failures.append(f"{trial}: incomplete {sub} trajectories")
        journal = sorted((target / "plans").glob("*.jsonl"))
        lines = [line for path in journal for line in read_plan_lines(path)]
        if not lines:
            failures.append(f"{trial}: no plan journal")
        plans.append([{k: v for k, v in line.items() if k not in ("simulation", "execution")}
                      for line in lines])
    result = compare_runs(*runs, **rule)
    result["deterministic"] = deterministic
    result["plans_identical"] = bool(plans[0]) and plans[0] == plans[1]
    if not result["identical"] or not result["plans_identical"]:
        failures.append("plans, results or trajectories differ (or artifacts are missing)")
    result["failures"] = failures
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"DETERMINISM {args.robot}: {root / 'comparison.json'}", flush=True)
    if failures:
        print(f"FAILED -- {len(failures)} problem(s): {'; '.join(failures)}", flush=True)
    else:
        print("PASSED -- same-seed plans, reports, qpos and actions match"
              + ("" if deterministic else " within Newton's fresh-vs-fresh spread (NEWTON_DROID)"), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="DROID")
    parser.add_argument("--task")
    parser.add_argument("--sim_preset", default="smoke")
    parser.add_argument("--out")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--perf", default="", type=lambda text: (parse_perf(text), text)[1],
                        help="compare baseline with these performance switches")
    raise SystemExit(run(parser.parse_args()))
