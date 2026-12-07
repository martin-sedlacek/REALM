"""Submit a fine-tuning campaign's evaluations: one Slurm array per saved checkpoint step.

Every ``--tasks`` line (``task robot``) becomes ``--task T --robot R`` in tmp/lines_<name>.txt, which
scripts/clara/campaign/eval_ckpt.sbatch splits into array tasks of ``--chunk`` lines. Jobs run from a frozen
snapshot of HEAD (scripts/clara/snapshot.sh). curves.py plots the results.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

from realm.config.shared import DEFAULT_SEED
from tooling.common import ROOT

CHECKPOINTS = Path(os.environ.get("OPENPI_CHECKPOINTS", "checkpoints"))
# Training config -> (tag short name, evaluate every this many steps).
CONFIGS = {
    "pi05_g1_dex11_midtrain_lr1e-4": ("lr", 5000),
    "pi05_g1_dex11_midtrain_bs256": ("bs", 10000),
}
SERVER_MEMORY_FRACTION = "0.45"

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--tasks", required=True)
parser.add_argument("--episodes", type=int, default=25)
parser.add_argument("--horizon", type=int, default=30)
parser.add_argument("--background", default="room:simple_room")
parser.add_argument("--perturbation", default="Default")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help="planner seed, passed to every cell (campaigns before d4c ran the then-default 0)")
parser.add_argument("--chunk", type=int, default=6)
parser.add_argument("--concurrent", type=int, default=3, help="array tasks per checkpoint at once")
parser.add_argument("--nice", type=int, default=100)
parser.add_argument("--steps", default=None, help="comma list: only these checkpoint steps (e.g. new ones)")
parser.add_argument("--dry", action="store_true")
args = parser.parse_args()


def checkpoint_steps(config, every):
    """Saved steps (with params) of ``config`` that are multiples of ``every`` and, if given, in ``--steps``."""
    wanted = None if args.steps is None else args.steps.split(",")
    return sorted(int(path.name) for path in (CHECKPOINTS / config / "v1").iterdir()
                  if path.name.isdigit() and int(path.name) % every == 0 and (path / "params").exists()
                  and (wanted is None or path.name in wanted))


pairs = [line.split() for line in Path(args.tasks).read_text().splitlines() if line.strip() and not line.startswith("#")]
lines = ROOT / "tmp" / f"lines_{args.name}.txt"
lines.write_text("".join(f"--task {task} --robot {robot}\n" for task, robot in pairs))
array_size = (len(pairs) + args.chunk - 1) // args.chunk
snapshot = subprocess.check_output([str(ROOT / "scripts/clara/snapshot.sh")], text=True).strip()
for config, (short, every) in CONFIGS.items():
    for step in checkpoint_steps(config, every):
        tag = f"{args.name}_{short}_{step}"
        env = dict(os.environ, BIMAN_ROOT=snapshot, CONFIG=config, CKPT=str(CHECKPOINTS / config / "v1" / str(step)),
                   TAG=tag, BATCH=str(args.episodes), MEMFRAC=SERVER_MEMORY_FRACTION, LINES_FILE=str(lines),
                   CHUNK=str(args.chunk))
        command = [
            "sbatch", "--parsable", f"--nice={args.nice}", "--export=ALL", f"--job-name={tag}",
            f"--array=0-{array_size - 1}%{args.concurrent}", "--time=04:00:00",
            f"{snapshot}/scripts/clara/campaign/eval_ckpt.sbatch",
            "--episodes", str(args.episodes), "--num_envs", str(args.episodes), "--batched",
            "--horizon", str(args.horizon), "--background", args.background, "--perturbation", args.perturbation,
            "--seed", str(args.seed),
            "--out", "outputs/eval",
        ]
        if args.dry:
            print(tag, " ".join(command))
            continue
        print(tag, subprocess.check_output(command, env=env, text=True).strip(), flush=True)
