"""Minimal API use of the engine: no REALM CLI, just the launcher and `evaluate()`.

    python examples/01_pi0_eval.py --viz none            # headless, needs an openpi server on :8000
    python examples/01_pi0_eval.py --viz none --sim_preset smoke --model_type debug

Everything the CLI entry points do is these three calls: resolve a preset, open the simulator
runtime with `launch`, call `evaluate`. The launcher flags (`--device`, `--viz`, ...) are Isaac
Lab's; `--seed` is also read by the launcher.
"""
import argparse
import os

from realm.config.shared import DEFAULT_SEED
from realm.eval import SIM_PRESET_NAMES, evaluate
from realm.paths import run_log_dir
from realm.sim.launcher import add_realm_launcher_args, launch
from realm.sim.presets import DEFAULT_PRESET, resolve_preset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim_preset", default=DEFAULT_PRESET, choices=SIM_PRESET_NAMES)
    parser.add_argument("--model_type", default="openpi")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--log_dir", default=os.environ.get("REALM_LOG_DIR", "/app/logs"))
    add_realm_launcher_args(parser)
    args = parser.parse_args()

    preset = resolve_preset(args.sim_preset)
    with launch(preset, args):
        evaluate(
            task_id=1,                      # put_banana_into_box
            perturbation_id=0,              # Default
            repeats=1,
            max_steps=500,
            model_type=args.model_type,
            port=args.port,
            log_dir=run_log_dir(args.log_dir, "api_example", args.model_type),
            sim_preset=preset,
            seed=args.seed,
            device=args.device,
        )
