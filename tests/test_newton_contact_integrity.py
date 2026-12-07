"""GPU regression: shallow impacts must not create high-energy contact ejections.

Run through the standard container wrapper, one process per requested cell. The seeded spoon
clutter cell includes the cup/table impact that previously launched at 84.7 m/s. Velocity is
measured at every physics step, including reset/settling, above a band that excludes ordinary
falls off the table. This tests physics execution, not expert task success.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


THRESHOLD_MPS = 1.5
LEVEL_BAND_M = 0.10


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch
    from realm.sim.presets import resolve_preset
    from tooling.placement import support_probe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", default="pick_spoon:V-SC")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", default="REALM_DROID10_TWIN")
    add_realm_launcher_args(parser)
    args = parser.parse_args()
    verdict = dict(status="running", cell=args.cell, seed=args.seed, num_envs=args.num_envs)
    records = {}

    def monitor(env, plan, limit=None):
        import torch

        step = env.h.sim.step
        initial = {}
        ticks = [0]

        def traced(*a, **k):
            result = step(*a, **k)
            torch.cuda.synchronize()  # observe completed Warp and Torch streams
            ticks[0] += 1
            for e, objects in enumerate(env.h.env_objects):
                for name, obj in objects.items():
                    if not getattr(obj, "has_view", True) or obj.key not in env.h.objects:
                        continue
                    asset = env.h.objects[obj.key]
                    pos = asset.data.root_pose_w.torch[obj.inst]
                    vel = asset.data.root_lin_vel_w.torch[obj.inst]
                    key = (e, name)
                    if key not in initial:
                        initial[key] = float(pos[2])
                        records[key] = dict(env=e, name=name, peak_level_mps=0.0, nonfinite=False,
                                            first_bad_physics_step=None)
                    record = records[key]
                    finite = bool(torch.isfinite(pos).all() and torch.isfinite(vel).all() and pos[3:7].norm() > 1e-6)
                    record["nonfinite"] |= not finite
                    speed = float(vel.norm()) if finite and float(pos[2]) >= initial[key]-LEVEL_BAND_M else 0.0
                    record["peak_level_mps"] = max(record["peak_level_mps"], speed)
                    if (not finite or speed > THRESHOLD_MPS) and record["first_bad_physics_step"] is None:
                        record["first_bad_physics_step"] = ticks[0]
            return result

        env.h.sim.step = traced

    support_probe._trace_speed = monitor
    os.environ["REALM_TRACE_SPEED"] = "1"

    def emit():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(verdict, indent=2)+"\n")
        print("CONTACT_INTEGRITY " + json.dumps({k: v for k, v in verdict.items() if k != "objects"}), flush=True)
        print(("PASSED -- " if verdict["status"] == "pass" else "FAILED -- ") + "Newton contact integrity", flush=True)

    try:
        preset = resolve_preset("newton")
        with launch(preset, args, cameras=False):
            from realm.assets.catalog import Catalog

            task, kind = args.cell.split(":", 1)
            support_probe.run_wave(task, kind, args.num_envs, args.seed, args, preset, Catalog.load())
            bad = [r for r in records.values() if r["nonfinite"] or r["peak_level_mps"] > THRESHOLD_MPS]
            if not records:
                raise AssertionError("no live bodies were monitored")
            verdict.update(status="fail" if bad else "pass", objects=list(records.values()),
                           tracked=len(records), failures=len(bad),
                           peak_level_mps=max(r["peak_level_mps"] for r in records.values()),
                           threshold_mps=THRESHOLD_MPS, level_band_m=LEVEL_BAND_M)
            emit()
    except Exception as exc:  # emit evidence even when the simulator fails
        verdict.update(status="fail", error=f"{type(exc).__name__}: {exc}", objects=list(records.values()))
        import traceback

        traceback.print_exc()
        emit()



if __name__ == "__main__":
    main()
