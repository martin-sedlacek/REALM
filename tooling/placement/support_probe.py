"""Do perturbed objects stay on their support? Build, warm up and hold perturbed DROID scenes. GPU.

    ./scripts/run_apptainer.sh python -u tooling/placement/support_probe.py --sim_preset newton \
        --cells put_banana_into_box:V-SC,rotate_mug:VB-MOBJ --num_envs 8 --out /logs/support.json

Cameras are off (placement is physics only). Each cell is a ``build_plan`` wave of ``--num_envs``
envs; on Newton a wave whose worlds differ structurally (V-SC, SB-VRB: per-env convex-piece counts)
is refused, so the cell falls back to ``--num_envs`` one-env waves on consecutive seeds. Every
non-surface object is measured after warm-up and after ``--steps`` hold steps (the arm holds its
reset pose, gripper open). An object is

    off_desk  its measured AABB top is below the desk top, or its centre left the desk's top (the
              planner's ``surface_top``: the disc of a round table, the own rectangle of a table turned
              off the env axes) -- on the floor, or fallen through;
    sunk      its AABB bottom is more than 1 cm below the desk top while still over the desk (a loose
              indicator: the measured world AABB of a rotated body is not tight, an untouched
              banana reads -1.6 cm; ``off_desk`` is the reliable count);
    moved     its centre is more than 3 cm (xy) from the planned centre.

Prints one ``SUPPORT {...}`` JSON line per cell and a ``SUPPORT_TOTAL`` line; ``--out`` keeps the
per-object rows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from realm.config.shared import DEFAULT_SEED, DROID_SUITE  # noqa: E402
from realm.sim.presets import resolve_preset_from_args  # noqa: E402
from tooling.common import add_preset_args, write_json  # noqa: E402

DEFAULT_CELLS = ("put_banana_into_box:V-SC,put_green_block_into_bowl:V-SC,rotate_marker:V-SC,"
                 "pick_water_bottle:V-SC,stack_cubes:V-SC,"
                 "rotate_mug:VB-MOBJ,pick_spoon:VB-MOBJ,put_green_block_into_bowl:VB-MOBJ,"
                 "pick_water_bottle:VSB-NOBJ,rotate_mug:VSB-NOBJ,rotate_marker:SB-VRB,"
                 "rotate_mug:SB-VRB,rotate_marker:VB-POSE")
SUNK_TOL, MOVED_TOL = 0.01, 0.03
COUNTS = ("off_desk", "sunk", "moved")     # the per-object verdicts summed per phase


def desk_top(spec):
    """(the surface's top as the planner's shared ``Top`` -- the disc of a round table --, its height)."""
    from realm.environments.footprints import surface_top
    surface = next(o for o in spec.objects if o.role == "surface")
    return surface_top(spec), surface.position[2] + surface.extent[2] / 2


def measure(plan, states, phase):
    rows = []
    for i, (spec, state) in enumerate(zip(plan.env_specs, states)):
        top, top_z = desk_top(spec)
        for obj in spec.objects:
            if obj.role in ("surface", "immutable") or obj.fixed_base:
                continue
            m = state.objects.get(obj.name)
            if m is None:
                continue
            c, amin, amax = (np.asarray(v, float) for v in (m.position, m.aabb_min, m.aabb_max))
            over = top.holds(c[0], c[1])
            off = (not np.isfinite(c).all()) or amax[2] < top_z or not over
            rows.append(dict(phase=phase, env=i, run_id=spec.extras.get("run_id"), name=obj.name,
                             role=obj.role, asset=obj.asset, planned=[round(float(v), 4) for v in obj.position],
                             centre=c.round(4).tolist(), bottom=round(float(amin[2] - top_z), 4),
                             off_desk=bool(off), sunk=bool(over and amin[2] < top_z - SUNK_TOL),
                             moved=bool(np.linalg.norm(c[:2] - np.asarray(obj.position[:2])) > MOVED_TOL),
                             dz=round(float(c[2] - obj.position[2]), 4) if np.isfinite(c).all() else None))
    return rows


def _trace_speed(env, plan, limit: float = 5.0):
    """Debug (``REALM_TRACE_SPEED=<m/s>``): after every physics substep print each object (env, name, asset)
    faster than ``limit`` m/s or non-finite, so the first line names the object that blows up a world."""
    import torch

    h = env.h
    step, count = h.sim.step, [0]

    def traced(*a, **k):
        out = step(*a, **k)
        count[0] += 1
        for key, asset in h.objects.items():
            v = asset.data.root_lin_vel_w.torch
            bad = (~torch.isfinite(v).all(dim=1)) | (v.norm(dim=1) > limit)
            for inst in torch.nonzero(bad).flatten().tolist():
                env_id = next((e for e, objs in enumerate(h.env_objects) for o in objs.values()
                               if o.key == key and o.inst == inst), -1)
                name = next((o.name for o in h.env_objects[env_id].values() if o.key == key), key) if env_id >= 0 else key
                asset_id = next((o.asset for o in plan.env_specs[env_id].objects if o.name == name), None) if env_id >= 0 else None
                print(f"TRACE substep {count[0]} env {env_id} {name} ({asset_id}) |v| {float(v[inst].norm()):.2f} "
                      f"pos {[round(float(x), 3) for x in (asset.data.root_pose_w.torch[inst, :3] - h.env_origins[env_id])]}",
                      flush=True)
        return out

    h.sim.step = traced


def run_wave(task, perturbation, num_envs, seed, args, preset, catalog):
    from realm.environments.env import droid_env
    from realm.environments.planner import build_plan
    from realm.rollout import CameraSetup

    plan = build_plan(f"{args.suite}/{task}/default.yaml", perturbation, num_envs,
                      np.random.default_rng(seed), catalog=catalog, robot="DROID", seed=seed,
                      run_ids=list(range(seed, seed + num_envs)))
    env = droid_env(plan, preset, CameraSetup(render=False, record=False), args.device)
    if os.environ.get("REALM_TRACE_SPEED"):
        _trace_speed(env, plan, limit=float(os.environ["REALM_TRACE_SPEED"]))
    try:
        env.reset()
        obs = env.warmup()
        rows = measure(plan, env.states, "warmup")
        action = np.concatenate([obs.joint_pos, np.ones((num_envs, 1))], axis=1)
        for _ in range(args.steps):
            env.step(action)
        return rows + measure(plan, env.states, "hold")
    finally:
        env.close()


def run_cell(task, perturbation, args, preset, catalog):
    try:
        return run_wave(task, perturbation, args.num_envs, args.seed, args, preset, catalog), "wave"
    except NotImplementedError as exc:
        if args.num_envs == 1 or "--num_envs 1" not in str(exc):
            raise
        print(f"    refused as one wave ({exc}); {args.num_envs} one-env waves", flush=True)
        rows = []
        for k in range(args.num_envs):
            wave = run_wave(task, perturbation, 1, args.seed + k, args, preset, catalog)
            rows += [dict(r, env=k) for r in wave]
        return rows, "single"


def summary(rows, phase):
    """Counts per phase and the rest-pose error of the objects still on the desk: settled minus planned
    AABB-centre z (m), median and 95th percentile of its magnitude."""
    sel = [r for r in rows if r["phase"] == phase]
    dz = [abs(r["dz"]) for r in sel if r.get("dz") is not None and not r["off_desk"]]
    rest = dict(dz_med=round(float(np.median(dz)), 4), dz_p95=round(float(np.percentile(dz, 95)), 4)) if dz else {}
    return {k: sum(r[k] for r in sel) for k in COUNTS} | {"objects": len(sel)} | rest


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_preset_args(parser)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--cells", default=DEFAULT_CELLS, help="task:PERTURBATION, comma separated")
    parser.add_argument("--suite", default=DROID_SUITE, help="task directory under realm/config/tasks")
    parser.add_argument("--out", type=Path)
    add_realm_launcher_args(parser)
    args = parser.parse_args()

    preset = resolve_preset_from_args(args)
    all_rows, totals = [], []
    with launch(preset, args, cameras=False):
        from realm.assets.catalog import Catalog
        catalog = Catalog.load()
        for cell in args.cells.split(","):
            task, perturbation = cell.split(":")
            print(f"[cell] {task} {perturbation}", flush=True)
            try:
                rows, mode = run_cell(task, perturbation, args, preset, catalog)
            except Exception as exc:  # the verdict must be printed; Isaac may exit 0 regardless
                traceback.print_exc()
                print("SUPPORT " + json.dumps(dict(cell=cell, crash=f"{type(exc).__name__}: {exc}")), flush=True)
                continue
            for r in rows:
                r["cell"] = cell
                if r["phase"] == "hold" and (r["off_desk"] or r["sunk"]):
                    print(f"    {r['name']} ({r['asset']}) env {r['env']}: centre {r['centre']} "
                          f"bottom {r['bottom']:+.3f} off_desk={r['off_desk']} sunk={r['sunk']}", flush=True)
            line = dict(cell=cell, preset=preset.name, mode=mode, warmup=summary(rows, "warmup"),
                        hold=summary(rows, "hold"))
            print("SUPPORT " + json.dumps(line), flush=True)
            all_rows += rows
            totals.append(line)
        total = {phase: {k: sum(t[phase][k] for t in totals) for k in (*COUNTS, "objects")}
                 for phase in ("warmup", "hold")}
        print("SUPPORT_TOTAL " + json.dumps(dict(preset=preset.name, cells=len(totals), **total)), flush=True)
        if args.out:
            write_json(args.out, dict(totals=totals, rows=all_rows), indent=1)


if __name__ == "__main__":
    main()
