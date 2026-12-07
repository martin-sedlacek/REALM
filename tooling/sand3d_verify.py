"""GPU check of imported sand3d props in a REALM DROID scene (container; the default preset, --sim_preset newton for Newton + OVRTX).

    scripts/run_apptainer.sh python -u tooling/sand3d_verify.py --out /app/tmp/sand3d_verify \
        --reference food_produce_apple_b01 --grasp apple_b01 can_c01 simready:food_produce_apple_b01

Cells (one process, scene torn down and rebuilt between cells, as tests/test_env_smoke.py):

* settle -- every prop under ``--root`` (each ``<name>/model.usda``) plus the ``--reference``
  SimReady packages on a grid on the desk, 10 mm above it. After reset and warm-up the arm holds
  for ``--settle_steps`` control steps (15 Hz). Per prop: finite poses, drift / tilt after the
  first 2 s, the largest per-step motion over the last 2 s and the AABB bottom against the desk
  top. Base, second external and wrist images are saved.
* grasp -- each ``--grasp`` prop alone at (0.5, 0) with ``ee_absolute`` control: a hand servo
  above it, down until the pads straddle its centre (or just below the top of a tall prop),
  close, lift 15 cm, hold. Pass when it rose >= 8 cm. Images at the lift are saved.

Prints one ``[k] ...`` block per cell, writes ``<out>/results.json`` and ends with ``PASSED`` or
``FAILED -- N problem(s)``. Kit exit codes are not trusted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import DEFAULT_SEED  # noqa: E402
from realm.sim.presets import resolve_preset_from_args  # noqa: E402
from tooling.common import add_preset_args, twin_config, write_json  # noqa: E402

DESK_Z = 0.736                       # realm/config/stages/twin_pick_water_bottle.yaml spawn_bbox.z (the table top)
GRID_X = (0.42, 0.58, 0.74)
GRID_Y = (-0.42, -0.21, 0.0, 0.21, 0.42)
DROP = 0.010                         # spawn gap above the desk (m)
SETTLE_SKIP = 30                     # steps (2 s) of drop / settling excluded from drift
LIMITS = dict(drift_mm=2.0, tilt_deg=2.0, speed_mm_per_step=0.5, penetration_mm=3.0)
BASE_TASK = twin_config("pick_water_bottle")   # VERIFY-IN-CONTAINER: this check predates the twin stage
GRASP_XY = (0.50, 0.0)
SERVO_STEP = 0.008                   # command rate limit per control step (m)
APPROACH = 0.06                      # hover above the fingertips' clearance before descending (m)
TIP_CLEARANCE = 0.004                # fingertips above the desk at the grasp height (m)
LIFT = 0.15                          # m
LIFT_PASS_MM = 80
OPEN, CLOSED = 1.0, -1.0             # gripper command
CLOSE_STEPS = 20


def parse_args():
    from realm.sim.launcher import add_realm_launcher_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/data/realm_assets/sand3d", help="imported props (<name>/model.usda)")
    ap.add_argument("--assets", nargs="*", help="prop names under --root (default: all)")
    ap.add_argument("--reference", nargs="*", default=["food_produce_apple_b01"], help="SimReady packages")
    ap.add_argument("--grasp", nargs="*", default=[], help="props to grasp; simready:<package> for references")
    ap.add_argument("--settle_steps", type=int, default=90)
    ap.add_argument("--skip_settle", action="store_true")
    ap.add_argument("--group", type=int, default=4, help="props per settle scene (plus the references)")
    ap.add_argument("--pad_depth", type=float, default=0.135, help="hand frame to finger-pad centre (m)")
    ap.add_argument("--tip_depth", type=float, default=0.155, help="hand frame to fingertips (m)")
    ap.add_argument("--palm_depth", type=float, default=0.105, help="hand frame to the finger base (m)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "tmp" / "sand3d_verify"))
    add_preset_args(ap)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    add_realm_launcher_args(ap)
    return ap.parse_args()


def prop_entry(name, root, position=None, role="distractor"):
    """Task ``objects:`` entry for an imported prop (``SOURCE.json`` beside its model) or ``simready:``."""
    if name.startswith("simready:"):
        from realm.assets.catalog import Catalog

        package = name.split(":", 1)[1]
        e = Catalog.load().get(package)
        extent = list(e.extent)
        entry = dict(name=f"ref_{package}", role=role, kind="simready", asset=package,
                     semantic_class=e.noun)
    else:
        with open(os.path.join(root, name, "SOURCE.json")) as fh:
            facts = json.load(fh)
        extent = facts["extent"]
        entry = dict(name=name, role=role, kind="usd", usd_path=os.path.join(root, name, "model.usda"),
                     bounding_box=extent, native_extent=extent, native_origin_offset=facts["origin_offset"],
                     semantic_class=(facts.get("category") or name).replace("_", " "))
    x, y = position
    entry["position"] = [x, y, DESK_Z + extent[2] / 2 + DROP]
    return entry, extent


def write_task(objects, out_dir, label):
    from realm.config.io import load_yaml
    from realm.environments.planner import resolve_task_cfg_path

    import yaml

    base = load_yaml(resolve_task_cfg_path(BASE_TASK).read_text())
    main = next(o for o in objects if o["role"] == "main")
    noun = main["semantic_class"]
    task = dict(schema=base["schema"], task_type="pick", instruction=f"pick up the {noun}",
                instruction_obj_to_replace=noun, instruction_target_to_replace="",
                instruction_verb_to_replace="pick up", stage=base["stage"],
                camera_extrinsics=base["camera_extrinsics"], objects=objects)
    path = Path(out_dir) / f"task_{label}.yaml"
    path.write_text(yaml.safe_dump(task, sort_keys=False))
    return str(path)


def save_images(obs, out_dir, label):
    from PIL import Image

    saved = []
    for key in ("base_im", "base_im_second", "wrist_im"):
        im = getattr(obs, key, None)
        if im is None or not np.asarray(im).any():
            continue
        path = Path(out_dir) / f"{label}_{key}.png"
        Image.fromarray(np.asarray(im)[0]).save(path)
        saved.append(str(path))
    return saved


def quat_angle_deg(q0, q1):
    """Rotation angle between two unit quaternions (either sign)."""
    d = abs(float(np.dot(np.asarray(q0, float), np.asarray(q1, float))))
    return math.degrees(2 * math.acos(min(1.0, d)))


def build_env(task_path, args, control="joint", multi_view=True):
    from realm.assets.catalog import Catalog
    from realm.environments.env import droid_env
    from realm.environments.planner import build_plan
    from realm.rollout import CameraSetup

    preset = resolve_preset_from_args(args)
    plan = build_plan(task_path, "Default", 1, np.random.default_rng(args.seed), catalog=Catalog.load(),
                      robot="DROID", multi_view=multi_view, control=control, seed=args.seed)
    cameras = CameraSetup(multi_view=multi_view, render=True, record=False)
    return droid_env(plan, preset, cameras, args.device)


def settle_cell(args, names, problems, results, label="settle"):
    """Drop ``names`` and the references on the desk grid, hold the arm, and judge each prop's rest."""
    slots = [(x, y) for x in GRID_X for y in GRID_Y]
    props = names + [f"simready:{p}" for p in args.reference]
    if len(props) > len(slots):
        raise ValueError(f"{len(props)} props for {len(slots)} grid slots")
    objects = []
    for k, (name, pos) in enumerate(zip(props, slots)):
        entry, _ = prop_entry(name, args.root, pos, role="main" if k == 0 else "distractor")
        objects.append(entry)
    env = build_env(write_task(objects, args.out, label), args)
    try:
        obs = env.reset()
        spawn = {o["name"]: np.asarray(env.states[0].obj(o["name"]).position, float).copy() for o in objects}
        obs = env.warmup()
        hold = np.c_[obs.joint_pos, np.ones((1, 1))]
        track = {o["name"]: ([], []) for o in objects}
        for t in range(args.settle_steps):
            obs = env.step(hold, render=t == args.settle_steps - 1, passes=2).obs
            for o in objects:
                s = env.states[0].obj(o["name"])
                track[o["name"]][0].append(np.asarray(s.position, float).copy())
                track[o["name"]][1].append(np.asarray(s.orientation, float).copy())
        images = save_images(obs, args.out, label)
        for o in objects:
            name = o["name"]
            pos, quat = (np.asarray(v) for v in track[name])
            s = env.states[0].obj(name)
            finite = bool(np.isfinite(pos).all() and np.isfinite(quat).all())
            drift = 1000 * float(np.linalg.norm(pos[-1, :2] - pos[SETTLE_SKIP, :2]))
            tilt = quat_angle_deg(quat[SETTLE_SKIP], quat[-1])
            speed = 1000 * float(np.linalg.norm(np.diff(pos[-SETTLE_SKIP:], axis=0), axis=1).max())
            penetration = 1000 * (DESK_Z - float(s.aabb_min[2]))
            row = dict(name=name, kind=o["kind"], finite=finite, drop_mm=round(1000 * float(spawn[name][2] - pos[-1, 2]), 2),
                       drift_mm=round(drift, 3), tilt_deg=round(tilt, 3), speed_mm_per_step=round(speed, 4),
                       penetration_mm=round(penetration, 2), final_position=np.round(pos[-1], 4).tolist())
            bad = [k for k, lim in LIMITS.items() if not row[k] <= lim] + ([] if finite else ["finite"])
            row["settled"] = not bad
            row["cell"] = label
            results["settle"].append(row)
            print(f"    {name:36s} {'OK ' if not bad else 'BAD'} drop {row['drop_mm']:7.2f} mm  drift {row['drift_mm']:6.3f} mm"
                  f"  tilt {row['tilt_deg']:6.3f} deg  speed {row['speed_mm_per_step']:.4f} mm/step"
                  f"  pen {row['penetration_mm']:6.2f} mm {bad or ''}")
            if bad:
                problems.append(f"settle {name}: {bad}")
        results.setdefault("settle_images", []).extend(images)
    finally:
        env.close()


def grasp_cell(args, name, problems, results):
    """Top-down pinch of one prop with ``ee_absolute`` control; passes when it rose ``LIFT_PASS_MM``."""
    entry, extent = prop_entry(name, args.root, GRASP_XY, role="main")
    label = entry["name"]
    env = build_env(write_task([entry], args.out, f"grasp_{label}"), args, control="ee_absolute", multi_view=False)
    try:
        env.reset()
        env.warmup()
        cmd = env.drive._warmup_ee_cmd().copy()

        def hand():
            return np.asarray(env.states[0].ee_position, float)

        # The command point and the hand (panda_hand) are rigidly offset at a fixed orientation:
        # command = hand target + offset, rate-limited, never integrated (an integrating servo
        # winds up against the desk and drives the fingers through the prop).
        offset = cmd[0, :3] - hand()

        def servo(target, grip, steps, render=False):
            obs = None
            goal = np.asarray(target, float) + offset
            for t in range(steps):
                cmd[0, :3] += np.clip(goal - cmd[0, :3], -SERVO_STEP, SERVO_STEP)
                obs = env.step(np.c_[cmd, [[grip]]], render=render and t == steps - 1, passes=2).obs
            return obs

        def log(phase):
            o = env.states[0].obj(label)
            print(f"      {phase:8s} hand {np.round(hand(), 3)} obj {np.round(o.position, 3)} "
                  f"gripper {env.states[0].gripper_joint_pos:.3f}", flush=True)

        obj0 = env.states[0].obj(label)
        c0 = np.asarray(obj0.position, float).copy()
        top = float(obj0.aabb_max[2])
        # pads centred on the prop's centre, fingertips at least 4 mm above the desk, the palm
        # above a tall prop's top (then the pads close just below the top)
        hand_z = max(float(c0[2]) + args.pad_depth, DESK_Z + args.tip_depth + TIP_CLEARANCE, top + args.palm_depth)
        log("start")
        servo([c0[0], c0[1], max(hand_z, top + args.tip_depth) + APPROACH], OPEN, 50)
        log("above")
        servo([c0[0], c0[1], hand_z], OPEN, 40)
        log("down")
        reach_err = 1000 * float(np.linalg.norm(hand() - [c0[0], c0[1], hand_z]))
        for _ in range(CLOSE_STEPS):
            env.step(np.c_[cmd, [[CLOSED]]])
        log("closed")
        obs = servo([c0[0], c0[1], hand_z + LIFT], CLOSED, 40)
        obs = servo([c0[0], c0[1], hand_z + LIFT], CLOSED, 20, render=True)
        log("lifted")
        c1 = np.asarray(env.states[0].obj(label).position, float)
        rise = 1000 * float(c1[2] - c0[2])
        grip = float(obs.gripper[0])
        grasped = env.grasping(0)
        # The gripper fraction reads 1.0 with a SimReady apple held (fingers compliant), so the
        # lift alone is the verdict.
        ok = bool(np.isfinite(c1).all() and rise >= LIFT_PASS_MM)
        row = dict(name=label, rise_mm=round(rise, 1), gripper_fraction=round(grip, 3), grasp_predicate=grasped,
                   reach_error_mm=round(reach_err, 1), extent=extent, lifted=ok,
                   images=save_images(obs, args.out, f"grasp_{label}"))
        results["grasp"].append(row)
        print(f"    {label:36s} {'OK ' if ok else 'BAD'} rise {rise:6.1f} mm  gripper {grip:.3f}  "
              f"grasp predicate {grasped}  reach err {reach_err:.1f} mm")
        if not ok:
            problems.append(f"grasp {label}: rise {rise:.1f} mm, gripper {grip:.3f}")
    finally:
        env.close()


def main():
    from realm.sim.launcher import launch

    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = args.assets or sorted(d for d in os.listdir(args.root)
                                  if os.path.isfile(os.path.join(args.root, d, "model.usda")))
    preset = resolve_preset_from_args(args)
    print(f"preset: {preset}  props: {names}")
    problems, results = [], dict(preset=str(preset), settle=[], grasp=[])
    groups = [names[i:i + args.group] for i in range(0, len(names), args.group)]
    cells = [] if args.skip_settle else [
        (f"settle_{k} {g}", lambda g=g, k=k: settle_cell(args, g, problems, results, f"settle_{k}"))
        for k, g in enumerate(groups)]
    cells += [(f"grasp {g}", lambda g=g: grasp_cell(args, g, problems, results)) for g in args.grasp]
    with launch(preset, args, cameras=True):
        for k, (label, fn) in enumerate(cells):
            print(f"[{k}] {label}", flush=True)
            try:
                fn()
            except Exception as exc:          # the verdict must be printed; Isaac may exit 0 regardless
                problems.append(f"{label}: CRASHED {type(exc).__name__}: {exc}")
                traceback.print_exc()
                print(f"    CRASH: {type(exc).__name__}: {exc}", flush=True)
        results["problems"] = problems
        write_json(os.path.join(args.out, "results.json"), results, indent=1, newline=False)
        print("FAILED -- %d problem(s)" % len(problems) if problems else f"PASSED -- {len(cells)} cells on {preset.name}")
        for p in problems:
            print("  -", p)
        sys.stdout.flush()
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
