"""Render one gallery cell: the step-0 camera images of its examples, after the reset has settled. GPU.

    ./scripts/run_apptainer.sh python -u tooling/gallery/render.py --sim_preset physx --viz none \
        --cell rotate_mug:V-SC --suite /logs/suite --out /logs

One process per cell. The examples are rollouts of the evaluation (``tooling/gallery/cells.py``); their
specs are built into one scene (one scene per example where the evaluation runs one env per wave: V-BG,
and what the engine's layout refuses), then ``reset()`` and ``warmup()`` exactly as ``realm.eval`` does
before the first policy query. The observation ``warmup()`` returns is what the policy would be handed
at step 0: the exterior camera(s) and the wrist camera at the evaluation's resolution, V-AUG applied.

Writes ``<out>/cells/<task>__<KIND>.json`` (status ``ok`` | ``refused`` | ``crashed``) and the JPEGs
under ``<out>/img/<task>/<KIND>/``. ``<out>/cells/<task>__<KIND>.attempt`` is written before the
simulator starts; an attempt without a cell file is a crash that left no verdict (the index shows it as
crashed). Prints one ``GALLERY_CELL {...}`` line: Kit's exit code says nothing.

Each example also records where its objects are after the settle (``tooling/placement/support_probe.py``
``measure``: off the support, moved more than 3 cm from the planned spot) and the mean / spread of each
image, so a black frame or an object on the floor is flagged in the index without opening the image.
"""
from __future__ import annotations

from realm.sim import newton_access
import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import DEFAULT_SEED, DROID_SUITE  # noqa: E402
from realm.sim.presets import resolve_preset_from_args  # noqa: E402
from tooling.common import add_preset_args  # noqa: E402
from tooling.gallery import cells  # noqa: E402

BLANK_STD = 3.0     # an image whose pixel spread is below this is flagged as blank
THUMB_WIDTH = 320


def save_jpeg(path: Path, image, quality: int, width: int | None = None):
    import cv2

    bgr = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2BGR)
    if width is not None and bgr.shape[1] > width:
        bgr = cv2.resize(bgr, (width, round(bgr.shape[0] * width / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"could not write {path}")


def image_stats(image) -> dict:
    return dict(mean=round(float(image.mean()), 1), std=round(float(image.std()), 1),
                size=[int(image.shape[1]), int(image.shape[0])])


def settle_summary(rows) -> dict:
    "What the settle did to one example's objects (``support_probe.measure`` rows)."
    return dict(
        objects=len(rows),
        off_support=[f"{r['name']} ({r['asset'] or r['role']})" for r in rows if r["off_desk"]],
        moved=[f"{r['name']} {100 * ((r['centre'][0] - r['planned'][0]) ** 2 + (r['centre'][1] - r['planned'][1]) ** 2) ** 0.5:.0f} cm"
               for r in rows if r["moved"] and not r["off_desk"]])


def example_flags(example: dict, physics) -> list:
    "The automatic flags of one rendered example, shown in the index."
    return ([f"blank image: {c}" for c, s in example["image_stats"].items() if s["std"] < BLANK_STD]
            + [f"nonfinite state or ejection: {f['body'].rsplit('/', 1)[-1]}" for f in (physics or {}).get("failures", [])]
            + [f"off the support after the settle: {n}" for n in example["settle"]["off_support"]]
            + [f"moved from its planned spot: {n}" for n in example["settle"]["moved"]])


def scene_plans(plan, kind, preset, catalog):
    "The scenes the evaluation would build for this plan: one, or one per env (``realm.environments.waves``)."
    from realm.environments.waves import one_env_plans, serial_required, wave_plans
    from realm.sim.scene_builder import _body_count_factory

    background = plan.env_specs[0].extras["background"]
    reason = serial_required(kind, "droid", background)
    if reason is not None:
        return one_env_plans(plan), f"one env per scene: {reason}"
    from realm.assets.shipped import engine_plan

    plans = wave_plans(engine_plan(plan, preset.physics_family), preset.physics_family, _body_count_factory(catalog))
    return plans, "one scene" if len(plans) == 1 else "one env per scene: the engine's layout refuses the wave"


def _env_physics(physics, env: int) -> dict:
    "The Newton monitor's verdict restricted to the bodies of one env."
    def mine(rows):
        return [b for b in rows if f"/env_{env}/" in b["body"]]

    return dict(peak_object_mps=round(max((b["peak_level_mps"] for b in mine(physics["bodies"])), default=0.0), 3),
                failures=mine(physics["failures"]))


def render_scene(plan, preset, args):
    "[(images {camera: HxWx3 uint8}, settle rows, physics or None)] per env of ``plan``, from the step-0 observation."
    import numpy as np

    from tooling.placement.support_probe import measure

    from realm.environments.env import droid_env
    from realm.rollout import CameraSetup

    env = droid_env(plan, preset, CameraSetup(multi_view=args.multi_view, render=True, record=False), args.device)
    monitor = None
    if preset.physics_family == "newton":
        # Read-only in-graph check of every solver integration (realm/sim/newton_monitor.py): nonfinite
        # states and near-spawn object speeds, attached before the reset as the twin verifier does.
        from realm.sim.newton_monitor import NewtonMonitor

        monitor = NewtonMonitor(newton_access.model(), newton_access.solver())
    try:
        env.reset()
        obs = env.warmup()
        rows = measure(plan, env.states, "step0")
        physics = monitor.result() if monitor is not None else None
        out = []
        for i in range(plan.num_envs):
            images = {"external_0": np.asarray(obs.base_im[i]), "wrist": np.asarray(obs.wrist_im[i])}
            if obs.base_im_second is not None:
                images["external_1"] = np.asarray(obs.base_im_second[i])
            out.append((images, [r for r in rows if r["env"] == i],
                        _env_physics(physics, i) if physics is not None else None))
        return out
    finally:
        if monitor is not None:
            monitor.close()
        env.close()


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell", required=True, help="task:KIND")
    parser.add_argument("--out", type=Path, required=True, help="gallery directory")
    parser.add_argument("--suite", default=DROID_SUITE, help="task directory under realm/config/tasks, or absolute")
    add_preset_args(parser, default="physx")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--examples", type=int, default=cells.EXAMPLES)
    parser.add_argument("--multi_view", action="store_true",
                        help="also build and show external_1 (not the evaluation default; changes V-VIEW plans)")
    parser.add_argument("--jpeg_quality", type=int, default=85)
    add_realm_launcher_args(parser)
    args = parser.parse_args()

    task, kind = args.cell.split(":")
    name = cells.cell_name(task, kind)
    cell_path = args.out / "cells" / f"{name}.json"
    task_cfg_path = f"{args.suite}/{task}/default.yaml"
    preset = resolve_preset_from_args(args)
    started = time.time()
    from realm.version import git_revision, realm_version

    base = dict(task=task, kind=kind, seed=args.seed, suite=str(args.suite), preset=preset.name,
                collider_rules=os.environ.get("REALM_COLLIDER_RULES", "auto"), multi_view=args.multi_view,
                version=realm_version(), commit=git_revision(), node=socket.gethostname(),
                job=os.environ.get("SLURM_JOB_ID"), log=f"logs/{name}.log")

    def finish(record):
        record = dict(base, **record, wall_s=round(time.time() - started, 1))
        cells.write_json(cell_path, record)
        print("GALLERY_CELL " + json.dumps({k: record.get(k) for k in ("task", "kind", "status", "reason", "distinct", "flags", "wall_s")}),
              flush=True)

    from realm.assets.catalog import Catalog

    catalog = Catalog.load()
    record, selection = cells.plan_cell(task_cfg_path, kind, seed=args.seed, catalog=catalog, count=args.examples,
                                        multi_view=args.multi_view)
    if selection is None:
        finish(record)
        return
    cells.write_json(cell_path.with_suffix(".attempt"), dict(base, started=time.strftime("%FT%TZ", time.gmtime())))

    from realm.environments.spec import ScenePlan

    specs = [e["spec"] for e in selection["examples"]]
    plan = ScenePlan(env_specs=specs, perturbation=kind, seed=args.seed, version=realm_version(), task=specs[0].task,
                     run_ids=[e["run_id"] for e in selection["examples"]])
    image_dir = args.out / "img" / task / kind
    try:
        with launch(preset, args, cameras=True):
            plans, mode = scene_plans(plan, kind, preset, catalog)
            print(f"[gallery] {args.cell}: {len(specs)} examples (rollouts {plan.run_ids}, {selection['distinct']} distinct "
                  f"plans in the first {selection['planned']}), {mode}", flush=True)
            rendered = []
            for scene in plans:
                rendered += render_scene(scene, preset, args)
            flags = 0
            for example, (images, rows, physics) in zip(record["examples"], rendered):
                example["images"], example["image_stats"] = {}, {}
                for camera, image in images.items():
                    rel = f"img/{task}/{kind}/ex{example['index']}_{camera}.jpg"
                    save_jpeg(args.out / rel, image, args.jpeg_quality)
                    example["images"][camera] = rel
                    example["image_stats"][camera] = image_stats(image)
                if example["index"] == 0:
                    save_jpeg(image_dir / "thumb.jpg", images["external_0"], 80, THUMB_WIDTH)
                    record["thumb"] = f"img/{task}/{kind}/thumb.jpg"
                example["settle"] = settle_summary(rows)
                if physics is not None:
                    example["physics"] = physics
                example["flags"] = example_flags(example, physics)
                flags += len(example["flags"])
            if len(rendered) != len(record["examples"]):
                raise RuntimeError(f"{len(rendered)} envs rendered for {len(record['examples'])} examples")
            finish(dict(record, status="ok", mode=mode, flags=flags))
    except Exception as exc:  # noqa: BLE001  (the verdict must be written; Isaac may exit 0 regardless)
        traceback.print_exc()
        finish(dict(record, status="crashed", reason=f"{type(exc).__name__}: {str(exc)[:400]}"))


if __name__ == "__main__":
    main()
