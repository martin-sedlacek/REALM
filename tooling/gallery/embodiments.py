"""One settled Default scene image per current twin and embodiment; no robot actions."""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tooling.common import TWIN_TASKS, executes, twin_background, twin_config, write_json  # noqa: E402

from realm.config.shared import DEFAULT_SEED  # noqa: E402
from realm.robots.manipulators import PARKED_PROFILES  # noqa: E402

ROBOTS = ("DROID", "G1", "G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control")
EMBODIMENTS = tuple(robot for robot in ROBOTS if robot not in PARKED_PROFILES)
#: The twins every embodiment executes (realm/config/robot_tasks.yaml): a rendered scene is an executed one.
TASKS = tuple(task for task in TWIN_TASKS if all(executes(robot, task) for robot in EMBODIMENTS))
#: The overview camera looks at the point halfway between the robot and the surface centre, 5 cm above
#: the table top, from this offset (m, env frame: behind-right of the robot, above the table).
OVERVIEW_EYE_OFFSET = (-1.2, -1.8, 1.15)
OVERVIEW_CAMERA = dict(width=1280, height=960, focal_length=24.0, horizontal_aperture=36.0)


def overview(camera, surface_centre, table_top):
    import numpy as np
    from scipy.spatial.transform import Rotation

    target = np.array([float(surface_centre[0]) / 2, float(surface_centre[1]) / 2, table_top + 0.05])
    eye = target + list(OVERVIEW_EYE_OFFSET)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(-forward, right)
    return dict(camera, position=eye.tolist(), orientation=Rotation.from_matrix(
        np.column_stack([right, up, -forward])).as_quat().tolist(), **OVERVIEW_CAMERA)


COMPACT_EMBODIMENTS = ("DROID", "G1D", "YAM_crank_bimanual_aligned_pd_control")
STYLE = '<style>body{font:15px sans-serif;margin:20px;background:#181b20;color:#eee}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #444}img{display:block}thead{position:sticky;top:0;background:#181b20}a{color:#9cd}figure{display:inline-block;margin:8px}figcaption{padding:6px}</style>'


def thumbnail(src, width=320):
    src = html.escape(src)
    return f'<a href="{src}"><img loading="lazy" src="{src}" width="{width}"></a>'


def camera_examples(out):
    sections = ['<h2>Actual camera views</h2><p>Configured camera poses; image dimensions are recorded per view. No overview-camera replacement.</p>']
    for robot in COMPACT_EMBODIMENTS:
        sections.append(f'<h3>{robot}</h3>')
        path = out / "camera_views" / f"{robot}.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        if record.get("status") != "ok":
            sections.append('<p>Camera examples pending.</p>')
            continue
        sections.append(f'<p>Task: {html.escape(record["task"])}</p>')
        for name, src in record["views"].items():
            sections.append(f'<figure>{thumbnail(src, 280)}<figcaption>{html.escape(name)}</figcaption></figure>')
    return ''.join(sections)


def build(out):
    records = []
    for task in TASKS:
        for robot in EMBODIMENTS:
            path = out / "cells" / f"{robot}__{task}.json"
            record = json.loads(path.read_text()) if path.exists() else dict(status="pending")
            records.append(dict(robot=robot, task=task, **record))
    by_cell = {(r["robot"], r["task"]): r for r in records}
    write_json(out / "summary.json", records, newline=False)
    for filename, robots, compact in (("index.html", EMBODIMENTS, False),
                                      ("index_compact.html", COMPACT_EMBODIMENTS, True)):
        rows = []
        for task in TASKS:
            cells = []
            for robot in robots:
                record = by_cell[robot, task]
                cell = thumbnail(record["image"]) if record["status"] == "ok" else html.escape(record.get("reason", record["status"]))
                cells.append(f'<td>{cell}</td>')
            rows.append(f'<tr><th>{html.escape(task)}</th>{"".join(cells)}</tr>')
        nav = '<a href="index.html">Full gallery</a> · <a href="index_compact.html">Compact gallery + actual cameras</a>'
        page = '<!doctype html><meta charset="utf-8"><title>Default tasks by embodiment</title>' + STYLE + nav
        page += '<h1>Default tasks by embodiment</h1><p>Eight active twins · PhysX + Kit · no robot actions. Supported families: DROID, YAM and G1D. Drawers and G1 profiles remain parked.</p>'
        page += '<table><thead><tr><th>Task</th>' + ''.join(f'<th>{robot}</th>' for robot in robots)
        page += '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
        if compact:
            page += camera_examples(out)
        (out / filename).write_text(page)
    print(json.dumps(dict(ok=sum(r['status'] == 'ok' for r in records), total=len(records))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--full-res", action="store_true", help="use calibrated native sensor resolutions")
    parser.add_argument("--camera-views", action="store_true", help="capture original configured cameras, without the overview replacement")
    parser.add_argument("--robot", choices=EMBODIMENTS)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    from realm.sim.launcher import add_args

    add_args(parser)
    args = parser.parse_args(argv)
    if args.build:
        build(args.out)
        return
    if args.robot is None or args.task is None:
        parser.error("rendering needs --robot and --task")
    import numpy as np

    from tooling.gallery.render import save_jpeg
    from realm.version import git_revision

    stem = f"{args.robot}__{args.task}"
    cfg = twin_config(args.task)
    background = twin_background(args.task)
    record = dict(status="crashed", kind="Default", seed=args.seed, commit=git_revision())
    path = (args.out / "camera_views" / f"{args.robot}.json" if args.camera_views
            else args.out / "cells" / f"{stem}.json")

    def publish():
        write_json(path, record, newline=False)
        print("EMBODIMENT_RENDER " + json.dumps(record), flush=True)

    def persist(image, plan):
        if args.camera_views:
            views = {}
            for name, pixels in image.items():
                relative = f"camera_views/img/{stem}__{name}.jpg"
                save_jpeg(args.out / relative, pixels, 90)
                views[name] = relative
            record.update(status="ok", task=args.task, views=views,
                          view_sizes={name: [int(pixels.shape[1]), int(pixels.shape[0])] for name, pixels in image.items()})
        else:
            relative = f"img/{stem}.jpg"
            save_jpeg(args.out / relative, image, 90)
            record.update(status="ok", image=relative, size=[int(image.shape[1]), int(image.shape[0])])
        write_json(path.with_suffix(".plan.json"), plan, newline=False)
        publish()

    shared = args.robot != "DROID"
    try:
        if shared:
            from realm.sim.launcher import start
            start(args, cameras=True)
            from realm.environments.env import shared_env
            from realm.environments.shared_planner import build_plan
            from realm.environments.twin_transfer import shared_view
            from realm.robots.manipulators import ROBOTS as MANIPULATORS

            profile = MANIPULATORS[args.robot]()
            profile.full_res = args.full_res
            # The wave dict, run as it is: the overview camera replaces its review camera.
            plan = shared_view(build_plan(cfg, profile, np.random.default_rng(args.seed), [0], "Default", background,
                                          seed=args.seed), profile)
            twin = plan["task"]["scene"]["droid_twin"]
            surface = next(o for o in twin["scenery"] if o["role"] == "surface")
            top = float(plan["task"]["scene"]["table_z_in_torso"] + MANIPULATORS[args.robot]().torso_in_base()[2, 3])
            if not args.camera_views:
                twin["review_camera"] = overview(twin["review_camera"], surface["position"], top)

            env = shared_env(cfg, robot=args.robot, num_envs=1, seed=args.seed,
                          cameras=True, perturbation="Default", background=background, plan=plan,
                          full_res=args.full_res)
            try:
                obs = env.reset()
                image = ({name: np.asarray(pixels[0]) for name, pixels in obs["images"].items()}
                         if args.camera_views else np.asarray(obs["images"]["scene"][0]))
                plan = env.plan
            finally:
                env.close()
            persist(image, plan)
        else:
            from realm.sim.launcher import launch
            from realm.sim.presets import resolve_preset

            preset = resolve_preset("physx")
            with launch(preset, args, cameras=True, full_res=args.full_res):
                from realm.environments.planner import build_plan
                from realm.environments.env import droid_env
                from realm.rollout import CameraSetup

                plan = build_plan(cfg, "Default", 1, np.random.default_rng(args.seed), seed=args.seed,
                                  multi_view=args.camera_views, full_res=args.full_res)
                plan.env_specs[0].extras["background"] = background
                from dataclasses import asdict
                from realm.environments.spec import CameraSpec

                spec = plan.env_specs[0]
                surface = next(o for o in spec.objects if o.role == "surface")
                if not args.camera_views:
                    spec.cameras = [CameraSpec(**overview(asdict(camera), surface.position,
                        surface.position[2] + surface.height / 2)) if camera.name == "external_0" else camera
                        for camera in spec.cameras]
                env = droid_env(plan, preset, CameraSetup(multi_view=args.camera_views, render=True, record=False),
                               args.device, full_res=args.full_res)
                try:
                    env.reset()
                    obs = env.warmup()
                    if args.camera_views:
                        image = {"external_0": np.asarray(obs.base_im[0]), "wrist": np.asarray(obs.wrist_im[0])}
                        if obs.base_im_second is not None:
                            image["external_1"] = np.asarray(obs.base_im_second[0])
                    else:
                        image = np.asarray(obs.base_im[0])
                    plan = plan.to_dict()
                finally:
                    env.close()
                # Kit can terminate Python during launcher teardown. Publish the
                # completed image and verdict before leaving its context.
                persist(image, plan)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        record["reason"] = f"{type(exc).__name__}: {exc}"
    publish()
    if shared:
        from realm.sim.launcher import done
        done(0 if record["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
