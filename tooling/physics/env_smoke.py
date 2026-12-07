"""Build one task, reset, hold the start pose for N steps, and report what moved and what the rubric says.

Saves every camera of env 0 under ``--out/<robot>/<task>[__background][__render][__perturbation]/`` and prints
``CAMINFO`` (camera prims and intrinsics) and ``ENVSMOKE`` (drift, prompts, rubric, timing) JSON lines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from realm.sim.launcher import add_args, start

TRACE_STEPS = 12
TIMED_STEPS = 30
CAMERA_ATTRIBUTES = ("focalLength", "horizontalAperture", "verticalAperture", "horizontalApertureOffset")

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="apple_on_green_plate")
parser.add_argument("--robot", default="G1D")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--out", default="tmp/env_smoke")
parser.add_argument("--background", default="studio")
parser.add_argument("--render", default="fast", help="realm.environments.env.RENDER_PRESETS")
parser.add_argument("--perturbation", default="Default")
parser.add_argument("--resets", type=int, default=0, help="extra resets; each saves every env's head view")
parser.add_argument("--trace", nargs="*", default=[], help="objects whose pose / mass to print over the first steps")
add_args(parser)
args = parser.parse_args()
start(args)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from realm.sim.arrays import N  # noqa: E402
from realm.environments.env import shared_env  # noqa: E402
from realm.sim.launcher import done  # noqa: E402


def output_dir():
    """One directory per configuration; the default background, render preset and perturbation add no suffix."""
    name = args.task
    if args.background != "studio":
        name += "__" + args.background.replace(":", "_")
    if args.render != "fast":
        name += "__" + args.render
    if args.perturbation != "Default":
        name += "__" + args.perturbation
    return Path(args.out) / args.robot / name


def camera_info():
    """The env-0 head and wrist camera prims as authored in USD and as Isaac Lab reports them."""
    info = {}
    try:
        import carb
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        info["rendermode"] = carb.settings.get_settings().get("/rtx/rendermode")
        for name in ("head_left", "left_wrist"):
            camera = env.scene[f"cam_{name}"]
            prim = next(p for p in stage.Traverse()
                        if p.GetName() == f"biman_{name}_cam" and "/env_0/" in str(p.GetPath()))
            info[name] = {
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "K": [round(float(v), 2) for v in N(camera.data.intrinsic_matrices)[0].ravel()],
                "usd": {attribute: prim.GetAttribute(attribute).Get() for attribute in CAMERA_ATTRIBUTES},
                "image": list(N(camera.data.output["rgb"]).shape),
            }
    except Exception as error:  # noqa: BLE001
        info["error"] = repr(error)
    return info


def fluid_counts():
    return None if env.fluid is None else [count.tolist() for count in env.fluid.counts()]


env = shared_env(args.task, robot=args.robot, num_envs=args.num_envs, background=args.background, render=args.render,
              perturbation=args.perturbation)
obs = env.reset()
start_positions = {name: env.object_pose(name)[0].copy() for name in env.objects}
hold = np.tile(env.robot.start_canonical(), (env.num_envs, 1))
traced = [name for name in args.trace if name in env.objects]
for name in traced:
    view = env.scene[env.objects[name]["key"]].root_view
    print("TRACE", name, "mass", N(view.get_masses())[0].tolist(),
          "inertia", [round(float(v), 6) for v in N(view.get_inertias())[0]],
          "pos0", env.object_pose(name)[0][0].round(4).tolist(), flush=True)
for step in range(args.steps):
    obs, stages, _ = env.step(hold, render=False)
    if step < TRACE_STEPS:
        for name in traced:
            print("TRACE", step, name, env.object_pose(name)[0][0].round(4).tolist(), flush=True)
# Rendered control steps: the cost of this render preset / background with these envs.
started = time.time()
for _ in range(TIMED_STEPS):
    obs, stages, _ = env.step(hold, render=True)
sec_per_step = (time.time() - started) / TIMED_STEPS
obs = env.observe(True)   # the frames of the last step's capture (taken at the capture, d2b)
drift = {name: round(float(np.linalg.norm(env.object_pose(name)[0] - start_positions[name], axis=1).max()), 4)
         for name in env.objects}
out = output_dir()
out.mkdir(parents=True, exist_ok=True)
for camera, image in obs["images"].items():
    Image.fromarray(image[0]).save(out / f"{camera}.png")
print("CAMINFO " + json.dumps(camera_info(), default=str), flush=True)
extra_prompts = []
for reset in range(args.resets):
    reset_obs = env.reset()
    for i in range(env.num_envs):
        Image.fromarray(reset_obs["images"]["head_left"][i]).save(out / f"reset{reset}_env{i}.png")
    for name in traced:
        _, quaternions = env.object_pose(name)
        up_z = [float(1 - 2 * (q[1] ** 2 + q[2] ** 2)) for q in quaternions]  # z of the object's z axis (wxyz)
        print("RESET", reset, name, "pos_torso", [np.round(p, 3).tolist() for p in env.poses.object_pose_torso(name)],
              "up_z", np.round(up_z, 3).tolist(), "fluid", fluid_counts(), flush=True)
    extra_prompts.append(env.prompts)
print("ENVSMOKE " + json.dumps({
    "extra_reset_prompts": extra_prompts,
    "sec_per_rendered_step": round(sec_per_step, 4),
    "render": args.render,
    "background": args.background,
    "task": args.task,
    "robot": args.robot,
    "placeholders": env.placeholders,
    "unsupported": env.scorer.unsupported,
    "drift_m_after_hold": drift,
    "prompts": env.prompts,
    "fluid": None if env.fluid is None else {
        "n": env.fluid.n,
        "in_target_source": fluid_counts(),
        "in_source_at_reset": env.scorer.one.reference.source0.tolist(),
    },
    "stages": env.scorer.stages,
    "done_env0": env.scorer.done[0].tolist(),
    "state0": [round(float(v), 3) for v in obs["state"][0]],
    "image_shapes": {camera: list(image.shape) for camera, image in obs["images"].items()},
}), flush=True)
done()  # Kit hangs on close; results are printed
