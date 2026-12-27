"""DROID env smoke test: build, reset, warm up, step, tear down and rebuild. Container + GPU.

    python tests/test_env_smoke.py                      # smoke preset (Newton + Warp rasterizer)
    python tests/test_env_smoke.py --sim_preset physx --viz none
    python tests/test_env_smoke.py --print-robot        # dump joint / body names (fix droid.yaml)

Script-style (tests/run_suite.py): prints one `[k] ...` line per cell and ends with
`PASSED -- ...` or `FAILED -- N problem(s)`. Exit codes are not trusted (Isaac exits 0 on
unhandled exceptions), so every verdict is printed before the simulator is closed.

Cells: two-env Default plans for the green-block task, banana task (raised panorama floor)
and switch task (articulated prop). Each is reset, warmed up, stepped with debug reset-pose
commands and checked for observations, state, contacts and task progress. PhysX also checks
that a static mounting desk exists in every clone and meets the robot's base height.
Scenes are closed and rebuilt in one process to exercise teardown.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from realm.sim.presets import PRESET_NAMES, resolve_preset_from_args

CELLS = [
    # (label with the task index into SUPPORTED_TASKS, task config path)
    ("task 0 put_green_block_into_bowl", "REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml"),
    ("task 3 put_banana_into_box", "REALM_DROID10_TWIN/put_banana_into_box/default.yaml"),  # raised visual floor
    ("task 7 push_switch", "REALM_DROID10_TWIN/push_switch/default.yaml"),   # the articulated custom asset path
]
NUM_ENVS = 2
DEBUG_STEPS = 5


def parse_args():
    from realm.sim.launcher import add_realm_launcher_args

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim_preset", default="smoke", choices=PRESET_NAMES)
    parser.add_argument("--physics", default=None)
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_envs", type=int, default=NUM_ENVS)
    parser.add_argument("--no_render", action="store_true", help="build no cameras")
    parser.add_argument("--multi_view", action="store_true")
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--segmentation", action="store_true")
    parser.add_argument("--robot", default="DROID", choices=("DROID", "DROID_ee_control", "DROID_ee_delta_control"))
    parser.add_argument("--control", default="joint", choices=("joint", "ee_absolute", "ee_delta"))
    parser.add_argument("--motion", action="store_true", help="also verify commanded joint/Cartesian motion")
    parser.add_argument("--print-robot", action="store_true", help="print the robot's joint and body names")
    parser.add_argument("--all_tasks", action="store_true", help="check every built REALM10 twin scene")
    parser.add_argument("--steps", type=int, default=DEBUG_STEPS, help="hold steps after warmup")
    parser.add_argument("--scene_report_dir", type=Path, help="save scene states and warmup/final camera frames")
    add_realm_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.scene_report_dir and args.no_render:
        parser.error("--scene_report_dir requires cameras")
    return args


def check(problems, condition, message):
    if not condition:
        problems.append(message)
        print(f"    FAIL: {message}")
    return condition


def scene_evidence(env, obs, directory, task_cfg, phase):
    """Record measured geometry for review; displacement alone is not a physical verdict."""
    from PIL import Image

    folder = directory / Path(task_cfg).parent.name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (spec, state) in enumerate(zip(env.plan.env_specs, env.states)):
        objects = []
        for obj in spec.objects:
            measured = state.objects.get(obj.name)
            if measured is None:
                continue
            objects.append(dict(name=obj.name, role=obj.role, planned_position=obj.position,
                                planned_orientation=obj.orientation,
                                position=np.asarray(measured.position).tolist(),
                                orientation=np.asarray(measured.orientation).tolist(),
                                aabb_min=np.asarray(measured.aabb_min).tolist(),
                                aabb_max=np.asarray(measured.aabb_max).tolist(),
                                joint_pos=None if measured.joint_pos is None else float(measured.joint_pos),
                                joint_limits=None if measured.joint_limits is None
                                else [float(x) for x in measured.joint_limits]))
        rows.append(dict(env=index, objects=objects, robot_joint_pos=obs.joint_pos[index].tolist(),
                         self_contact=bool(state.robot_self_contact),
                         env_contact=bool(state.robot_env_contact),
                         finger_contact_force={k: np.asarray(v).tolist()
                                               for k, v in state.finger_contact_force.items()},
                         robot_contact_force={k: float(v) for k, v in state.robot_contact_force.items()}))
        for name, frames in (("external_0", obs.base_im), ("external_1", obs.base_im_second),
                             ("wrist", obs.wrist_im)):
            if frames is not None:
                Image.fromarray(frames[index]).save(folder / f"{phase}_env{index}_{name}.png")
    (folder / f"{phase}.json").write_text(json.dumps(rows, indent=2) + "\n")


def run_cell(label, task_cfg, args, problems):
    import torch

    from realm.assets.catalog import Catalog
    from realm.environments.env import droid_env
    from realm.environments.planner import build_plan
    from realm.run.rollout import CameraSetup

    preset = resolve_preset_from_args(args)
    rng = np.random.default_rng(args.seed)
    catalog = Catalog.load()
    plan = build_plan(task_cfg, "Default", args.num_envs, rng, catalog=catalog, robot=args.robot,
                      multi_view=args.multi_view, control=args.control, seed=args.seed)
    cameras = CameraSetup(multi_view=args.multi_view, render=not args.no_render, record=False,
                          depth=args.depth, segmentation=args.segmentation)
    env = droid_env(plan, preset, cameras, args.device)
    try:
        handles = env.handles
        if args.print_robot:
            print("    joint_names:", handles.robot.joint_names)
            print("    body_names :", handles.robot.body_names)
        print(f"    layouts={len(handles.layout.combinations)} objects={[p.key for p in handles.layout.objects]} "
              f"cameras={sorted(handles.cameras)} sensors={sorted(handles.sensors)}")
        obs = env.reset()
        obs = env.warmup()
        if args.scene_report_dir:
            scene_evidence(env, obs, args.scene_report_dir, task_cfg, "warmup")
        n = args.num_envs
        if preset.physics_family == "physx":
            from pxr import Usd, UsdGeom, UsdPhysics

            bounds = UsdGeom.BBoxCache(0, ["default", "render"])
            origins = np.asarray(handles.scene.env_origins.cpu())
            for i, env_path in enumerate(handles.scene.env_prim_paths):
                desk = handles.scene.stage.GetPrimAtPath(env_path + "/DroidMountingDesk")
                check(problems, bool(desk), f"{label} env {i}: DROID mounting desk missing")
                if desk:
                    for part in Usd.PrimRange(desk, Usd.TraverseInstanceProxies()):
                        if part.HasAPI(UsdPhysics.RigidBodyAPI):
                            check(problems, UsdPhysics.RigidBodyAPI(part).GetRigidBodyEnabledAttr().Get() is False,
                                  f"{label} env {i}: mounting desk body is not static: {part.GetPath()}")
                    top = bounds.ComputeWorldBound(desk).ComputeAlignedRange().GetMax()[2]
                    robot = plan.env_specs[i].robot
                    mount = robot.position[2] + (robot.base_height or handles.definition.base_height) + origins[i, 2]
                    check(problems, abs(top - mount) < .002,
                          f"{label} env {i}: desk top {top} does not meet mount {mount}")
        check(problems, obs.joint_pos.shape == (n, 7), f"{label}: joint_pos shape {obs.joint_pos.shape}")
        check(problems, obs.gripper.shape == (n,) and np.all((obs.gripper >= 0) & (obs.gripper <= 1)),
              f"{label}: gripper {obs.gripper}")
        check(problems, obs.ee_pos.shape == (n, 3) and obs.ee_quat.shape == (n, 4), f"{label}: ee shapes")
        check(problems, np.allclose(np.linalg.norm(obs.ee_quat, axis=1), 1.0, atol=1e-3), f"{label}: ee_quat not unit")
        for name, image in (("base_im", obs.base_im), ("wrist_im", obs.wrist_im)):
            check(problems, image.dtype == np.uint8 and image.ndim == 4 and image.shape[0] == n and image.shape[-1] == 3,
                  f"{label}: {name} shape/dtype {image.shape} {image.dtype}")
            if not args.no_render:
                check(problems, int(image.max()) > 0, f"{label}: {name} is all zeros after rendering")
        if args.multi_view:
            check(problems, obs.base_im_second is not None, f"{label}: no second image with --multi_view")

        reset_q = np.asarray(plan.env_specs[0].robot.reset_joint_pos, float)
        check(problems, np.allclose(obs.joint_pos, reset_q, atol=0.15),
              f"{label}: arm not at reset pose after warmup (max err {np.abs(obs.joint_pos - reset_q).max():.3f})")
        check(problems, np.all(obs.ee_pos[:, 2] > 0.5), f"{label}: EE z {obs.ee_pos[:, 2]} not above the column")

        for i, state in enumerate(env.states):
            spec = plan.env_specs[i]
            main = state.obj(spec.main_object().name)
            check(problems, np.all(np.isfinite(main.position)) and np.all(main.aabb_max >= main.aabb_min),
                  f"{label} env {i}: main AABB invalid {main.aabb_min} {main.aabb_max}")
            check(problems, np.linalg.norm(main.position[:2]) < handles.layout.env_spacing,
                  f"{label} env {i}: main object {main.position} outside its env frame")
            check(problems, state.finger_positions.shape == (2, 3), f"{label} env {i}: finger_positions shape")
            check(problems, set(state.finger_contact_force) == {spec.main_object().name}, f"{label} env {i}: finger forces keys")
            check(problems, not state.robot_self_contact, f"{label} env {i}: self-contact reported at rest "
                  "(adjacent-link mask / sensor column order -- see DroidReader._build_self_mask)")
            if spec.main_object().is_articulated:
                check(problems, main.joint_pos is not None and main.joint_limits is not None,
                      f"{label} env {i}: articulated main has no joint state")
                lo, hi = main.joint_limits
                check(problems, lo - 1e-3 <= main.joint_pos <= hi + 1e-3,
                      f"{label} env {i}: joint {main.joint_pos} outside limits {main.joint_limits}")
        stages = env.stage_done(0)
        check(problems, len(stages) > 0, f"{label}: no progression stages (planner module missing?)")

        base = env.drive._warmup_ee_cmd() if args.control != "joint" else obs.joint_pos
        action = np.concatenate([base, np.ones((n,1))], axis=1)
        if args.depth:
            check(problems, bool(obs.depth) and all(np.isfinite(v).any() and np.nanmax(v) > 0 for v in obs.depth.values()),
                  f"{label}: missing or empty depth")
        if args.segmentation:
            check(problems, bool(obs.masks) and any(v.max() > 0 for v in obs.masks.values()),
                  f"{label}: no labelled foreground in segmentation")
        for t in range(args.steps):
            result = env.step(action, render=(not args.no_render) and t == args.steps - 1)
            obs, progression = result.obs, result.stages.mean(axis=1)   # done stages are a prefix: completed / K
            check(problems, progression.shape == (n,) and np.all((progression >= 0) & (progression <= 1)),
                  f"{label}: progression {progression} at step {t}")
            check(problems, np.isfinite(obs.joint_pos).all() and np.isfinite(obs.ee_pos).all(),
                  f"{label}: nonfinite robot state at step {t}")
            for i, state in enumerate(env.states):
                for name, obj in state.objects.items():
                    check(problems, np.isfinite(obj.position).all() and np.isfinite(obj.orientation).all()
                          and np.isfinite(obj.aabb_min).all() and np.isfinite(obj.aabb_max).all()
                          and np.all(obj.aabb_max >= obj.aabb_min),
                          f"{label} env {i}: invalid object state for {name} at step {t}")
        if args.scene_report_dir:
            scene_evidence(env, obs, args.scene_report_dir, task_cfg, "hold")
        if args.motion:
            check_motion(env, args.control, problems)
        ee_pos, ee_quat = env.ee_pose(0)
        check(problems, ee_pos.shape == (3,) and ee_quat.shape == (4,), f"{label}: ee_pose shapes")
        sc, ec = env.contact_pair(0)
        check(problems, isinstance(sc, bool) and isinstance(ec, bool), f"{label}: contact_pair types")
        robot_pose = env.to_robot_frame(0, np.concatenate([ee_pos, [0, 0, 0]]))
        check(problems, robot_pose.shape == (6,), f"{label}: to_robot_frame shape")
        _ = env.grasping(0), env.placed_on_target(0)
        stage = next((s for s, done in env.stage_done(0).items() if not done), None)
        print(f"    ok: {args.steps} steps, progression={progression}, stage={stage}, "
              f"ee_robot_frame={np.round(robot_pose[:3], 3)}")
        if "cuda" in args.device:
            torch.cuda.synchronize()
    finally:
        env.close()


def ee_motion(start, finish, mode):
    from scipy.spatial.transform import Rotation

    p0, q0 = start
    p1, q1 = finish
    r0, r1 = Rotation.from_quat(q0), Rotation.from_quat(q1)
    angular = ((r1.as_euler("xyz") - r0.as_euler("xyz") + np.pi) % (2*np.pi) - np.pi
               if mode == "ee_absolute" else (r1*r0.inv()).as_rotvec())
    return np.c_[p1-p0, angular]


def check_motion(env, mode, problems):
    # EEControl's root-frame xyzw pose uses Isaac Lab 3.0.0 utils/math.py:859.
    # VERIFY-IN-CONTAINER: both signs of every axis, on both DROID assets/backends.
    def pose():
        return tuple(v.copy() for v in env.drive._ee.ee_pose_in_root())

    for axis in range(7 if mode == "joint" else 6):
        for sign in (-1, 1):
            env.reset()
            obs = env.warmup(renders=0)
            if mode == "joint":
                start = obs.joint_pos.copy()
                command = start.copy()
                command[:, axis] += sign*.08
                steps, threshold = 30, .025
            else:
                start = pose()
                command = env.drive._warmup_ee_cmd().copy()
                amount = (.02 if axis < 3 else .06) if mode == "ee_absolute" else (.002 if axis < 3 else .004)
                command[:, axis] += sign*amount
                steps, threshold = 15, .003 if axis < 3 else .01
            for _ in range(steps):
                obs = env.step(np.c_[command, np.ones(env.num_envs)]).obs
            motion = obs.joint_pos - start if mode == "joint" else ee_motion(start, pose(), mode)
            passed = bool(np.isfinite(motion).all() and np.all(sign*motion[:, axis] > threshold))
            check(problems, passed, f"{mode} axis {axis} sign {sign}: insufficient or reversed response {motion}")
            print("DROID_RESPONSE " + json.dumps(dict(mode=mode, axis=axis, sign=sign, passed=passed,
                                                       minimum=threshold, delta=motion.tolist())), flush=True)


def main():
    from realm.sim.launcher import launch

    args = parse_args()
    cells, skipped = CELLS, []
    if args.all_tasks:
        from realm.run.eval import SUPPORTED_TASKS
        from tests._paths import droid_scene_cells

        cells, skipped = droid_scene_cells(SUPPORTED_TASKS)
    for label, reason in skipped:
        print(f"{label}: SKIP {reason}", flush=True)
    problems = []
    preset = resolve_preset_from_args(args)
    print(f"preset: {preset}")
    with launch(preset, args, cameras=not args.no_render):
        for k, (label, task_cfg) in enumerate(cells):
            print(f"[{k}] {label}")
            try:
                run_cell(label, task_cfg, args, problems)
            except Exception as exc:  # the verdict must be printed; Isaac may exit 0 regardless
                problems.append(f"{label}: CRASHED {type(exc).__name__}: {exc}")
                traceback.print_exc()
                print(f"    CRASH: {type(exc).__name__}: {exc}")
        if problems:
            print(f"FAILED -- {len(problems)} problem(s)")
            for p in problems:
                print("  -", p)
        else:
            print(f"PASSED -- {len(cells)} cells x {args.num_envs} envs on preset {preset.name}, "
                  f"teardown + rebuild in one process; {len(skipped)} skipped")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
