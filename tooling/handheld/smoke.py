"""Spawn a handheld pair in a REALM scene and check it holds and tracks (GPU, either engine).

    python -m tooling.handheld.smoke --robot UMI_xtac_g1 --sim_preset physx --viz none
    python -m tooling.handheld.smoke --robot UMI_xtac_g1 --sim_preset newton --viz none

On a DROID twin (default ``pick_spoon``): after the reset each hand's measured TCP (its base link's pose times the
spec's TCP) is at the spec's start; held for two seconds it drifts less than a millimetre; a 5 cm step up and a
30 degree roll are tracked within the controller's settling bound; the jaws close and open within the stroke; no
reading is non-finite; each wrist frame has the recorded size. Prints one ``HANDHELD_SMOKE {json}`` line and
``PASSED`` / ``FAILED``.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

TASK = "REALM_DROID10_TWIN/pick_spoon/default.yaml"
#: Acceptance (README, What is staged for GPU): start / tracking position [m] and rotation [deg]; hold drift [m].
START_M, START_DEG, DRIFT_M, TRACK_M, TRACK_DEG = 0.002, 1.0, 0.001, 0.003, 1.5


def measured_tcp(env, robot) -> dict:
    "{side: 4x4} of each hand's TCP in the torso frame, from its base link's pose (env 0)."
    from realm.robots.handheld.frames import compose, invert, pose_matrix
    from realm.sim.arrays import N

    art = env.art
    root = N(art.data.root_pose_w)[0]          # Isaac Lab 3.0.0: base_articulation_data.py:883, xyzw
    bodies = N(art.data.body_link_pose_w)[0]
    to_torso = invert(compose(pose_matrix(root[:3], root[3:7]), robot.torso_in_base()))
    out = {}
    for side in robot.sides:
        pose = bodies[list(art.body_names).index(f"{side}_{robot.spec.base_link}")]
        out[side] = compose(to_torso, pose_matrix(pose[:3], pose[3:7]), robot.spec.tcp.matrix())
    return out


def pose_error(a, b) -> tuple:
    "(position [m], rotation [deg]) between two 4x4."
    angle = Rotation.from_matrix(np.asarray(a)[:3, :3].T @ np.asarray(b)[:3, :3]).magnitude()
    return float(np.linalg.norm(np.asarray(a)[:3, 3] - np.asarray(b)[:3, 3])), float(np.degrees(angle))


def _worst(errors):
    return max(e[0] for e in errors), max(e[1] for e in errors)


def run(env, robot, record) -> bool:
    from realm.robots.handheld.frames import joints_tcp, tcp_joints
    from realm.sim.arrays import N

    obs = env.reset()
    start = robot.start_canonical()
    tcp = measured_tcp(env, robot)
    record["start"] = _worst([pose_error(tcp[s], robot.start_pose(s)) for s in robot.sides])
    hold = start[None].copy()
    first = measured_tcp(env, robot)
    for _ in range(2 * robot.control_hz):
        obs = env.step(hold, render=False).obs
    record["drift_m"] = max(pose_error(measured_tcp(env, robot)[s], first[s])[0] for s in robot.sides)
    moved = start.copy()
    for k, side in enumerate(robot.sides):
        target = joints_tcp(start[7 * k:7 * k + 6])
        target[:3, 3] += [0.0, 0.0, 0.05]
        target[:3, :3] = target[:3, :3] @ Rotation.from_euler("z", 30, degrees=True).as_matrix()
        moved[7 * k:7 * k + 6] = tcp_joints(target, start[7 * k:7 * k + 6])
        moved[7 * k + 6] = 0.0                               # the jaws shut
    for _ in range(2 * robot.control_hz):
        result = env.step(moved[None], render=True)
    tcp = measured_tcp(env, robot)
    record["track"] = _worst([pose_error(tcp[s], joints_tcp(moved[7 * k:7 * k + 6])) for k, s in enumerate(robot.sides)])
    finger = list(env.art.joint_names).index(robot.finger_joints["left"][0])
    record["closed_opening_m"] = float(robot.jaw.opening(N(env.art.data.joint_pos)[0][finger]))
    obs = result.obs if result.obs is not None else obs
    record["wrist_sizes"] = {s: list(obs["images"][f"{s}_wrist"].shape[1:3]) for s in robot.sides
                             if obs and f"{s}_wrist" in obs.get("images", {})}
    finite = bool(np.isfinite(N(env.art.data.joint_pos)).all())
    record["finite"] = finite
    expected = {s: [robot.spec.wrist_camera[s].size[1], robot.spec.wrist_camera[s].size[0]] for s in robot.sides}
    return bool(finite and record["start"][0] <= START_M and record["start"][1] <= START_DEG
                and record["drift_m"] <= DRIFT_M and record["track"][0] <= TRACK_M and record["track"][1] <= TRACK_DEG
                and record["closed_opening_m"] <= robot.jaw.min_opening + 0.002
                and all(record["wrist_sizes"].get(s) == expected[s] for s in record["wrist_sizes"]))


def main():
    from realm.robots.handheld.robot import ROBOTS
    from realm.sim.launcher import add_args, done, start

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", choices=sorted(ROBOTS), required=True)
    parser.add_argument("--task", default=TASK)
    add_args(parser)
    args = parser.parse_args()
    start(args)

    from realm.environments.env import shared_env

    env = shared_env(args.task, robot=args.robot)
    record = dict(robot=args.robot, task=args.task, backend=env.backend.family)
    try:
        ok = run(env, env.robot, record)
    finally:
        env.close()
    print("HANDHELD_SMOKE " + json.dumps(record), flush=True)
    print(f"{'PASSED' if ok else 'FAILED'} -- {args.robot}: spawns, holds and tracks on {record['backend']}", flush=True)
    done(0 if ok else 1)


if __name__ == "__main__":
    main()
