"""The YUBI wrist views at set finger openings, for comparison with real wrist frames.

    python -m tooling.grippers.wrist_view --task /app/tooling/policies/airoa0/tasks/orange_pyramid_row.yaml \
        --openings 0 0.25 0.5 0.77 --out /logs/wrist_view/run0 --viz none --sim_preset physx

Moves both arms to AIRoA's ready pose (realm.inference.airoa0_client), then holds each
opening [rad, 0.7854 fully open] for 1.5 s and saves, per wrist camera, the RGB frame
(`<side>_<opening>.png`), depth (`<side>_<opening>_depth.npy`, m; 0 outside the image circle), the
robot's pixels (`<side>_<opening>_robot.npy`, both arms)
and the measured openings (`openings.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    from realm.robots.yam import ROBOTS
    from realm.sim.launcher import add_args, done, start

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default="YAM_crank_bimanual_yubi", choices=[n for n in ROBOTS if n.endswith("_yubi") and "bimanual" in n])
    parser.add_argument("--task", required=True)
    parser.add_argument("--openings", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.77])
    parser.add_argument("--out", type=Path, required=True)
    add_args(parser)
    args = parser.parse_args()
    start(args)

    from PIL import Image

    from realm.inference import airoa0_client as A
    from realm.environments.env import shared_env

    env = shared_env(args.task, robot=args.robot, depth=True, segmentation=True)
    robot = env.robot
    kin = A.AIRoA0Client.kinematics(robot)  # AIRoA's ready pose, solved on the robot's own kinematics
    args.out.mkdir(parents=True, exist_ok=True)
    env.reset()
    command = robot.start_canonical()[None].copy()
    ready = kin.ready_joints(kin.tips(np.asarray(env.policy_state()[0], float))[1])
    for s in robot.sides:
        for n, c in zip(kin.arm[s], kin.columns[s]):
            command[0, c] = ready[s][n]
    measured = {}
    for opening in args.openings:
        for s in robot.sides:
            command[0, kin.grip_columns[s]] = opening / A.YUBI_OPEN_RAD
        for _ in range(int(1.5 * robot.control_hz)):
            observation, _, _ = env.step(command, render=True)
        state = np.asarray(env.policy_state()[0], float)
        measured[f"{opening:.2f}"] = {s: float(state[kin.grip_columns[s]]) * A.YUBI_OPEN_RAD for s in robot.sides}
        for s in robot.sides:
            key = f"{s}_wrist"
            Image.fromarray(np.asarray(observation["images"][key][0], np.uint8)).save(args.out / f"{s}_{opening:.2f}.png")
            depth = env.depth.get(key)
            if depth is not None:
                np.save(args.out / f"{s}_{opening:.2f}_depth.npy", np.asarray(depth[0] if depth.ndim == 3 else depth, np.float32))
            labels = env.masks.get(key)
            if labels is not None:  # the robot's own pixels (both arms)
                labels = np.asarray(labels[0] if labels.ndim == 3 else labels)
                np.save(args.out / f"{s}_{opening:.2f}_robot.npy", labels == env.mask_labels.index("robot"))
        print(f"WRIST_VIEW opening {opening:.2f}: measured {measured[f'{opening:.2f}']}", flush=True)
    (args.out / "openings.json").write_text(json.dumps(measured, indent=1))
    env.close()
    done()


if __name__ == "__main__":
    main()
