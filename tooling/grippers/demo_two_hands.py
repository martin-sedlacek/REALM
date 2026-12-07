"""A scripted two-hand carry for a bimanual YAM profile with mounted grippers, with video.

    python -m tooling.grippers.demo_two_hands --robot YAM_crank_bimanual_specialist \
        --viz none --output /logs/grippers/demos

Both arms pinch the task's main object from above near its two ends, across its narrow side,
lift it together above the target's rim, carry it over the target and lower it in. The two tool
frames follow the same straight segments, solved every `STRIDE` by the IK of
`tooling.grippers.demo` and played on one clock, so the grippers keep their distance.
It is a demonstration, not a scripted expert: one strategy, no retries. Writes
`<robot>__<task>.mp4` (top view beside both wrist views) and prints one `DEMO {json}` line with
the rubric's verdict and how far the object tilted and turned while carried.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tooling.grippers.demo import (CLEARANCE, SPEED, TIP_INSET, fingertip_reach, grasp_frame, minimum_jerk,
                                            solve)

TASK = Path(__file__).parent / "tasks/carry_bar_to_container.yaml"
STRIDE = 0.02  # m between IK waypoints of a segment
FROM_END = 0.04  # m from the object's end to each grasp
RIM_GAP = 0.03  # m between the carried object's underside and the target's rim
FLOOR_GAP = 0.03  # m between the object's underside and the target's lowest point at release


def main():
    from realm.robots.yam import ROBOTS, config
    from realm.sim.launcher import add_args, done, start

    mounted = [name for name in ROBOTS if getattr(ROBOTS[name](), "gripper", None) and len(ROBOTS[name]().sides) == 2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", choices=mounted, default="YAM_crank_bimanual_specialist")
    parser.add_argument("--task", default=str(TASK))
    parser.add_argument("--output", type=Path, default=Path("/logs/grippers/demos"))
    add_args(parser)
    args = parser.parse_args()
    start(args)

    from realm.assets.usd_kinematics import UsdChain
    from realm.environments.env import shared_env
    from realm.video import FfmpegPipe

    env = shared_env(args.task, robot=args.robot)
    try:
        robot, gripper = env.robot, env.robot.gripper
        env.reset()
        mount = env.origins[0] + np.asarray(config()["mount_position"])
        box = env.object_aabb(env.scorer.facts.main)[0]
        target = env.object_aabb(env.scorer.facts.target)[0]
        centre, size = box.mean(axis=0), box[1] - box[0]
        long = int(np.argmax(size[:2]))  # the object's long horizontal axis: x or y of the world
        along, across = np.eye(3)[long], np.eye(3)[1 - long]
        print("GEOMETRY " + json.dumps(dict(mount=mount.round(3).tolist(), table=round(float(env.table_top_z), 3),
              main=box.round(3).tolist(), target=target.round(3).tolist())), flush=True)

        inset = fingertip_reach(gripper) - TIP_INSET
        down = np.array([0.0, 0.0, -1.0])

        state = robot.canonical_to_joint_targets(robot.start_canonical())
        height = max(centre[2], env.table_top_z + TIP_INSET + 0.005)
        lift = target[1][2] + RIM_GAP - box[0][2]
        shift = np.array([*(target.mean(axis=0) - centre)[:2], 0.0])
        lower = max(target[0][2] + FLOOR_GAP - box[0][2], 0.0)
        # the tool's offsets from its grasp: above, at, lifted, over the target, lowered into it
        offsets = [np.array([0, 0, CLEARANCE]), np.zeros(3), np.array([0, 0, lift]), shift + [0, 0, lift], shift + [0, 0, lower]]

        arms = {}
        for side in robot.sides:
            prefix = robot.link(side, "")
            chain = UsdChain(robot.usd_path, f"{prefix}eef_link")
            joints = robot.arm_joints[side]
            base = chain.pose(state)[:3, 3] + mount
            end = 1.0 if (base - centre) @ along > 0 else -1.0  # each arm takes the end on its side
            grasp = np.array([*(centre + end * (0.5 * size[long] - FROM_END) * along)[:2], height])
            gripper_column = robot.gripper_indices[robot.sides.index(side)]
            columns = [*range(gripper_column - len(joints), gripper_column)]
            path = None
            for flip in (1.0, -1.0):
                frame = grasp_frame(down, flip * across)

                def tool(point, frame=frame):
                    pose = np.eye(4)
                    pose[:3, :3] = frame
                    pose[:3, 3] = point - mount - inset * down
                    return pose

                q, segments = state, []
                for start, stop in zip([None, *offsets[:-1]], offsets):
                    if start is None:
                        points = [grasp + stop]
                    else:
                        count = max(1, int(np.ceil(np.linalg.norm(stop - start) / STRIDE)))
                        points = [grasp + start + (stop - start) * k / count for k in range(1, count + 1)]
                    segment = []
                    for point in points:
                        q = solve(chain, joints, q, tool(point))
                        if q is None:
                            break
                        segment.append(np.array([q[j] for j in joints]))
                    if q is None:
                        print(f"IK {side} flip {flip}: no solution at {np.round(point, 3).tolist()}", flush=True)
                        break
                    segments.append(np.array(segment))
                if len(segments) == len(offsets):
                    path = segments
                    break
            if path is None:
                raise RuntimeError(f"{args.robot}: the {side} arm cannot follow the carry from {grasp.round(3).tolist()}")
            arms[side] = dict(columns=columns, gripper=gripper_column, path=path, grasp=grasp)

        video = FfmpegPipe(robot.control_hz)
        command = robot.start_canonical()[None].copy()
        success, lifted = False, 0.0
        held = dict(on=False, first=None, tilted=0.0, turned=0.0)

        def step():
            nonlocal success, lifted
            observation, _, done_now = env.step(command, render=True)
            success = success or bool(done_now[0])
            lifted = max(lifted, float(env.object_aabb(env.scorer.facts.main)[0][0][2] - box[0][2]))
            if held["on"]:
                w, x, y, z = env.object_pose(env.scorer.facts.main)[1][0]
                turn = Rotation.from_quat([x, y, z, w])
                held["first"] = turn if held["first"] is None else held["first"]
                change = (turn * held["first"].inv()).as_matrix()
                held["tilted"] = max(held["tilted"], float(np.degrees(np.arccos(np.clip(change[2, 2], -1, 1)))))
                held["turned"] = max(held["turned"], float(abs(np.degrees(np.arctan2(change[1, 0], change[0, 0])))))
            top = np.asarray(observation["images"]["head_left"][0])
            half = top.shape[0] // 2
            wrists = []
            for side in robot.sides:
                wrist = np.asarray(observation["images"][f"{side}_wrist"][0])
                width = int(wrist.shape[1] * half / wrist.shape[0]) // 2 * 2
                rows = (np.arange(half) * wrist.shape[0] / half).astype(int)
                cols = (np.arange(width) * wrist.shape[1] / width).astype(int)
                wrists.append(wrist[rows][:, cols])
            column = np.concatenate(wrists, axis=0)
            column = np.pad(column, ((0, top.shape[0] - column.shape[0]), (0, 0), (0, 0)))
            video.append(np.concatenate([top, column], axis=1))

        def hold(opening_value, steps):
            for arm in arms.values():
                command[0, arm["gripper"]] = opening_value
            for _ in range(steps):
                step()

        def move(index):
            "Both arms along segment ``index`` on one clock, minimum jerk along the segment."
            start = command[0].copy()
            count = len(arms[robot.sides[0]]["path"][index])
            knots = np.tile(start, (count + 1, 1))
            for arm in arms.values():
                knots[1:, arm["columns"]] = arm["path"][index]
            travel = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(knots, axis=0)).max(axis=1))])
            steps = max(8, int(np.ceil(travel[-1] / (SPEED / robot.control_hz))))
            for k in range(1, steps + 1):
                blend = minimum_jerk(k / steps)
                command[0] = [np.interp(blend * travel[-1], travel, knots[:, c]) for c in range(knots.shape[1])]
                step()

        hold(1.0, 10)
        move(0)
        move(1)
        hold(0.0, 25)
        held["on"] = True
        move(2)
        move(3)
        move(4)
        hold(0.0, 10)
        held["on"] = False
        hold(1.0, 20)
        for arm in arms.values():  # straight up out of the target
            arm["path"].append(arm["path"][3][-1:])
        move(5)
        hold(1.0, 20)

        args.output.mkdir(parents=True, exist_ok=True)
        name = f"{args.robot}__{env.spec['name']}"
        (args.output / f"{name}.mp4").write_bytes(video.read())
        video.close()
        apart = float(np.linalg.norm(arms[robot.sides[0]]["grasp"] - arms[robot.sides[1]]["grasp"]))
        result = dict(robot=args.robot, gripper=gripper.name, task=env.spec["name"], backend=env.backend.family,
                      grasps_apart_m=round(apart, 3),
                      tilted_deg=round(held["tilted"], 1), turned_deg=round(held["turned"], 1), success=success,
                      lifted_m=round(lifted, 3), steps=env.t, video=str(args.output / f"{name}.mp4"))
        print("DEMO " + json.dumps(result), flush=True)
    finally:
        env.close()
    print(f"{'PASSED' if result['success'] else 'FAILED'} -- {args.robot} {result['task']}: scripted two-hand carry", flush=True)
    done()


if __name__ == "__main__":
    main()
