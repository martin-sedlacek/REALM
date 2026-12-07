"""Replay a recorded handheld episode through the controller and render the wrist cameras (GPU, either engine).

Two inputs:

- ``--trajectory`` (``tooling.handheld.trajectory.load``): the dataset's TCP poses and openings, what a policy
  answers, converted through the policy wire::

    python -m tooling.handheld.replay --robot UMI_xtac_g1 --trajectory /data/ep0.npz --out /logs/handheld/ep0.json

- ``--placement`` (``tooling.handheld.trajectory.load_placement``: ``tooling.handheld.xtac.export_replay``'s
  ``.npz``, or a Daimon export with the same keys): each hand placed by ``<side>_T_in_world`` after its world's
  placement (``--worlds shared``: one offset putting the episode's lowest TCP on the table, XTac; ``per_hand``:
  each hand's frame-0 world turned to its start heading and dropped onto the table by gravity, Daimon), recorded
  jumps filtered (``--jump-speed``), the jaw driven to ``<side>_finger_angle``; both wrist cameras rendered at
  every recorded frame, and per side ``render_<side>.npz`` = {rgb (n, H, W, 3) uint8, gripper_mask (n, H, W) bool
  (the robot's instance in the segmentation), opening (n,) [m], video_time (n,)} written to ``--out``::

    python -m tooling.handheld.replay --robot UMI_xtac_g1 --placement /data/replay_ep0.npz --worlds shared \\
        --table-height 0.75 --out /logs/handheld/xtac_ep0 --sim_preset physx --viz none
    python -m tooling.handheld.replay --robot UMI_dm_dataclaw --placement /data/dm_ep0.npz --worlds per_hand \\
        --units left=DAG911262R000153,right=DAG911262R00197E --out /logs/handheld/dm_ep0 --sim_preset physx --viz none

The hands first move to the first sample (``--lead`` seconds, within the controller's limits); then every sample
is one control step (the recordings run at the profile's control rate). Also writes ``replay.json`` with the
commanded and measured TCP tracking errors and the jump filter's drops.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.handheld import trajectory as traj

TASK = "REALM_DROID10_TWIN/pick_spoon/default.yaml"


def _units(text):
    "``left=SERIAL,right=SERIAL`` -> {side: serial}."
    return dict(item.split("=", 1) for item in text.split(",")) if text else None


def _record(env, robot, actions, frames, video_times=None):
    "Step every action; per step the measured TCP, opening, and (``frames``) each wrist's rgb and robot mask."
    from realm.sim.arrays import N
    from tooling.handheld.smoke import measured_tcp

    finger = {s: list(env.art.joint_names).index(robot.finger_joints[s][0]) for s in robot.sides}
    out = {s: dict(tcp=[], opening=[], rgb=[], gripper_mask=[]) for s in robot.sides}
    for action in actions:
        result = env.step(action[None], render=frames)
        tcp, q = measured_tcp(env, robot), N(env.art.data.joint_pos)[0]
        for side in robot.sides:
            out[side]["tcp"].append(tcp[side])
            out[side]["opening"].append(float(robot.jaw.opening(q[finger[side]])))
            if frames and result.obs is not None:
                images = result.obs["images"]
                out[side]["rgb"].append(np.asarray(images[f"{side}_wrist"][0]))
                masks, labels = result.obs.get("masks", {}), result.obs.get("mask_labels", [])
                mask = masks.get(f"{side}_wrist")
                out[side]["gripper_mask"].append(np.asarray(mask[0]) == labels.index("robot") if mask is not None
                                                 and "robot" in labels else np.zeros(images[f"{side}_wrist"].shape[1:3],
                                                                                       bool))
    return out


def main():
    from realm.robots.handheld.robot import ROBOTS, HandheldRobot
    from realm.sim.launcher import add_args, done, start

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", choices=sorted(ROBOTS), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trajectory", type=Path, help="dataset poses and openings (tooling.handheld.trajectory)")
    source.add_argument("--placement", type=Path, help="REALM TCP per hand in its recorded world (export_replay)")
    parser.add_argument("--worlds", choices=("shared", "per_hand"), default="shared")
    parser.add_argument("--table-height", type=float, default=None, help="table top [m]; default the profile's")
    parser.add_argument("--jump-speed", type=float, default=traj.JUMP_SPEED)
    parser.add_argument("--units", type=_units, default=None, help="left=SERIAL,right=SERIAL (each hand's unit)")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-frames", action="store_true", help="track only; render nothing")
    parser.add_argument("--lead", type=float, default=2.0, help="seconds to move to the first sample")
    add_args(parser)
    args = parser.parse_args()
    frames = not args.no_frames
    start(args, cameras=frames)

    from realm.environments.env import shared_env
    from realm.robots import manipulators
    from realm.robots.handheld.frames import joints_tcp

    if args.units:   # this run's units: the profile's factory with them
        device = ROBOTS[args.robot]().device
        manipulators.ROBOTS[args.robot] = lambda knobs=None: HandheldRobot(knobs=knobs, device=device, units=args.units)
    env = shared_env(args.task, robot=args.robot, cameras=frames, segmentation=frames)
    robot = env.robot
    report = dict(robot=args.robot, backend=env.backend.family, control_hz=robot.control_hz, units=robot.spec.units)
    try:
        if args.placement is not None:
            replay = traj.load_placement(args.placement)
            top = None if args.table_height is None else args.table_height - robot.spec.embodiment.torso_position[2]
            actions, kept, targets = traj.placement_actions(robot, replay, args.worlds, top, args.jump_speed)
            report.update(source=str(args.placement), worlds=args.worlds,
                          jumps_dropped={s: int((~kept[s]).sum()) for s in robot.sides})
        else:
            recorded = traj.resample(traj.load(args.trajectory), robot.control_hz, robot.spec.dataset.quat_order)
            replay = {}
            actions = traj.canonical_actions(robot, recorded, traj.start_state(robot, recorded))
            targets = {s: np.array([joints_tcp(a[7 * k:7 * k + 6]) for a in actions]) for k, s in enumerate(robot.sides)}
            report.update(source=str(args.trajectory))
        env.reset()
        for _ in range(int(args.lead * robot.control_hz)):
            env.step(actions[0][None], render=False)
        recorded = _record(env, robot, actions, frames)
    finally:
        env.close()
    args.out.mkdir(parents=True, exist_ok=True)
    report["tracking"] = {s: traj.tracking(targets[s], np.array(recorded[s]["tcp"])) for s in robot.sides}
    for side in robot.sides:
        if frames:
            np.savez_compressed(args.out / f"render_{side}.npz", rgb=np.array(recorded[side]["rgb"], np.uint8),
                                gripper_mask=np.array(recorded[side]["gripper_mask"], bool),
                                opening=np.array(recorded[side]["opening"]),
                                video_time=np.asarray(replay.get(f"{side}_video_time", np.arange(len(actions))
                                                                 / robot.control_hz), float))
    (args.out / "replay.json").write_text(json.dumps(report))
    summary = {s: report["tracking"][s]["position_m"]["p95"] for s in robot.sides}
    print(f"HANDHELD_REPLAY {json.dumps(dict(out=str(args.out), p95_position_m=summary))}", flush=True)
    done()


if __name__ == "__main__":
    main()
