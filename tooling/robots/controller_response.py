"""Controller step-response and trajectory-replay diagnostics for the shared manipulation engine.

    python -m tooling.robots.controller_response step --robot G1_unitree --viz none
    python -m tooling.robots.controller_response replay --robot G1_unitree --viz none \
        --actions logs/<exp>/<model>/actions/<task>.parquet --row 0

`step` holds the start pose (gravity sag, effort), then steps every canonical arm column by
--amplitude and each gripper closed and open, recording what the articulation reports: the drive
gains and friction PhysX holds, rise / settling times, overshoot, steady-state error, peak effort
against the limits, measured finger travel and any hand contact (a table collision would corrupt a
step). `replay` feeds a recorded canonical action trajectory (REALM's actions/*.parquet row or a
.npy) and measures tracking error and command lag, and the gap to recorded states when given.

Everything is reported, nothing is a sys-ID claim. The verdict (`PASSED -- ` / `FAILED -- N
problem(s)`, for tests/run_suite.py) gates only on finite state, each stepped arm column reaching
half its amplitude and each gripper covering half its authored travel: the checks that catch a
locked finger drive, a mis-scaled friction coefficient or a dead command column.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.common import write_json

# The verdict's gates: an arm step must reach, and a gripper cover, this share of its command; a held
# (locked) joint may deflect at most HELD_LIMIT_DEG.
MIN_REACHED = 0.5
MIN_TRAVEL = 0.5
HELD_LIMIT_DEG = 1.0


def step_metrics(q, start, target, hz, band=0.02):
    """Normalised response of one joint to a step from ``start`` to ``target``, sampled at ``hz``: the mean of the
    last fifth, 90 % rise time, settling time into ``band`` (None if it never settles), overshoot and final error."""
    y = (np.asarray(q, float) - start) / (target - start)
    rise = np.flatnonzero(y >= 0.9)
    outside = np.flatnonzero(np.abs(y - 1) > band)
    return dict(
        reached=float(y[-max(len(y) // 5, 1) :].mean()),
        rise_s=(int(rise[0]) + 1) / hz if len(rise) else None,
        settle_s=0.0 if not len(outside) else None if outside[-1] == len(y) - 1 else (int(outside[-1]) + 1) / hz,
        overshoot=float(max(y.max() - 1, 0)),
        error=float(abs(q[-1] - target)),
    )


def tracking_metrics(commands, states, max_lag=5):
    "Per-column tracking error of ``states`` against ``commands`` and the lag (control steps) that fits best."
    commands, states = np.asarray(commands, float), np.asarray(states, float)
    err = np.abs(states - commands)
    lagged = [float(np.abs(states[k:] - commands[: len(commands) - k]).mean()) for k in range(max_lag + 1)]
    return dict(
        p50=np.percentile(err, 50, axis=0).round(4).tolist(),
        p95=np.percentile(err, 95, axis=0).round(4).tolist(),
        max=err.max(axis=0).round(4).tolist(),
        lag_steps=int(np.argmin(lagged)),
        lag_error=[round(v, 4) for v in lagged],
    )


def load_trajectory(path, row=0):
    """A ``[T, dim]`` trajectory from a .npy or from row ``row`` of a REALM actions/*.parquet."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    import pandas as pd

    return np.stack(list(pd.read_parquet(path).iloc[row]["data"])).astype(float)


def _optional(data, attribute, column):
    "A per-joint property the backend may not expose (None when absent)."
    from realm.sim.arrays import N

    value = getattr(data, attribute, None)
    return None if value is None else float(N(value)[0, column])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("step", "replay"))
    parser.add_argument("--robot", default="G1_unitree")
    parser.add_argument("--task", default="G1/put_fruit_on_plate")
    parser.add_argument("--amplitude", type=float, default=0.2, help="arm step, rad")
    parser.add_argument("--hold", type=float, default=2.0, help="seconds each command is held")
    parser.add_argument("--actions", help="replay: actions/*.parquet or .npy [T, action_dim]")
    parser.add_argument("--states", help="replay: recorded canonical states aligned with --actions")
    parser.add_argument("--row", type=int, default=0, help="replay: parquet row")
    parser.add_argument("--out", default=None, help="JSON report (default tmp/controller_response/<robot>_<mode>.json)")
    from realm.sim.launcher import add_args, done, start

    add_args(parser)
    args = parser.parse_args()
    start(args)

    from realm.sim.arrays import N
    from realm.environments.env import shared_env

    env = shared_env(args.task, robot=args.robot, cameras=False)
    robot, hz = env.robot, env.control_hz
    names, layout = env.joint_names, env.joint_layout
    hand_links = [link for links in env.hand_links.values() for link in links]
    problems = []
    held = getattr(robot, "held_joint_positions", {})
    held_error = {joint: 0.0 for joint in held}
    waist_joint = getattr(robot, "waist_joint", None)
    waist_ids = [names.index(waist_joint)] if waist_joint in names else []

    # Isaac Lab 3.0.0: assets/articulation/base_articulation_data.py:417/434/445/466/504 (applied_torque,
    # joint_stiffness, joint_damping, joint_friction_coeff, joint_effort_limits);
    # sensors/contact_sensor/base_contact_sensor_data.py:197 (net_forces_w). VERIFY-IN-CONTAINER.
    def contact():
        return max(float(np.linalg.norm(N(env.scene[f"contact_{link}"].data.net_forces_w)[0], axis=-1).max())
                   for link in hand_links)

    def run(command, steps):
        "Hold one canonical command; joint positions, actuator efforts per control step and the peak hand contact."
        positions, efforts, contacts = [], [], []
        for _ in range(steps):
            env.step(command, render=False)
            q = N(env.art.data.joint_pos)[0]
            for joint, target in held.items():
                held_error[joint] = max(held_error[joint], abs(float(q[names.index(joint)]) - target))
            positions.append(q)
            efforts.append(N(env.art.data.applied_torque)[0])
            contacts.append(contact())
        return np.stack(positions), np.stack(efforts), max(contacts)

    def effort_share(efforts, ids):
        "Peak actuator effort over the joints ``ids`` as a share of their effort limits."
        return float((np.abs(efforts[:, ids]) / N(env.art.data.joint_effort_limits)[0, ids]).max())

    try:
        env.reset()
        ids = env._arm_ids + env._finger_ids + waist_ids
        report = dict(
            robot=args.robot,
            task=args.task,
            control_hz=hz,
            physics_hz=env.physics_hz,
            decimation=env.decimation,
            provenance=getattr(robot, "provenance", None),
            drives={
                names[i]: dict(
                    stiffness=float(N(env.art.data.joint_stiffness)[0, i]),
                    damping=float(N(env.art.data.joint_damping)[0, i]),
                    friction=float(N(env.art.data.joint_friction_coeff)[0, i]),
                    # Isaac Lab 3.0.0 physx/assets/articulation/articulation_data.py:398/421/433.
                    armature=float(N(env.art.data.joint_armature)[0, i]),
                    # Newton's ArticulationData has no dynamic coefficient (MuJoCo's frictionloss is one
                    # Coulomb term, isaaclab_newton articulation_data.py:416): None there, not a crash.
                    dynamic_friction=_optional(env.art.data, "joint_dynamic_friction_coeff", i),
                    viscous_friction=float(N(env.art.data.joint_viscous_friction_coeff)[0, i]),
                    effort_limit=float(N(env.art.data.joint_effort_limits)[0, i]),
                )
                for i in ids
            },
        )
        if getattr(robot, "model", None) == "g1d":
            from realm.robots.g1_spec import DEX1_BASE_LINK, SIDES

            # Isaac Lab 3.0.0 physx/assets/articulation/articulation_data.py:808/823/950.
            report["payload_bodies"] = {
                link: dict(mass=float(N(env.art.data.body_mass)[0, i]),
                           com=N(env.art.data.body_com_pose_b)[0, i].tolist(),
                           inertia=N(env.art.data.body_inertia)[0, i].tolist())
                for link in (DEX1_BASE_LINK.format(side=side) for side in SIDES)
                for i in [env.art.body_names.index(link)]
            }
        if args.mode == "replay":
            actions = load_trajectory(args.actions, args.row)
            states = []
            for action in actions:
                env.step(action[None], render=False)
                states.append(env.policy_state()[0])
            states = np.stack(states)
            if args.out:
                np.save(Path(args.out).with_suffix(".states.npy"), states)
            report["tracking"] = tracking_metrics(actions, states)
            if args.states:
                gap = np.abs(states - load_trajectory(args.states, args.row)[: len(states)])
                report["recorded_gap"] = dict(rms=np.sqrt((gap**2).mean(0)).round(4).tolist(), max=gap.max(0).round(4).tolist())
            if not np.isfinite(states).all():
                problems.append("non-finite state during replay")
            print("RESPONSE " + json.dumps(report["tracking"]), flush=True)
        else:
            steps = int(args.hold * hz)
            start = robot.start_canonical()[None]
            q, f, hit = run(start, steps)
            targets = N(env.drive.joint_targets(start))[0]
            report["hold"] = dict(
                sag_rad={names[i]: round(float(q[-1, i] - targets[i]), 4) for i in env._arm_ids},
                effort_share=effort_share(f, env._arm_ids),
                hand_contact_n=hit,
            )
            print("RESPONSE " + json.dumps(dict(hold=report["hold"])), flush=True)
            rest = q[-1]
            # Independent of the layout lookup below: of every joint a column can drive (arms, plus the
            # waist), the one that moved most must be the column's joint, in the commanded direction.
            driven = sorted(set(env._arm_ids) | set(waist_ids))
            report["arms"] = {}
            for column in [c for c in layout.columns if c not in layout.grippers]:
                joint_id = layout.target_ids[layout.columns.index(column)]
                joint = names[joint_id]
                command = start.copy()
                command[0, column] += args.amplitude
                target = N(env.drive.joint_targets(command))[0, joint_id]
                q, f, hit = run(command, steps)
                metrics = step_metrics(q[:, joint_id], rest[joint_id], target, hz)
                delta = q[-1] - rest
                moved = names[driven[int(np.argmax(np.abs(delta[driven])))]]
                metrics.update(effort_share=effort_share(f, [joint_id]), hand_contact_n=hit, moved=moved)
                report["arms"][joint] = metrics
                if not np.isfinite(q).all():
                    problems.append(f"{joint}: non-finite state")
                elif moved != joint:
                    problems.append(f"{joint}: column moved {moved} instead")
                elif np.sign(delta[joint_id]) != np.sign(target - rest[joint_id]):
                    problems.append(f"{joint}: moved against the command")
                elif metrics["reached"] < MIN_REACHED:
                    problems.append(f"{joint}: reached {metrics['reached']:.2f} of a {args.amplitude} rad step")
                rest = run(start, steps)[0][-1]
                print("RESPONSE " + json.dumps({joint: metrics}), flush=True)
            report["grippers"] = {}
            for side, column in zip(robot.sides, layout.grippers):
                fingers = [names.index(j) for j in robot.finger_joints[side]]
                opened = np.asarray(robot.finger_open_positions[side])
                closed = np.asarray(robot.finger_closed_positions[side])
                out = {}
                for label, value, goal, span in (("close", 0.0, closed, closed - opened), ("open", 1.0, opened, opened - closed)):
                    command = start.copy()
                    command[0, column] = value
                    q, f, hit = run(command, steps)
                    travel = (q[-1, fingers] - rest[fingers]) / span
                    out[label] = dict(
                        positions=q[-1, fingers].round(4).tolist(),
                        travel=travel.round(3).tolist(),
                        rise_s=step_metrics(q[:, fingers[0]], rest[fingers[0]], goal[0], hz)["rise_s"],
                        state=float(env.policy_state()[0, column]),
                        effort_share=effort_share(f, fingers),
                        hand_contact_n=hit,
                    )
                    rest = q[-1]
                    if not np.isfinite(q).all():
                        problems.append(f"{side} gripper {label}: non-finite state")
                    elif travel.min() < MIN_TRAVEL:
                        problems.append(f"{side} gripper {label}: travel {travel.round(2).tolist()} of the authored range")
                report["grippers"][side] = out
                print("RESPONSE " + json.dumps({f"{side}_gripper": out}), flush=True)
    finally:
        env.close()

    if held:
        report["held_joint_max_error_rad"] = held_error
        for joint, error in held_error.items():
            if error > np.deg2rad(HELD_LIMIT_DEG):
                problems.append(f"{joint}: held waist deflected {np.rad2deg(error):.3f} deg (limit {HELD_LIMIT_DEG:g} deg)")
    out = Path(args.out or f"tmp/controller_response/{args.robot}_{args.mode}.json")
    write_json(out, report, indent=1, newline=False)
    print(f"report: {out}", flush=True)
    if problems:
        print(f"FAILED -- {len(problems)} problem(s):\n  " + "\n  ".join(problems), flush=True)
    else:
        print(f"PASSED -- {args.robot} {args.mode} response recorded", flush=True)
    done(int(bool(problems)))


if __name__ == "__main__":
    main()
