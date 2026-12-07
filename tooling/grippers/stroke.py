"""Time a mounted gripper's free stroke against its servo's limits.

    python -m tooling.grippers.stroke --robot YAM_specialist --viz none

With the arm holding its start pose and nothing between the jaws, the opening is commanded shut
and open again as a step. The finger angle is read every control step and compared with what the
parameters allow: the jaws cannot travel faster than the servo's velocity limit, they stop on
each other at `pads_meet`, and they return to `open`. Prints one `STROKE {json}` line: per
direction the travel, the time to cover half and 95 % of it (interpolated between control steps,
so known to about half a step), the fastest step-to-step speed, the overshoot and the final
error; and whether each is within its bound.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

STEPS = 45  # control steps recorded per direction
TASK = "GRASP_BENCH/pick_cube_30mm"  # any scene; the object is out of the jaws' way at the start pose


def crossing(times, values, level):
    "The first time `values` (monotone to within noise) reaches `level`, interpolated."
    rising = values[-1] > values[0]
    for k in range(1, len(values)):
        if (values[k] >= level) if rising else (values[k] <= level):
            span = values[k] - values[k - 1]
            return float(times[k] if span == 0 else times[k - 1] + (level - values[k - 1]) / span * (times[k] - times[k - 1]))
    return None


def main():
    from realm.robots.manipulators import ROBOTS
    from realm.sim.launcher import add_args, done, start

    mounted = [name for name, factory in ROBOTS.items() if getattr(factory(), "gripper", None) and not name.startswith("DROID")]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", choices=mounted, default="YAM_specialist")
    add_args(parser)
    args = parser.parse_args()
    start(args)

    from realm.sim.arrays import N
    from realm.environments.env import shared_env

    task = TASK if args.robot.startswith("YAM") else "G1/put_fruit_on_plate"
    env = shared_env(task, robot=args.robot, cameras=False)
    try:
        robot, gripper = env.robot, env.robot.gripper
        env.reset()
        parameters, servo = gripper.parameters, gripper.servo
        index = env.joint_names.index(gripper.joints(robot.prefixes[0])[0])  # the left finger of the first hand
        command = robot.start_canonical()[None].copy()
        columns = list(robot.gripper_indices)

        def run(opening):
            command[0, columns] = opening
            angles = [float(N(env.art.data.joint_pos)[0][index])]
            for _ in range(STEPS):
                env.step(command, render=False)
                angles.append(float(N(env.art.data.joint_pos)[0][index]))
            return np.array(angles)

        run(1.0)
        times = np.arange(STEPS + 1) / robot.control_hz
        result = dict(robot=args.robot, gripper=gripper.name, backend=env.backend.family, control_hz=robot.control_hz,
                      velocity_limit=servo["velocity"],
                      velocity_limit_in_sim=round(float(N(env.art.data.joint_vel_limits)[0][index]), 3))
        ok = True
        for name, opening, expected in (("close", 0.0, parameters["pads_meet"]), ("open", 1.0, parameters["open"])):
            angles = run(opening)
            travel = angles[-1] - angles[0]
            speeds = np.abs(np.diff(angles)) * robot.control_hz
            beyond = (angles - angles[-1]) * np.sign(travel)
            entry = dict(start=round(angles[0], 4), end=round(angles[-1], 4), expected_end=expected,
                         travel=round(abs(travel), 4), fastest=round(abs(travel) / servo["velocity"], 3),
                         t50=crossing(times, angles, angles[0] + 0.5 * travel), t95=crossing(times, angles, angles[0] + 0.95 * travel),
                         peak_speed=round(float(speeds.max()), 2), overshoot=round(float(max(beyond.max(), 0.0)), 4),
                         settled=round(float(np.abs(angles[-10:] - angles[-1]).max()), 5))
            entry["t50"], entry["t95"] = (None if t is None else round(t, 3) for t in (entry["t50"], entry["t95"]))
            entry["ok"] = bool(abs(angles[-1] - expected) < 0.03 and entry["peak_speed"] <= 1.1 * servo["velocity"]
                               and entry["overshoot"] < 0.05 and entry["settled"] < 0.005 and entry["t95"] is not None
                               and entry["t95"] >= 0.9 * entry["fastest"] - 0.5 / robot.control_hz)
            ok = ok and entry["ok"]
            result[name] = entry
        print("STROKE " + json.dumps(result), flush=True)
    finally:
        env.close()
    print(f"{'PASSED' if ok else 'FAILED'} -- {args.robot}: free stroke within the servo's limits", flush=True)
    done()


if __name__ == "__main__":
    main()
