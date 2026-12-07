"""Container gate for a mounted gripper: arm hold, mirrored jaws, jaw contact and wrist views."""

from __future__ import annotations

import argparse
import json


def main():
    from realm.robots.manipulators import ROBOTS
    from realm.sim.launcher import add_args, done, start

    mounted = [name for name in ROBOTS if getattr(ROBOTS[name](), "gripper", None)]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=mounted, default=mounted[0])
    parser.add_argument("--task", default="DROID10/put_banana_into_box")
    parser.add_argument("--frames", default="", help="directory for the camera frames (PNG), e.g. /logs/grippers")
    add_args(parser)
    args = parser.parse_args()
    start(args)

    import numpy as np

    from realm.sim.arrays import N
    from realm.environments.env import shared_env

    env = shared_env(args.task, robot=args.robot)
    try:
        robot, gripper = env.robot, env.robot.gripper
        obs = env.reset()
        assert set(obs["images"]) == set(robot.camera_specs())
        home = robot.start_canonical()[None]
        columns = list(robot.gripper_indices)
        arms = [c for c in range(robot.action_dim) if c not in columns]
        fingers = [[env.joint_names.index(j) for j in robot.finger_joints[side]] for side in robot.sides]
        span = gripper.parameters["open"] - gripper.parameters["closed"]

        def run(opening, steps):
            command = home.copy()
            command[0, columns] = opening
            for _ in range(steps):
                observation, _, _ = env.step(command, render=False)
            q = N(env.art.data.joint_pos)[0]
            state = env.policy_state()[0]
            assert np.isfinite(state).all()
            mirror = float(max(abs(q[left] + q[right]) for left, right in fingers))
            gap = np.abs(state[arms] - home[0, arms])
            result.setdefault("drift_column", {})[f"{opening}"] = (arms[int(gap.argmax())], round(float(gap.max()), 4))
            return state, mirror, float(gap.max())

        def frames(tag):
            if not args.frames:
                return
            import os

            from PIL import Image

            os.makedirs(args.frames, exist_ok=True)
            images = env.step(command_at[tag], render=True)[0]["images"]
            for key, image in images.items():
                Image.fromarray(np.asarray(image[0])).save(f"{args.frames}/{args.robot}_{tag}_{key}.png")

        command_at = {tag: home.copy() for tag in ("open", "shut")}
        command_at["shut"][0, columns] = 0.0
        result = dict(robot=args.robot, gripper=gripper.name, backend=env.backend.family)
        if env.backend.family == "newton":  # the pads' torsional contact reached the solver
            from isaaclab_newton.physics import NewtonManager

            model = NewtonManager._solver.mjw_model
            torsional = model.geom_condim.numpy() == 4
            result["pad_geoms"] = int(torsional.sum())
            friction = model.geom_friction.numpy()[0][torsional.reshape(-1)[:model.geom_friction.shape[1]]]
            result["pad_torsion"] = sorted({round(float(v), 4) for v in friction[:, 1]})
            assert torsional.any() and result["pad_torsion"] == [gripper.parameters["pad_torsion"]], result
        state, mirror, drift = run(1.0, 60)
        result["hold"] = dict(opening=state[columns].round(3).tolist(), mirror=round(mirror, 4), arm_drift=round(drift, 4))
        assert (state[columns] > 0.9).all() and mirror < 0.03 and drift < 0.03, result
        frames("open")
        state, mirror, drift = run(0.5, 45)
        result["half"] = dict(opening=state[columns].round(3).tolist(), mirror=round(mirror, 4), arm_drift=round(drift, 4))
        assert (np.abs(state[columns] - 0.5) < 0.1).all() and mirror < 0.03 and drift < 0.03, result
        state, mirror, drift = run(0.0, 60)
        # the jaws stop on each other, not at the commanded stop behind that contact
        meet = (gripper.parameters["pads_meet"] - gripper.parameters["closed"]) / span
        result["shut"] = dict(opening=state[columns].round(3).tolist(), expected=round(float(meet), 3),
                              mirror=round(mirror, 4), arm_drift=round(drift, 4))
        assert (np.abs(state[columns] - meet) < 0.06).all() and mirror < 0.05 and drift < 0.03, result
        frames("shut")
        state, mirror, drift = run(1.0, 60)
        result["reopen"] = dict(opening=state[columns].round(3).tolist(), mirror=round(mirror, 4))
        assert (state[columns] > 0.9).all(), result
        if env.streams:  # the camera's own clock: the jaws close in view, the policy sees them late
            live = {key: [] for key in env.streams}
            for key, stream in env.streams.items():
                def deliver(step, key=key, inner=stream.deliver, **arrays):
                    live[key].append(arrays["rgb"])
                    return inner(step, **arrays)
                stream.deliver = deliver
            ages, moving = {key: [] for key in env.streams}, 0
            for _ in range(20):
                images = env.step(command_at["shut"], render=True)[0]["images"]
                for key, stream in env.streams.items():
                    back = int(round(float(stream.age[0]) * env.control_hz))
                    ages[key].append(float(stream.age[0]))
                    # exactly an earlier render, the one the stream's clock names
                    assert np.array_equal(images[key][0], live[key][-1 - back][0]), (key, back)
                    moving += int(not np.array_equal(images[key][0], live[key][-1][0]))
            timing = gripper.stream
            for key, age in ages.items():
                late = age[8:]  # past the renders held from before the jaws moved
                assert min(late) >= timing["latency"] - 0.5 / env.control_hz - 1e-9, (key, age)
                assert max(late) <= timing["latency"] + 1 / timing["rate_hz"] + 0.5 / env.control_hz + 1e-9, (key, age)
            assert moving, "the delayed wrist views never differed from the live ones while the jaws closed"
            result["stream"] = {key: dict(age_s=[round(min(age[8:]), 4), round(max(age[8:]), 4)],
                                          phase=round(float(env.streams[key].phases[0]), 3)) for key, age in ages.items()}
        print("GRIPPER " + json.dumps(result), flush=True)
    finally:
        env.close()
    print(f"PASSED -- {args.robot} arm hold, mirrored jaws, jaw contact and wrist views", flush=True)
    done()


if __name__ == "__main__":
    main()
