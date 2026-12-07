"""Clara gate for YAM joint columns, continuous grippers and calibrated cameras."""

from __future__ import annotations

import argparse


def main():
    from realm.robots.yam import ROBOTS
    from realm.sim.launcher import add_args, done, start

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=ROBOTS, default="YAM_crank_bimanual_aligned_pd_control")
    parser.add_argument("--no_render", action="store_true")
    add_args(parser)
    args = parser.parse_args()
    start(args)

    import numpy as np

    from realm.sim.arrays import N
    from realm.environments.env import shared_env

    env = shared_env(
        "DROID10/put_banana_into_box", robot=args.robot, cameras=not args.no_render
    )
    try:
        obs = env.reset()
        assert obs["state"].shape == (1, env.robot.action_dim)
        if not args.no_render:
            assert set(obs["images"]) == set(env.robot.image_sizes)
            for key, model in env.robot.camera_models(head_stereo=env.head_stereo).items():
                _, _, height, width = model["crop"]
                assert obs["images"][key].shape == (1, height, width, 3)
        home = env.robot.start_canonical()[None]
        expected_names = [
            j
            for s in env.robot.sides
            for j in [*env.robot.arm_joints[s], env.robot.finger_joints[s][0]]
        ]
        for column, name in enumerate(expected_names):
            before = env.policy_state()[0, column]
            command = home.copy()
            command[0, column] = (
                0.25 if column in env.robot.gripper_indices else before + 0.08
            )
            targets = N(env.drive.joint_targets(command))[0]
            expected = env.robot.canonical_to_joint_targets(command[0])
            for joint, value in expected.items():
                assert np.isclose(targets[env.joint_names.index(joint)], value)
            for _ in range(25):
                env.step(command, render=False)
            after = env.policy_state()[0, column]
            assert np.isfinite(env.policy_state()).all()
            assert abs(after - before) > 0.005, (column, name, before, after)
            if column in env.robot.gripper_indices:
                assert abs(after - 0.25) < 0.15, (column, after)
            for _ in range(25):
                env.step(home, render=False)
        assert np.all(env.policy_state()[0, list(env.robot.gripper_indices)] > 0.85)
    finally:
        env.close()
    print(
        f"PASSED -- {args.robot} joint columns, grippers and camera layout", flush=True
    )
    done()


if __name__ == "__main__":
    main()
