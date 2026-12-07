"""Container gate for G1 scenes, action layouts, cameras and rubric evaluation."""

from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="G1D")
    parser.add_argument("--task", default="G1/put_fruit_on_plate")
    parser.add_argument("--background", default="studio")
    parser.add_argument("--steps", type=int, default=3)
    from realm.sim.launcher import add_args, done, start

    add_args(parser)
    args = parser.parse_args()
    start(args)

    import numpy as np

    from realm.robots.manipulators import ROBOTS
    from realm.environments.env import shared_env

    profile = ROBOTS[args.robot]()
    stereo = profile.family == "g1"
    env = shared_env(args.task, robot=args.robot, num_envs=2, head_stereo=stereo, background=args.background)
    try:
        assert not env.placeholders, env.placeholders
        assert not env.scorer.unsupported, env.scorer.unsupported
        obs = env.reset()
        assert obs["state"].shape == (2, env.robot.action_dim)
        assert set(obs["images"]) == set(profile.camera_specs(head_stereo=stereo))
        delivered = {key: model["crop"][2:] for key, model in env.robot.camera_models(head_stereo=stereo).items()}
        assert {key: image.shape for key, image in obs["images"].items()} == {
            key: (2, height, width, 3) for key, (height, width) in delivered.items()}
        action = np.tile(env.robot.start_canonical(), (2, 1))
        action[:, list(profile.gripper_indices)] = 0.5
        for _ in range(args.steps):
            obs, stages, success = env.step(action, render=True)
        assert np.isfinite(obs["state"]).all()
        assert stages.shape[0] == 2 and success.shape == (2,)
        print(
            "BIMANUAL "
            + json.dumps(
                dict(
                    robot=args.robot,
                    task=args.task,
                    placeholders=env.placeholders,
                    unsupported=env.scorer.unsupported,
                )
            ),
            flush=True,
        )
    finally:
        env.close()
    print("PASSED -- bimanual scene, controls, observations and rubric", flush=True)
    done()


if __name__ == "__main__":
    main()
