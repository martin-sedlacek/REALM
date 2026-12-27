"""Minimal Gymnasium-style rollout using :class:`realm.gym_env.RealmGymEnv` with random actions.

    python -u examples/05_gym_rollout.py --viz none --sim_preset smoke --steps 20
"""
from __future__ import annotations

import argparse

import numpy as np

from realm.config.shared import DEFAULT_SEED
from realm.environments.planner import PlanRequest, build_plan
from realm.gym_env import ACTION_DIMS, RealmGymEnv
from realm.run.eval import SIM_PRESET_NAMES, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS
from realm.run.run_config import CameraSetup
from realm.sim.launcher import add_realm_launcher_args, launch
from realm.sim.presets import DEFAULT_PRESET, resolve_preset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--perturbation_id", type=int, default=0)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--control", default="joint", choices=tuple(ACTION_DIMS))
    parser.add_argument("--sim_preset", default=DEFAULT_PRESET, choices=SIM_PRESET_NAMES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    add_realm_launcher_args(parser)
    args = parser.parse_args()

    preset = resolve_preset(args.sim_preset)
    rng = np.random.default_rng(args.seed)
    plan = build_plan(PlanRequest(
        task=f"REALM_DROID10_TWIN/{SUPPORTED_TASKS[args.task_id]}/default.yaml",
        perturbation=SUPPORTED_PERTURBATIONS[args.perturbation_id],
        num_envs=args.num_envs,
        control=args.control,
    ), rng)

    with launch(preset, args):
        from realm.environments.env import droid_env

        raw_env = droid_env(plan, preset, CameraSetup(render=True, record=False), args.device)
        with RealmGymEnv(raw_env, max_steps=args.steps, control_mode=args.control) as env:
            obs, info = env.reset(seed=args.seed)
            print("Reset obs keys:", sorted(obs), "stages:", info["stage_names"])
            for _ in range(args.steps):
                actions = rng.uniform(-0.05, 0.05, size=(env.num_envs, env.action_dim)).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(actions)
                if (terminated | truncated).all():
                    break
            print(f"Finished after {info['step']} steps; final reward={reward.tolist()}")
