"""Render the policy cameras of one saved twin-matrix plan under a chosen preset. GPU.

    REALM_LOG_DIR=<cell dir with input.json> ./scripts/run_apptainer.sh python -u -m tooling.gallery.plan_render \
        --input /logs/input.json --sim_preset physx --viz none

``input.json`` is a cell of ``tooling.physics.twin_matrix prepare``. The scene is built, reset and held
for ``--steps`` control steps exactly as ``tooling.physics.twin_cell`` does, then the policy images are
written to ``<cell>/images/<camera>.jpg`` and ``<cell>/render.json``. No physics verdict: this is the
renderer comparison (same saved plan on Newton + OVRTX, Newton + Kit RTX or PhysX + Kit RTX), so the
source identity is recorded, not required to match the plan's.

``--sim_preset newton --renderer isaacsim_rtx`` keeps Newton and swaps only the renderer.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback

import numpy as np

from tooling.common import twin_config, write_json
from tooling.physics.twin_matrix import source_identity

RENDER_EVERY = 16     # control steps per rendered step; the last step is always rendered


def render(payload, args, preset, record):
    shared = payload['robot'] != 'DROID'
    if shared:
        from realm.environments.env import shared_env
        env = shared_env(twin_config(payload['task']), robot=payload['robot'],
                      num_envs=1, seed=payload['seed'], cameras=True, plan=payload['plan'],
                      perturbation=payload['kind'], background=payload['plan']['env_specs'][0]['extras']['background'])
        record['backend'] = dict(physics=env.backend.physics, renderer=env.backend.renderer)
    else:
        from realm.environments.env import droid_env
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup
        env = droid_env(ScenePlan.from_dict(payload['plan']), preset, CameraSetup(render=True, record=False),
                       args.device)
        record['backend'] = dict(physics=preset.physics, renderer=preset.renderer)
    try:
        obs = env.reset()
        if shared:
            action = np.asarray(env.policy_state()).copy()
            action[:, env.robot.gripper_indices] = 1.
        else:
            obs = env.warmup()
            action = np.concatenate([obs.joint_pos, np.ones((1, 1))], axis=1)
        rendered, plain = [], []
        for i in range(args.steps):
            shown = i % RENDER_EVERY == RENDER_EVERY-1 or i == args.steps-1
            started = time.perf_counter()
            result = env.step(action, render=shown)
            (rendered if shown else plain).append(time.perf_counter()-started)
            if shown:
                obs = result[0]
        # the first rendered step pays the scene's first frame (shader / material loading): reported apart
        record['timing'] = dict(first_render_step_s=round(rendered[0], 4),
                                render_step_s=[round(t, 4) for t in rendered[1:]],
                                plain_step_median_s=round(float(np.median(plain)), 4),
                                render_steps=len(rendered), plain_steps=len(plain))
        if shared:
            images = {name: pixels[0] for name, pixels in obs['images'].items() if name != 'scene'}
        else:
            images = {'external_0': obs.base_im[0], 'wrist': obs.wrist_im[0]}
        from tooling.gallery.render import save_jpeg
        rows = []
        for name, pixels in images.items():
            pixels = np.asarray(pixels)
            if pixels.dtype != np.uint8:
                pixels = np.clip(pixels*(255. if pixels.max() <= 1. else 1.), 0, 255).astype(np.uint8)
            save_jpeg(args.input.parent/f'images/{name}.jpg', pixels, 95)
            np.save(args.input.parent/f'images/{name}.npy', pixels[..., :3])
            rows.append(dict(camera=name, mean=float(pixels.mean()), std=float(pixels.std()),
                             rgb_mean=pixels[..., :3].reshape(-1, 3).mean(0).tolist(),
                             size=[int(pixels.shape[1]), int(pixels.shape[0])]))
        record.update(images=rows, status='ok')
    finally:
        env.close()


def publish(out, record, started):
    "Write ``render.json`` and print the ``PLAN_RENDER`` verdict line (Kit's exit code says nothing)."
    record['wall_s'] = round(time.monotonic()-started, 2)
    write_json(out, record)
    print('PLAN_RENDER '+json.dumps({k: v for k, v in record.items() if k != 'execution_source'}), flush=True)
    sys.stdout.flush()


def main():
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)
    preview = argparse.ArgumentParser(add_help=False)
    preview.add_argument('--input', type=Path, required=True)
    known, _ = preview.parse_known_args()
    payload = json.loads(known.input.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=60)
    shared = payload['robot'] != 'DROID'
    if shared:
        from realm.sim.launcher import add_args
        add_args(parser)
    else:
        from realm.sim.launcher import add_realm_launcher_args
        add_realm_launcher_args(parser)
        parser.add_argument('--sim_preset', default=None)
        parser.add_argument('--renderer', default=None)
    args = parser.parse_args()
    args.seed = payload['seed']
    from realm.sim.presets import OVRTX_SETTINGS_ENV, resolve_preset
    preset = resolve_preset(args.sim_preset, renderer=getattr(args, 'renderer', None))
    record = {key: payload[key] for key in ('key', 'robot', 'task', 'kind', 'seed', 'plan_sha256')}
    record.update(status='running', preset=preset.name, execution_source=source_identity(),
                  node=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'),
                  ovrtx_settings=os.environ.get(OVRTX_SETTINGS_ENV))
    out = args.input.parent/'render.json'
    write_json(out, record)
    started = time.monotonic()
    try:
        if shared:
            from realm.sim.launcher import start
            start(args, cameras=True)
            render(payload, args, preset, record)
        else:
            from realm.sim.launcher import launch
            with launch(preset, args, cameras=True):
                render(payload, args, preset, record)
                publish(out, record, started)
                os._exit(0)
    except Exception as exc:
        traceback.print_exc()
        record.update(status='error', reason=f'{type(exc).__name__}: {exc}')
    publish(out, record, started)
    sys.stderr.flush()
    os._exit(0 if record['status'] == 'ok' else 1)


if __name__ == '__main__':
    main()
