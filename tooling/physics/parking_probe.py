"""Parking probe (P1f, wiki/Status.md "Simulator faults"; GPU): ``examples/02_evaluate.py`` with its arguments, one
fault injected once into env FAULT_ENV's main object at wave step T_FAULT, and every env's frames and states recorded:

    FAULT=none            nothing (the no-fault reference)
    FAULT=far:<metres>    the object's root moved <metres> along env-frame +x (velocity zeroed), once
    FAULT=nan             the object's root pose written as NaN, once

    PROBE_OUT=/logs/probe FAULT=far:1000000 ./scripts/run_apptainer.sh python -u tooling/physics/parking_probe.py \\
        --model_type debug --model_name debug --port 0 --viz none --robot DROID \\
        --task_cfg_path REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml --control joint --num_envs 16 \\
        --repeats 16 --max_steps 60 --horizon 16 --seed 1234 --no_record --no-render_on_demand --sim_preset physx

Per capture ``frames.jsonl`` holds, per camera and env, the sha1 of the uint8 image and its mean; ``states.npz`` per
step the robot's joint positions / velocities and link positions, every movable object instance's root pose (world)
with its env, and the env origins. ``tooling/physics/parking_compare.py`` compares a fault run with a no-fault run.
Environment: PROBE_OUT (required), FAULT, FAULT_ENV (3), T_FAULT (10).
"""
import hashlib
import json
import os
import runpy
import sys

OUT = os.environ["PROBE_OUT"]
os.makedirs(OUT, exist_ok=True)
FAULT = os.environ.get("FAULT", "none")
FAULT_ENV = int(os.environ.get("FAULT_ENV", "3"))
T_FAULT = int(os.environ.get("T_FAULT", "10"))
LOG = open(os.path.join(OUT, "frames.jsonl"), "a", buffering=1)
STATES = []


def _np(value):
    value = getattr(value, "torch", value)
    return value.detach().cpu().numpy() if hasattr(value, "detach") else value


def _main_handle(env):
    for name, h in env.h.env_objects[FAULT_ENV].items():
        if getattr(h.spec, "role", "") == "main" and h.asset is not None and h.inst >= 0:
            return name, h
    raise RuntimeError("no main object view in env %d" % FAULT_ENV)


def inject(env):
    import numpy as np
    import torch

    if env._pp_step != T_FAULT or FAULT == "none":
        return
    _, h = _main_handle(env)
    poses = np.array(_np(h.asset.data.root_pose_w), np.float64)
    if FAULT == "nan":
        poses[h.inst] = np.nan
    else:
        poses[h.inst, 0] += float(FAULT.split(":")[1])
    device = env.h.device
    h.asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(poses, dtype=torch.float32, device=device))
    vel = np.array(_np(h.asset.data.root_vel_w), np.float64)
    vel[h.inst] = 0.0
    h.asset.write_root_velocity_to_sim_index(root_velocity=torch.as_tensor(vel, dtype=torch.float32, device=device))
    print(f"[p1f_probe] step {env._pp_step}: FAULT={FAULT} written to env {FAULT_ENV}", flush=True)


def record_state(env):
    import numpy as np

    h = env.h
    objects, owners = [], []
    for e, handles in enumerate(h.env_objects):
        for name, oh in sorted(handles.items()):
            if oh.asset is not None and oh.inst >= 0 and not oh.spec.fixed_base:
                objects.append(np.array(_np(oh.asset.data.root_pose_w), np.float64)[oh.inst])
                owners.append(e)
    STATES.append(dict(step=env._pp_step, q=_np(h.robot.data.joint_pos).astype(np.float64),
                       qd=_np(h.robot.data.joint_vel).astype(np.float64),
                       body=_np(h.robot.data.body_link_pos_w).astype(np.float64),
                       obj=np.asarray(objects), owner=np.asarray(owners)))


def save_states(env):
    import numpy as np

    if not STATES:
        return
    np.savez_compressed(os.path.join(OUT, "states.npz"), step=np.array([s["step"] for s in STATES]),
                        q=np.stack([s["q"] for s in STATES]), qd=np.stack([s["qd"] for s in STATES]),
                        body=np.stack([s["body"] for s in STATES]), obj=np.stack([s["obj"] for s in STATES]),
                        owner=STATES[0]["owner"], origins=env._origins)
    STATES.clear()


def record_frames(env):
    import numpy as np

    out = dict(step=getattr(env, "_pp_step", -1), cameras={})
    for cam, camera in env.h.cameras.items():
        rgb = np.ascontiguousarray(_np(camera.data.output["rgb"])[..., :3])
        out["cameras"][cam] = dict(sha=[hashlib.sha1(rgb[i].tobytes()).hexdigest()[:16] for i in range(len(rgb))],
                                   mean=np.round(rgb.reshape(rgb.shape[0], -1).mean(axis=1), 3).tolist())
    LOG.write(json.dumps(out) + "\n")


def patch_env(env_module):
    cls = env_module.Env
    step, warmup, render, close = cls.step, cls.warmup, cls._capture, cls.close

    def warmup_(self, *a, **kw):
        obs = warmup(self, *a, **kw)
        self._pp_step = 0
        record_state(self)
        return obs

    def step_(self, *a, **kw):
        if getattr(self, "_pp_step", None) is not None:
            inject(self)
        out = step(self, *a, **kw)
        if getattr(self, "_pp_step", None) is not None:
            self._pp_step += 1
            record_state(self)
        return out

    def render_(self, *a, **kw):
        result = render(self, *a, **kw)
        try:
            record_frames(self)
        except Exception as exc:
            LOG.write(json.dumps(dict(error=f"{type(exc).__name__}: {exc}")) + "\n")
        return result

    def close_(self, *a, **kw):
        if self.h is not None:
            save_states(self)
        return close(self, *a, **kw)

    cls.step, cls.warmup, cls._capture, cls.close = step_, warmup_, render_, close_


if __name__ == "__main__":
    from realm import eval as eval_module

    import_stack = eval_module._import_stack

    def _import_stack():
        stack = import_stack()
        from realm.environments import env as env_module

        if not getattr(env_module, "_pp_probe", False):
            patch_env(env_module)
            env_module._pp_probe = True
        return stack

    eval_module._import_stack = _import_stack
    sys.argv = ["examples/02_evaluate.py"] + sys.argv[1:]
    runpy.run_path("examples/02_evaluate.py", run_name="__main__")
