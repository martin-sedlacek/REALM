"""Real-episode replay for DROID: recorded DROID 1.0.1 joint commands through REALM's joint-mode path (R3.2).

    uv run python -m tooling.robots.arm_replay.droid_replay export --out tmp/sysid/episodes \\
        --root /mnt/datasets/lerobot/droid_1.0.1                                              # host: parquet -> npz
    ./scripts/run_apptainer.sh python -u -m tooling.robots.arm_replay.droid_replay replay \\
        --episodes-dir /app/tmp/sysid/episodes --episodes 0 1 3 --out /app/tmp/sysid/runs/current
    uv run python -m tooling.robots.arm_replay.droid_replay compare tmp/sysid/runs/current

Restored from the pre-cut tree (``git show 91ac219^:tooling/robots/arm_replay/droid_replay.py``) onto the 1.5 module
paths, without the R3.3 contact trace. ``export`` (host, pandas) writes each episode of ``droid_episodes.yaml`` as one
npz, so the container needs neither pandas nor the dataset. ``replay`` (GPU) builds ONE wave of the twin's bare scene
(``--task``'s support and main object only, :func:`replay_plan`) holding one env per (episode, parameter row): each
env resets to its recording's first measured joints and receives its recording's ``action.joint_position`` rows
through ``Env.step`` at 15 Hz, the gripper binarised as ``realm.run.rollout`` does (DROID data is closure-valued).
Episodes shorter than the wave's step count hold their last command; the extra steps are dropped on save.

``--param-grid <json>`` (a list of rows) replays every episode once per row, each env with its row's arm physics
written after the build (:func:`apply_arm_params`: ``armature`` / ``viscous_friction`` / ``friction`` per arm joint,
``link_mass_scale`` per arm link, inertia scaled with mass); a missing key keeps the built value. Without it one row
``{}`` replays the robot settings as built (``--robot``). Writes ``<out>/droid_ep<NNNNNN>_<preset>_joint[_p<k>].npz``.

``compare`` prints mean absolute joint error per joint: the sim state after step t against the real row
:data:`REAL_OFFSET` = t + 2 (one control period after command t was sent), and with the best fixed extra lag.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPISODES_YAML = HERE / "droid_episodes.yaml"
FPS = 15
DEFAULT_TASK = "put_green_block_into_bowl"
#: panda_hand origin in the panda_link7 frame (m): the TCP the R3.2 EE statistic reads.
FLANGE = np.array([0.0, 0.0, 0.107])
ARM_LINKS = tuple(f"panda_link{i}" for i in range(1, 8))
#: Per-env arm physics :func:`apply_arm_params` writes, each a 7-vector (joints 1-7 / links 1-7).
PARAM_KEYS = ("armature", "viscous_friction", "friction", "link_mass_scale")


def episode_list(path=EPISODES_YAML) -> list:
    from realm.config.io import load_yaml

    return [int(e) for e in load_yaml(Path(path).read_text())["episodes"]]


def _stack(df, key):
    x = np.stack(df[key].to_numpy()).astype(float)
    return x[:, None] if x.ndim == 1 else x


def read_parquet(path) -> dict:
    "One DROID 1.0.1 LeRobot episode as arrays: commands (joint + gripper), measured state, EE poses."
    import pandas as pd

    df = pd.read_parquet(path)
    return dict(cmd=np.c_[_stack(df, "action.joint_position"), _stack(df, "action.gripper_position")[:, :1]],
                meas=np.c_[_stack(df, "observation.state.joint_position"),
                           _stack(df, "observation.state.gripper_position")[:, :1]],
                cart_meas=_stack(df, "observation.state.cartesian_position"),
                task=np.asarray(str(df["language_instruction"].iloc[0]) if "language_instruction" in df else ""))


def episode_file(root, episode: int) -> Path:
    return Path(root) / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet"


def export(episodes, out, root) -> list:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for episode in episodes:
        data = read_parquet(episode_file(root, episode))
        path = out / f"droid_ep{episode:06d}.npz"
        np.savez_compressed(path, episode=np.asarray(episode), **data)
        written.append(path)
    return written


def load_episode(directory, episode: int, max_steps=None) -> dict:
    z = np.load(Path(directory) / f"droid_ep{episode:06d}.npz", allow_pickle=False)
    data = {k: z[k] for k in z.files}
    if max_steps:
        data = {k: (v[:max_steps] if v.ndim and len(v) == len(z["cmd"]) else v) for k, v in data.items()}
    return data


def commands(data: dict) -> np.ndarray:
    "(T, 8) joint-mode env commands: ``action.joint_position``, then the binarised gripper (closure-valued data)."
    from realm.run.rollout import binarize_gripper

    gripper = np.array([binarize_gripper(v, inverted=True) for v in data["cmd"][:, 7]], float)
    return np.c_[np.asarray(data["cmd"][:, :7], float), gripper]


def run_stem(episode: int, preset: str, row=None) -> str:
    return f"droid_ep{episode:06d}_{preset}_joint" + ("" if row is None else f"_p{row:03d}")


#: The real row that matches the sim state after step t, derived from the raw DROID 1.0.1 logs' time fields (39
#: episodes, 13 labs): row t's command is sent about 63 ms after row t's state is read, about 7 ms before row t + 1's,
#: so one control period after command t is row t + 2. Not fitted to the tracking error.
REAL_OFFSET = 2


def aligned(sim, real, lag: int = 0, offset: int = REAL_OFFSET):
    "(sim[t], real[t + offset + lag]) arm joints over the common steps."
    sim, real = np.asarray(sim, float)[:, :7], np.asarray(real, float)[:, :7]
    shift = offset + lag
    n = min(len(sim), len(real) - shift)
    return sim[:n], real[shift:shift + n]


def tracking_error(sim, real, lag: int = 0, offset: int = REAL_OFFSET, stop=None) -> np.ndarray:
    "Mean |sim - real| per joint [rad] over sim steps [0, ``stop``), sim_t against real row t + ``offset`` + ``lag``."
    a, b = aligned(sim, real, lag, offset)
    return np.abs(a[:stop] - b[:stop]).mean(0)


def best_lag(sim, real, max_lag: int = 5, offset: int = REAL_OFFSET, stop=None) -> int:
    "The fixed real-arm delay (steps, 0..``max_lag``) on top of ``offset`` that minimises the mean joint error."
    return int(np.argmin([tracking_error(sim, real, lag, offset, stop).mean() for lag in range(max_lag + 1)]))


def free_end(cmd) -> int:
    "Steps before the first gripper-close command (closure-valued: > 0.5 closes); all steps when it never closes."
    closed = np.nonzero(np.asarray(cmd, float)[:, 7] > 0.5)[0]
    return int(closed[0]) if len(closed) else len(cmd)


def forward(q, chain):
    "(rotations (n, 7, 3, 3), origins (n, 7, 3)) of the reference Panda's jointed links (``droid_control.panda_chain``)."
    q = np.asarray(q, float)[:, :7]
    cos, sin, zero, one = np.cos(q), np.sin(q), np.zeros_like(q), np.ones_like(q)
    spin = np.stack((np.stack((cos, -sin, zero), -1), np.stack((sin, cos, zero), -1),
                     np.stack((zero, zero, one), -1)), -2)
    rotations, origins = [], []
    rotation, origin = None, np.broadcast_to(chain["offset"][0], (len(q), 3))
    for i in range(7):
        local = chain["rotation"][i] @ spin[:, i]
        if rotation is None:
            rotation = local
        else:
            origin = origin + (rotation @ chain["offset"][i][:, None])[..., 0]
            rotation = rotation @ local
        rotations.append(rotation)
        origins.append(origin)
    return np.stack(rotations, 1), np.stack(origins, 1)


def hand(q, chain=None) -> np.ndarray:
    "(n, 3) panda_hand origin in the robot base frame for arm joints ``q``: the TCP of the EE statistic."
    if chain is None:
        from realm.robots.droid_control import panda_chain

        chain = panda_chain()
    rotation, origin = forward(q, chain)
    return origin[:, -1] + rotation[:, -1] @ FLANGE


def compare(directories, max_lag: int = 5) -> dict:
    "{directory: {stem: dict(error, lag, error_lag)}} over every replay npz; printed by ``main``."
    out = {}
    for directory in directories:
        rows = {}
        for path in sorted(Path(directory).glob("droid_ep*_*.npz")):
            z = np.load(path, allow_pickle=False)
            lag = best_lag(z["sim"], z["real"], max_lag)
            rows[path.stem] = dict(error=tracking_error(z["sim"], z["real"]), lag=lag,
                                   error_lag=tracking_error(z["sim"], z["real"], lag))
        out[str(directory)] = rows
    return out


#: ``replay`` keeps only the support the arm works over and the one main object an EnvSpec must hold.
BARE_ROLES = ("surface", "main")


def replay_plan(cfg, reset_poses, seed: int, robot: str = "DROID"):
    """One wave, one env per entry of ``reset_poses``: the twin's Default plan, bare (support and main only), each
    env's reset pose its own."""
    import dataclasses

    from realm.environments.planner import build_plan, default_background

    n = len(reset_poses)
    plan = build_plan(cfg, "Default", n, np.random.default_rng(seed), seed=seed, run_ids=list(range(n)),
                      control="joint", robot=robot)
    for i, reset in enumerate(reset_poses):
        spec = plan.env_specs[i]
        spec.extras.setdefault("background", default_background(cfg))
        spec.robot.reset_joint_pos = [float(v) for v in reset]
        plan.env_specs[i] = dataclasses.replace(spec, objects=[o for o in spec.objects if o.role in BARE_ROLES])
    return plan


class ArmParams:
    """Per-env arm physics on a built DROID wave (container only): the built values read once, then rows written as
    absolute values (``link_mass_scale`` relative to the built masses), so repeated writes never compound.

    Isaac Lab 3.0 (isaaclab_isaacsim assets/articulation/articulation.py): ``write_joint_armature_to_sim_index``,
    ``write_joint_friction_coefficient_to_sim_index`` (static = ``friction`` [N m], ``viscous`` [N m s/rad], the
    ``ImplicitActuatorCfg`` fields of the same names), ``set_masses_index`` / ``set_inertias_index``."""

    def __init__(self, h):
        import torch

        from realm.sim.arrays import T

        self.h, self.torch = h, torch
        robot, data = h.robot, h.robot.data
        self.joint_ids = list(h.arm_joint_ids)
        names = list(robot.body_names)
        self.body_ids = [names.index(link) for link in ARM_LINKS]
        pick = lambda x: T(x)[:, self.joint_ids].clone()
        self.built = dict(armature=pick(data.joint_armature), friction=pick(data.joint_friction_coeff),
                          viscous_friction=pick(data.joint_viscous_friction_coeff))
        self.mass = T(data.body_mass).clone()
        self.inertia = T(data.body_inertia).clone()

    def built_values(self) -> dict:
        "env 0's built arm values (7-vectors) and link masses [kg], for the record."
        out = {k: [float(x) for x in v[0].cpu()] for k, v in self.built.items()}
        out["link_mass"] = [float(self.mass[0, b].cpu()) for b in self.body_ids]
        return out

    def apply(self, rows) -> None:
        "One row (dict) per env; a missing key writes the built value back."
        torch, robot = self.torch, self.h.robot
        n = len(rows)
        if n != self.h.num_envs:
            raise ValueError(f"{n} parameter rows for {self.h.num_envs} envs")
        ids = list(range(n))

        def matrix(key, built):
            out = built.clone()
            for i, row in enumerate(rows):
                if row.get(key) is not None:
                    out[i] = torch.as_tensor(np.asarray(row[key], float), dtype=out.dtype, device=out.device)
            return out

        robot.write_joint_armature_to_sim_index(armature=matrix("armature", self.built["armature"]),
                                                joint_ids=self.joint_ids, env_ids=ids)
        robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=matrix("friction", self.built["friction"]),
            joint_viscous_friction_coeff=matrix("viscous_friction", self.built["viscous_friction"]),
            joint_ids=self.joint_ids, env_ids=ids)
        scale = torch.ones_like(self.mass)
        for i, row in enumerate(rows):
            if row.get("link_mass_scale") is not None:
                scale[i, self.body_ids] = torch.as_tensor(np.asarray(row["link_mass_scale"], float),
                                                          dtype=scale.dtype, device=scale.device)
        robot.set_masses_index(masses=self.mass * scale, env_ids=ids)
        robot.set_inertias_index(inertias=self.inertia * scale[..., None], env_ids=ids)

    def read_back(self) -> dict:
        "The engine's per-env arm values after :meth:`apply` (N, 7) each, and link masses."
        from realm.sim.arrays import N

        data = self.h.robot.data
        out = {k: N(getattr(data, a))[:, self.joint_ids] for k, a in
               (("armature", "joint_armature"), ("friction", "joint_friction_coeff"),
                ("viscous_friction", "joint_viscous_friction_coeff"))}
        out["link_mass"] = N(data.body_mass)[:, self.body_ids]
        return out


class BatchReplay:
    """A built DROID wave replaying fixed recordings, one per env (container only): :meth:`run` writes a parameter
    row per env, resets and steps every recording's commands; returns the (N, T, 7) arm joints after each step."""

    def __init__(self, episodes: list, preset, device: str, task: str = DEFAULT_TASK, seed: int = 1234,
                 robot: str = "DROID", max_steps=None):
        from realm.environments.env import droid_env
        from realm.run.run_config import CameraSetup

        from tooling.common import twin_config

        self.episodes = episodes
        steps = max(len(e["cmd"]) for e in episodes)
        self.steps = steps if max_steps is None else min(steps, int(max_steps))
        cmds = []
        for e in episodes:
            c = commands(e)[:self.steps]
            cmds.append(np.concatenate([c, np.repeat(c[-1:], self.steps - len(c), 0)]))
        self.commands = np.stack(cmds, 1)                       # (T, N, 8)
        plan = replay_plan(twin_config(task), [e["meas"][0, :7] for e in episodes], seed, robot)
        self.env = droid_env(plan, preset, CameraSetup(render=False, record=False), device)
        robot_rows = self.env.h.instance_env_ids.get("robot")
        if robot_rows is not None and list(robot_rows) != list(range(len(episodes))):
            raise RuntimeError(f"robot instances are not in env order: {robot_rows}")
        self.params = ArmParams(self.env.h)

    def run(self, rows=None, steps=None) -> tuple:
        """(sim (N, T, 7) arm joints after each step, start gap (N,) rad) for parameter ``rows``; None writes nothing (the
        robot settings as built, or the last rows written)."""
        env = self.env
        if rows is not None:
            self.params.apply(rows)
        obs = env.reset()
        start_gap = np.abs(np.asarray(obs.joint_pos) - np.stack([e["meas"][0, :7] for e in self.episodes])).max(1)
        sim = []
        for command in self.commands[:steps or self.steps]:
            obs = env.step(command).obs
            sim.append(np.asarray(obs.joint_pos, float).copy())
        return np.stack(sim, 1), start_gap

    def close(self):
        self.env.close()


def replay(args) -> int:
    "GPU: every episode of ``--episodes`` x every row of ``--param-grid`` in one wave."
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset_from_args

    preset = resolve_preset_from_args(args)
    grid = json.loads(Path(args.param_grid).read_text()) if args.param_grid else [{}]
    eps = [load_episode(args.episodes_dir, e, args.max_steps) for e in args.episodes]
    slots = [(k, j) for k in range(len(grid)) for j in range(len(eps))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"REPLAY {len(eps)} episodes x {len(grid)} rows = {len(slots)} envs, preset={preset.name}", flush=True)
    with launch(preset, args, cameras=False):
        batch = BatchReplay([eps[j] for _, j in slots], preset, args.device, args.task, args.seed, args.robot)
        try:
            print("REPLAY built " + json.dumps(batch.params.built_values()), flush=True)
            for repeat in range(args.repeats):
                t0 = time.time()
                sim, gap = batch.run([grid[k] for k, _ in slots])
                back = batch.params.read_back()
                print(f"REPLAY pass {repeat}: {len(slots)} envs x {batch.steps} steps in {time.time() - t0:.1f} s; "
                      "engine values, last env: " + json.dumps({k: [round(float(x), 4) for x in v[-1]]
                                                               for k, v in back.items()}), flush=True)
                target = out if args.repeats == 1 else out / f"repeat{repeat}"
                target.mkdir(parents=True, exist_ok=True)
                for i, (k, j) in enumerate(slots):
                    e = eps[j]
                    n = len(e["cmd"])
                    stem = run_stem(int(args.episodes[j]), preset.physics_family, None if not args.param_grid else k)
                    np.savez_compressed(target / f"{stem}.npz", sim=sim[i, :n], real=e["meas"], cmd=e["cmd"],
                                        start_gap=gap[i], params=np.asarray(json.dumps(grid[k])),
                                        meta=np.asarray(json.dumps(dict(episode=int(args.episodes[j]), row=k,
                                                                        preset=preset.name, task=args.task,
                                                                        robot=args.robot, seed=args.seed, hz=FPS))))
                    error = tracking_error(sim[i, :n], e["meas"])
                    print(f"REPLAY {target.name}/{stem} gap {gap[i]:.4f} rad |dq| mrad "
                          + " ".join(f"{1000 * v:.1f}" for v in error), flush=True)
        finally:
            batch.close()
    print("REPLAY_DONE 0", flush=True)
    sys.stdout.flush()
    os._exit(0)


def add_replay_args(r) -> None:
    r.add_argument("--episodes-dir", type=Path, required=True)
    r.add_argument("--episodes", nargs="+", type=int, required=True)
    r.add_argument("--task", default=DEFAULT_TASK, help="twin task whose bare Default scene hosts the replay")
    r.add_argument("--robot", default="DROID", help="robot settings (realm/config/robots/<name>.yaml)")
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--max_steps", type=int, default=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--episodes", nargs="+", type=int, default=None)
    e.add_argument("--root", type=Path, required=True, help="DROID 1.0.1 LeRobot root")
    c = sub.add_parser("compare")
    c.add_argument("dirs", nargs="+", type=Path)
    c.add_argument("--max-lag", type=int, default=5)
    r = sub.add_parser("replay")
    add_replay_args(r)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--param-grid", type=Path, default=None, help="JSON list of per-env arm physics rows")
    r.add_argument("--repeats", type=int, default=1, help="replay the same wave this many times (seed noise)")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["replay"]:
        from tooling.common import add_launcher_args, add_preset_args

        add_launcher_args(r)
        if "--sim_preset" not in r._option_string_actions:
            add_preset_args(r)
    args = parser.parse_args(argv)
    if args.cmd == "export":
        for path in export(args.episodes or episode_list(), args.out, args.root):
            print(path)
        return 0
    if args.cmd == "compare":
        for directory, rows in compare(args.dirs, args.max_lag).items():
            print(directory)
            for stem, row in rows.items():
                print(f"  {stem}: |dq| mrad " + " ".join(f"{1000 * v:.1f}" for v in row["error"])
                      + f" | lag {row['lag']}: " + " ".join(f"{1000 * v:.1f}" for v in row["error_lag"]))
        print(f"|dq|: sim after step t vs real row t + {REAL_OFFSET} (+ lag: real-arm delay)")
        return 0
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
