"""R3.2 real-episode replay for DROID: recorded DROID 1.0.1 commands through REALM's DROID action path.

    uv run python -m tooling.robots.arm_replay.droid_replay export --out logs/r32/episodes      # host: parquet -> npz
    ./scripts/run_apptainer.sh python -u -m tooling.robots.arm_replay.droid_replay replay \\
        --episodes-dir /logs/r32/episodes --episode 0 --control joint --sim_preset physx --out /logs/r32/runs/current
    uv run python -m tooling.robots.arm_replay.droid_replay compare logs/r32/runs/current logs/r32/runs/franka_ros

``export`` (host, pandas) writes each episode of ``droid_episodes.yaml`` (or ``--episodes``) as one npz, so the
container needs neither pandas nor the dataset. ``replay`` (GPU) plans the twin scene of ``--task`` (``--scene bare``, the default:
only its support and main object; ``hosted``: the whole Default scene, see :func:`replay_plan`) with the
recording's first measured joints as the reset pose, resets (no warm-up: it would close the gripper) and sends every
row through ``Env.step`` at 15 Hz: ``joint`` sends ``action.joint_position``; ``ee_absolute`` the commanded EE pose
``action.cartesian_position`` (robot base frame, xyz + extrinsic xyz Euler); ``ee_delta`` ``action.cartesian_velocity``
x [0.075 m]*3 + [0.15 rad]*3 (DROID's cartesian_velocity_to_delta). The gripper is binarised as ``realm.rollout``
does (DROID data is closure-valued: inverted). Writes ``<out>/droid_ep<NNNNNN>_<preset>_<control>.npz``.
``compare`` prints mean absolute joint error per joint (sim after step t against the real row :data:`REAL_OFFSET`
= t + 2, the real state one control period after command t was sent) per run, with and without the best fixed lag
(0..``--max-lag`` steps of real-arm delay on top), the same-index error (sim_t against real_t, the 2026-11-05
statistic) as a footnote, and, given several run directories, each against the first. ``alignment`` (this
directory) states the convention's evidence and adds the EE and motion-gain statistics. ``replay --trace`` (R3.3)
also saves, per control step, the gripper channel and the robot's contacts as ``trace_*`` arrays (:data:`TRACE_FIELDS`):
the finger joint's target, position, velocity and applied effort, the finger / main / target / environment contact
forces, the self-contact flag, the per-body robot contact force (``trace_body_names``) and the main and target
objects' positions, plus the robot's FilteredPairs census (``trace_filtered_pairs``, PhysX). ``trace`` (host) prints a
trace's close edges: when the target moved, when the finger did, and what touched the robot meanwhile. To replay
with another controller model, wrap the replay in
``python -m tooling.robots.inertial_compare run --chain <name> -- -m tooling.robots.arm_replay.droid_replay replay ...``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPISODES_YAML = HERE / "droid_episodes.yaml"
FPS = 15
#: DROID's cartesian_velocity_to_delta: a unit normalised velocity is this per-step delta (m, m, m, rad, rad, rad).
EE_DELTA_LIMITS = np.array([0.075] * 3 + [0.15] * 3)
DEFAULT_TASK = "put_green_block_into_bowl"
CONTROLS = ("joint", "ee_absolute", "ee_delta")
#: Per control step rows of ``replay --trace``: name -> what it holds (N = 1 env).
TRACE_FIELDS = {
    "grip_target": "finger_joint position target after the step [rad] (Newton: the slewed substep target)",
    "grip_q": "finger_joint position [rad]",
    "grip_qd": "finger_joint velocity [rad/s]",
    "grip_effort": "finger_joint applied effort [N m] (Isaac Lab data.applied_torque; NaN when absent)",
    "finger_force": "(2,) contact force of each finger sensor on the main object [N]",
    "main_force": "robot on the main object [N]",
    "target_force": "robot on the target object [N] (NaN without a target sensor)",
    "env_force": "robot on everything else (table, distractors, scenery) [N]",
    "self_contact": "1.0 when a non-adjacent robot body pair touches",
    "body_force": "(S,) net normal contact force per robot sensor body [N] (names: trace_body_names)",
    "main_pos": "main object's position in the env frame [m]",
    "target_pos": "target object's position in the env frame [m] (NaN without a target)",
}
#: A force above this counts as contact in ``trace`` summaries (realm's COLLISION_FORCE_EPS order) [N].
TRACE_CONTACT_N = 1e-3


def episode_list(path=EPISODES_YAML) -> list:
    from realm.config.io import load_yaml

    return [int(e) for e in load_yaml(Path(path).read_text())["episodes"]]


def _stack(df, key):
    x = np.stack(df[key].to_numpy()).astype(float)
    return x[:, None] if x.ndim == 1 else x


def read_parquet(path) -> dict:
    "One DROID 1.0.1 LeRobot episode as arrays: commands (joint + gripper), measured state, EE poses, velocities."
    import pandas as pd

    df = pd.read_parquet(path)
    return dict(cmd=np.c_[_stack(df, "action.joint_position"), _stack(df, "action.gripper_position")[:, :1]],
                meas=np.c_[_stack(df, "observation.state.joint_position"),
                           _stack(df, "observation.state.gripper_position")[:, :1]],
                cart_meas=_stack(df, "observation.state.cartesian_position"),
                cart_cmd=_stack(df, "action.cartesian_position"),
                cart_vel=_stack(df, "action.cartesian_velocity"),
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


def arm_commands(data: dict, control: str) -> np.ndarray:
    "(T, 6 or 7) arm part of each step's command for ``control``."
    if control == "joint":
        return np.asarray(data["cmd"][:, :7], float)
    if control == "ee_absolute":
        return np.asarray(data["cart_cmd"], float)
    if control == "ee_delta":
        return np.asarray(data["cart_vel"], float) * EE_DELTA_LIMITS
    raise ValueError(f"unknown control {control!r}; choose from {CONTROLS}")


def commands(data: dict, control: str) -> np.ndarray:
    "(T, A) env commands: the arm part, then the binarised gripper (closure-valued data: 1 open below 0.5)."
    from realm.rollout import binarize_gripper

    gripper = np.array([binarize_gripper(v, inverted=True) for v in data["cmd"][:, 7]], float)
    return np.c_[arm_commands(data, control), gripper]


def run_stem(episode: int, preset: str, control: str) -> str:
    return f"droid_ep{episode:06d}_{preset}_{control}"


#: The real row that matches the sim state after step t. Derived from the raw DROID 1.0.1 logs' own time fields
#: (``trajectory.h5`` ``observation/timestamp/control`` and ``.../robot_state``; 39 episodes, 13 labs), not fitted to
#: the tracking error: row t's state is read at the start of the control period and row t's command is sent about
#: 63 ms later, about 7 ms before row t + 1's state is read (that 7 ms is the residual: the absolute targets are
#: composed on the state read at send time, which equals row t + 1's). One control period after command t is
#: therefore row t + 2. One constant for every episode; ``alignment timing`` rechecks it. 0: the same-index pairing.
REAL_OFFSET = 2


def aligned(sim, real, lag: int = 0, offset: int = REAL_OFFSET):
    "(sim[t], real[t + offset + lag]) arm joints over the common steps."
    sim, real = np.asarray(sim, float)[:, :7], np.asarray(real, float)[:, :7]
    shift = offset + lag
    n = min(len(sim), len(real) - shift)
    return sim[:n], real[shift:shift + n]


def tracking_error(sim, real, lag: int = 0, offset: int = REAL_OFFSET) -> np.ndarray:
    """Mean |sim - real| per joint [rad]: the sim state after step t against the real row t + ``offset`` + ``lag``
    (``offset`` is the log's index convention, :data:`REAL_OFFSET`; ``lag`` > 0 removes a fixed delay of the real
    arm on top of it)."""
    a, b = aligned(sim, real, lag, offset)
    return np.abs(a - b).mean(0)


def best_lag(sim, real, max_lag: int = 5, offset: int = REAL_OFFSET) -> int:
    "The fixed real-arm delay (steps, 0..``max_lag``) on top of ``offset`` that minimises the mean joint error."
    return int(np.argmin([tracking_error(sim, real, lag, offset).mean() for lag in range(max_lag + 1)]))


def compare(directories, max_lag: int = 5) -> dict:
    "{directory: {stem: dict(error, lag, error_lag, error_same_index)}} over every replay npz; printed by ``main``."
    out = {}
    for directory in directories:
        rows = {}
        for path in sorted(Path(directory).glob("droid_ep*_*.npz")):
            z = np.load(path, allow_pickle=False)
            lag = best_lag(z["sim"], z["real"], max_lag)
            rows[path.stem] = dict(error=tracking_error(z["sim"], z["real"]), lag=lag,
                                   error_lag=tracking_error(z["sim"], z["real"], lag),
                                   error_same_index=tracking_error(z["sim"], z["real"], offset=0))
        out[str(directory)] = rows
    return out


class TraceRecorder:
    """``replay --trace``: one row of :data:`TRACE_FIELDS` per control step, read from the env after ``Env.step``.

    VERIFY-IN-CONTAINER: Isaac Lab 3.0.0 ``ArticulationData.joint_pos_target`` / ``applied_torque``
    (isaaclab_{physx,newton}/assets/articulation/articulation_data.py) and the robot-main contact sensor's
    ``net_normal_forces_w`` (as ``DroidReader._contact_tensors`` reads it, realm/environments/env.py)."""

    def __init__(self, env):
        from realm.sim.arrays import N

        self.env, self.N = env, N
        h = env.h
        self.gid = h.gripper_joint_id
        self.body_names = list(h.sensors[h.contacts.robot_main_key].body_names or [])
        self.rows = {k: [] for k in TRACE_FIELDS}

    def read(self):
        env, h, N = self.env, self.env.h, self.N
        data = h.robot.data
        nan = float("nan")
        row = dict(grip_target=float(N(data.joint_pos_target)[0, self.gid]), grip_q=float(N(data.joint_pos)[0, self.gid]),
                   grip_qd=float(N(data.joint_vel)[0, self.gid]),
                   grip_effort=float(N(data.applied_torque)[0, self.gid]) if hasattr(data, "applied_torque") else nan)
        finger, main, target, env_force, self_c = env.reader._contact_tensors()
        row.update(finger_force=np.asarray(finger[0], float), main_force=float(main[0]),
                   target_force=nan if target is None else float(target[0]), env_force=float(env_force[0]),
                   self_contact=float(bool(self_c[0])))
        net = N(h.sensors[h.contacts.robot_main_key].data.net_normal_forces_w)[0]
        row["body_force"] = np.linalg.norm(np.asarray(net, float), axis=-1)
        snap = env.reader._snapshot
        row["main_pos"] = np.asarray(snap.main.position, float)[0]
        row["target_pos"] = (np.full(3, nan) if snap.target is None else np.asarray(snap.target.position, float)[0])
        for k, v in row.items():
            self.rows[k].append(v)

    def arrays(self) -> dict:
        out = {f"trace_{k}": np.asarray(v, float) for k, v in self.rows.items()}
        out["trace_body_names"] = np.asarray(self.body_names)
        return out


def close_edges(cmd) -> list:
    "Steps whose closure command (column 7, closure-valued) crosses 0.5 upward: the close commands."
    closed = np.asarray(cmd, float)[:, 7] >= 0.5
    return [int(t) for t in np.flatnonzero(np.diff(closed.astype(int)) == 1) + 1]


def trace_summary(z, window: int = 30, moved_rad: float = 0.02) -> list:
    """Per close edge of a ``--trace`` npz (a mapping of its arrays): the step the finger target reached its new value,
    the step the finger joint moved ``moved_rad``, the peak effort before it moved, and which robot bodies (and
    which force channels) were in contact over that interval."""
    out = []
    names = [str(n) for n in z["trace_body_names"]]
    for t0 in close_edges(z["cmd"]):
        w = slice(t0, min(t0 + window, len(z["cmd"])))
        tgt, q = np.asarray(z["trace_grip_target"])[w], np.asarray(z["trace_grip_q"])[w]
        q0 = float(z["trace_grip_q"][t0 - 1]) if t0 else float(q[0])
        moved = np.flatnonzero(q - q0 > moved_rad)
        onset = int(moved[0]) if len(moved) else None
        span = slice(t0, t0 + (onset if onset is not None else len(q)) + 1)
        body = np.asarray(z["trace_body_force"])[span]
        touching = sorted({names[j] for j in np.flatnonzero((body > TRACE_CONTACT_N).any(axis=0))})
        channels = {k: float(np.nanmax(np.asarray(z[f"trace_{k}"])[span])) for k in ("main_force", "target_force",
                                                                                     "env_force", "self_contact")}
        channels["finger_force"] = float(np.asarray(z["trace_finger_force"])[span].max())
        reached = np.flatnonzero(np.abs(tgt - tgt[-1]) < 1e-3)
        out.append(dict(step=t0, target_from=float(z["trace_grip_target"][t0 - 1]) if t0 else None,
                        target_to=float(tgt[-1]), target_reached_after=int(reached[0]) + 1 if len(reached) else None,
                        moved_after=None if onset is None else onset + 1,
                        effort_peak=float(np.nanmax(np.abs(np.asarray(z["trace_grip_effort"])[span]))),
                        touching=touching, peak_forces=channels))
    return out


#: ``replay --scene``: ``bare`` (the default) keeps only the support the arm works over and the one main object an
#: EnvSpec must hold (realm/environments/spec.py ``__post_init__``); ``hosted`` replays in the twin's whole Default scene.
SCENES = ("bare", "hosted")
BARE_ROLES = ("surface", "main")


def replay_plan(cfg, scene: str, control: str, seed: int, reset_joint_pos):
    """The replay's one-env plan: the twin's Default plan from the planner, its reset pose set to the recording's first
    measured joints; ``bare`` drops every object whose role is not in :data:`BARE_ROLES` (target, distractors,
    scenery). The robot, its column and the support are the Default plan's in both scenes."""
    import dataclasses

    from realm.environments.planner import build_plan, default_background

    if scene not in SCENES:
        raise ValueError(f"unknown replay scene {scene!r}; choose from {SCENES}")
    plan = build_plan(cfg, "Default", 1, np.random.default_rng(seed), seed=seed, run_ids=[0], control=control)
    spec = plan.env_specs[0]
    spec.extras.setdefault("background", default_background(cfg))
    spec.robot.reset_joint_pos = [float(v) for v in reset_joint_pos]
    if scene == "bare":
        plan.env_specs[0] = dataclasses.replace(spec, objects=[o for o in spec.objects if o.role in BARE_ROLES])
    return plan


def replay(args) -> int:
    "GPU: one episode through the DROID env. VERIFY-IN-CONTAINER (Env API as on 0832400; not run on this tree)."
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset_from_args

    from tooling.common import twin_config

    preset = resolve_preset_from_args(args)
    data = load_episode(args.episodes_dir, args.episode, args.max_steps)
    stem = run_stem(args.episode, preset.name, args.control)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"REPLAY {stem}: T={len(data['cmd'])} task={args.task} preset={preset}", flush=True)
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.run_config import CameraSetup
        from realm.sim.arrays import N

        plan = replay_plan(twin_config(args.task), args.scene, args.control, args.seed, data["meas"][0, :7])
        env = droid_env(plan, preset, CameraSetup(render=False, record=False), args.device)
        try:
            obs = env.reset()
            start_gap = float(np.abs(obs.joint_pos[0] - data["meas"][0, :7]).max())
            print(f"REPLAY start gap (sim - real) max {start_gap:.4f} rad", flush=True)
            root_pos = N(env.h.robot.data.root_pos_w)[0] - N(env.h.env_origins)[0]
            root_quat = N(env.h.robot.data.root_quat_w)[0]
            trace = TraceRecorder(env) if args.trace else None
            extra = {}
            if trace is not None and preset.physics_family == "physx":
                from tooling.physics.touch_probe import filtered_pairs_census, robot_finger_census

                extra["trace_filtered_pairs"] = np.asarray(json.dumps(dict(filtered_pairs=filtered_pairs_census(env),
                                                                           fingers=robot_finger_census(env))))
            sim, ee = [], []
            for command in commands(data, args.control):
                obs = env.step(command[None]).obs
                sim.append(np.r_[obs.joint_pos[0], obs.gripper[0]])
                ee.append(np.r_[obs.ee_pos[0], obs.ee_quat[0]])
                if trace is not None:
                    trace.read()
            sim = np.stack(sim)
            if trace is not None:
                extra.update(trace.arrays())
            np.savez_compressed(out / f"{stem}.npz", sim=sim, **extra, real=data["meas"], cmd=data["cmd"], ee_env=np.stack(ee),
                                root_pos_env=root_pos, root_quat=root_quat, start_gap=start_gap,
                                meta=np.asarray(json.dumps(dict(episode=args.episode, preset=preset.name,
                                                                control=args.control, task=args.task, scene=args.scene,
                                                                seed=args.seed, hz=FPS))))
            error = tracking_error(sim, data["meas"])
            print(f"REPLAY saved {out / stem}.npz mean |dq| per joint [mrad] "
                  + " ".join(f"{1000 * e:.1f}" for e in error), flush=True)
        finally:
            env.close()
    print("REPLAY_DONE 0", flush=True)
    sys.stdout.flush()
    os._exit(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--episodes", nargs="+", type=int, default=None)
    e.add_argument("--root", type=Path, default=None, help="DROID 1.0.1 root (default: host_paths droid_dataset)")
    c = sub.add_parser("compare")
    c.add_argument("dirs", nargs="+", type=Path)
    c.add_argument("--max-lag", type=int, default=5)
    r = sub.add_parser("replay")
    r.add_argument("--episodes-dir", type=Path, required=True)
    r.add_argument("--episode", type=int, required=True)
    r.add_argument("--control", choices=CONTROLS, default="joint")
    r.add_argument("--task", default=DEFAULT_TASK, help="twin task whose Default scene hosts the replay")
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--max_steps", type=int, default=None)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--scene", choices=SCENES, default="bare",
                   help="bare (default): the support and the main only; hosted: the twin's whole Default scene")
    r.add_argument("--trace", action="store_true", help="also save the per-step gripper / contact rows (R3.3)")
    tr = sub.add_parser("trace", help="host: the close edges of --trace npz files")
    tr.add_argument("npz", nargs="+", type=Path)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["replay"]:
        from tooling.common import add_launcher_args, add_preset_args

        add_launcher_args(r, False)
        if "--sim_preset" not in r._option_string_actions:
            add_preset_args(r)
    args = parser.parse_args(argv)
    if args.cmd == "export":
        from realm.paths import host_path

        root = args.root or host_path("droid_dataset")
        if root is None:
            parser.error("no DROID dataset on this host: pass --root")
        for path in export(args.episodes or episode_list(), args.out, root):
            print(path)
        return 0
    if args.cmd == "trace":
        for path in args.npz:
            z = np.load(path, allow_pickle=False)
            for edge in trace_summary(z):
                print(f"{path.stem}: " + json.dumps(edge))
        return 0
    if args.cmd == "compare":
        result = compare(args.dirs, args.max_lag)
        reference = next(iter(result.values()))
        for directory, rows in result.items():
            print(directory)
            for stem, row in rows.items():
                line = (f"  {stem}: |dq| mrad " + " ".join(f"{1000 * v:.1f}" for v in row["error"])
                        + f" | lag {row['lag']}: " + " ".join(f"{1000 * v:.1f}" for v in row["error_lag"]))
                if directory != next(iter(result)) and stem in reference:
                    line += " | minus first dir: " + " ".join(
                        f"{1000 * v:+.2f}" for v in row["error"] - reference[stem]["error"])
                print(line + " | same index: " + " ".join(f"{1000 * v:.1f}" for v in row["error_same_index"]))
        print(f"|dq|: sim after step t vs real row t + {REAL_OFFSET} (+ lag: real-arm delay); same index: sim_t vs "
              "real_t, the 2026-11-05 statistic (footnote)")
        return 0
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
