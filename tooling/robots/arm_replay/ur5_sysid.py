"""UR5e arm physics sys-id against real ``Arururu12/UR5e_Gello_Cube_bin_v5`` trajectories (CMA-ES).

    # 1. Host: export 24 speed-stratified episodes (17 train / 7 held-out) from Hugging Face
    uv run python -m tooling.robots.arm_replay.ur5_sysid export --out tmp/sysid_ur5/episodes

    # 2. GPU container (one wave of popsize x train episodes, kept alive across generations)
    srun --jobid=<ALLOC> --overlap ./scripts/run_apptainer.sh python -u -m tooling.robots.arm_replay.ur5_sysid serve \\
        --dir /app/tmp/sysid_ur5/fit_arm12 --episodes-dir /app/tmp/sysid_ur5/episodes --popsize 24

    # 3. Host (pycma)
    uv run --with cma==4.0.0 python -m tooling.robots.arm_replay.ur5_sysid fit \\
        --dir tmp/sysid_ur5/fit_arm12 --stage arm12 --generations 50

    # 4. Host: emit a custom settings YAML from best.json (for evaluation before baking into ur5.yaml)
    uv run python -m tooling.robots.arm_replay.ur5_sysid settings \\
        --best tmp/sysid_ur5/fit_pd24/best.json --name UR5_fitted
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DEFAULT_REPO = "Arururu12/UR5e_Gello_Cube_bin_v5"
N_JOINTS = 6
JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
JOINT_GROUPS = {"ur5_shoulder": range(0, 3), "ur5_wrist": range(3, 6)}

#: Default command->state alignment offset (steps at dataset fps; 10 Hz -> 200 ms).
REAL_OFFSET = 2
VEL_WEIGHT = 0.5
WINDOW = 200
HELD_OUT = 7

#: (lower, upper, log_scale) per 6-joint parameter vector.
PARAMS = {
    "armature": (np.full(N_JOINTS, 0.01), np.ones(N_JOINTS), True),
    "viscous_friction": (np.zeros(N_JOINTS), np.full(N_JOINTS, 5.0), False),
    "stiffness": (np.full(N_JOINTS, 50.0), np.full(N_JOINTS, 5000.0), True),
    "damping": (np.full(N_JOINTS, 1.0), np.full(N_JOINTS, 400.0), True),
}
STAGES = {
    "arm12": ("armature", "viscous_friction"),
    "pd24": ("armature", "viscous_friction", "stiffness", "damping"),
}
BASELINE = {
    "armature": [0.249113, 0.437236, 0.316390, 0.314077, 0.272177, 0.130800],
    "viscous_friction": [0.0] * N_JOINTS,
    "stiffness": [300.0] * N_JOINTS,
    "damping": [30.0] * N_JOINTS,
}


# ---- parameter encoding --------------------------------------------------------------------------------------------

def encode(row: dict, stage: str, params=None) -> np.ndarray:
    """Parameter dict -> unit-box vector for ``stage``."""
    out = []
    spec = params or PARAMS
    for key in STAGES[stage]:
        lo, hi, log = spec[key]
        v = np.clip(np.asarray(row.get(key, BASELINE[key]), float), lo, hi)
        out.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if log else (v - lo) / (hi - lo))
    return np.concatenate(out)


def decode(u, stage: str, params=None) -> dict:
    """Unit-box vector -> parameter dict ({key: 6 floats})."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    spec = params or PARAMS
    row = {}
    for k, key in enumerate(STAGES[stage]):
        lo, hi, log = spec[key]
        x = u[N_JOINTS * k:N_JOINTS * (k + 1)]
        v = np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))) if log else lo + x * (hi - lo)
        row[key] = [float(round(a, 6)) for a in v]
    return row


# ---- trajectory helpers & objective --------------------------------------------------------------------------------

def free_end(cmd_gripper: np.ndarray, threshold: float = 0.5, min_steps: int = 20) -> int:
    """Index of the first gripper close (> ``threshold``), or full length if never closed."""
    g = np.asarray(cmd_gripper, float)
    closed = np.flatnonzero(g > threshold)
    return int(closed[0]) if closed.size and int(closed[0]) >= min_steps else len(g)


def episode_loss(sim: np.ndarray, real: np.ndarray, cmd_gripper: np.ndarray,
                 offset: int = REAL_OFFSET, window: int = WINDOW) -> dict:
    """Open-loop joint position + velocity error [deg] over the free-space window."""
    end = min(free_end(cmd_gripper), window, len(sim), len(real) - offset)
    if end < 5:
        raise ValueError(f"scored window too short ({end} steps)")
    s = np.asarray(sim[:end, :N_JOINTS], float)
    r = np.asarray(real[offset:offset + end, :N_JOINTS], float)
    dq_deg = np.degrees(np.abs(s - r))
    dv_deg = np.degrees(np.abs(np.diff(s, axis=0) - np.diff(r, axis=0)))
    per_joint = dq_deg.mean(axis=0)
    pos_mean = float(per_joint.mean())
    vel_mean = float(dv_deg.mean())
    return {
        "loss": pos_mean + VEL_WEIGHT * vel_mean,
        "pos_deg": pos_mean,
        "vel_deg": vel_mean,
        "worst_joint_deg": float(per_joint.max()),
        "per_joint_deg": [round(float(x), 4) for x in per_joint],
        "steps": int(end),
    }


def best_lag(sim: np.ndarray, real: np.ndarray, max_lag: int = 6) -> tuple[int, float]:
    """Return (lag, mean_abs_deg) minimizing ``|sim[t] - real[t + lag]|`` over ``0..max_lag``."""
    best = (0, float("inf"))
    for k in range(max_lag + 1):
        n = min(len(sim), len(real) - k)
        if n < 5:
            continue
        err = float(np.degrees(np.abs(sim[:n, :N_JOINTS] - real[k:k + n, :N_JOINTS])).mean())
        if err < best[1]:
            best = (k, err)
    return best


def load_episode(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ---- dataset export ------------------------------------------------------------------------------------------------

def export_episodes(out_dir: Path, repo: str = DEFAULT_REPO, count: int = 24, held_out: int = HELD_OUT) -> dict:
    """Download ``count`` speed-stratified episodes from ``repo`` into ``out_dir`` and write ``split.json``."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = json.loads(Path(hf_hub_download(repo, "meta/info.json", repo_type="dataset")).read_text())
    fps = float(info.get("fps", 10.0))
    parquets = sorted(f for f in api.list_repo_files(repo, repo_type="dataset")
                      if f.startswith("data/") and f.endswith(".parquet"))
    if not parquets:
        raise RuntimeError(f"no data/*.parquet files found in {repo}")

    # Sample evenly across the dataset so we cover varied cube positions & speeds.
    stride = max(1, len(parquets) // max(count, 1))
    picked = parquets[::stride][:count]
    records = []
    for idx, rel in enumerate(picked):
        local = hf_hub_download(repo, rel, repo_type="dataset")
        tbl = pq.read_table(local)
        act = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)
        st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
        ep_id = int(tbl["episode_index"][0].as_py()) if "episode_index" in tbl.column_names else idx
        f_end = free_end(act[:, 6])
        peak_vel = float(np.abs(np.diff(st[:f_end, :N_JOINTS], axis=0)).max() * fps) if f_end > 2 else 0.0
        name = f"ep_{ep_id:04d}.npz"
        np.savez(
            out_dir / name,
            obs_q=st[:, :N_JOINTS].astype(np.float32),
            cmd_q=act[:, :N_JOINTS].astype(np.float32),
            cmd_gripper=act[:, 6].astype(np.float32),
            fps=np.array(fps, dtype=np.float32),
            free_end=np.array(f_end, dtype=np.int32),
        )
        records.append({"file": name, "episode": ep_id, "steps": len(st), "free_end": f_end,
                        "peak_vel_rad_s": round(peak_vel, 4)})

    # Stratify train / held-out by peak joint velocity.
    ranked = sorted(records, key=lambda r: r["peak_vel_rad_s"])
    held_idx = set(np.linspace(1, len(ranked) - 2, min(held_out, max(1, len(ranked) - 2)), dtype=int).tolist())
    split = {
        "repo": repo,
        "fps": fps,
        "train": [r["file"] for i, r in enumerate(ranked) if i not in held_idx],
        "held_out": [r["file"] for i, r in enumerate(ranked) if i in held_idx],
        "episodes": records,
    }
    (out_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    return split


# ---- GPU serve & host CMA-ES fit -----------------------------------------------------------------------------------

def serve(work_dir: Path, episodes_dir: Path, popsize: int, preset_name: str = "physx",
          device: str = "cuda:0") -> None:
    """Container GPU worker: step ``popsize x n_train`` bare UR5e envs per CMA-ES generation."""
    import torch

    from realm.environments.planner import PlanRequest, build_plan
    from realm.robots.definition import load_definition
    from realm.sim.arrays import N
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset

    work_dir, episodes_dir = Path(work_dir), Path(episodes_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((episodes_dir / "split.json").read_text())
    eps = [load_episode(episodes_dir / name) for name in split["train"]]
    n_eps = len(eps)
    fps = float(split["fps"])
    horizon = max(min(int(e["free_end"]), WINDOW) for e in eps)
    total_envs = popsize * n_eps
    env_ids = list(range(total_envs))

    preset = resolve_preset(preset_name, device=device)
    substeps = max(1, round(1.0 / (fps * preset.physics_dt)))
    plan = build_plan(PlanRequest(
        task_cfg_path="REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml",
        perturbation="Default",
        num_envs=1,
        rng=np.random.default_rng(1234),
        robot="RH20T",
    ))
    defn = load_definition("ur5")
    robot_spec = plan.env_specs[0].robot

    with launch(preset, argparse.Namespace(viz="none", device=device, seed=1234), cameras=False):
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass

        from realm.robots.robot_cfg import build_articulation_cfg
        from realm.sim.launcher import make_simulation_context
        from realm.sim.scene_builder import close_scene

        sim = make_simulation_context(preset, num_envs=total_envs)

        @configclass
        class _UR5SceneCfg(InteractiveSceneCfg):
            robot = build_articulation_cfg(defn, robot_spec, preset, prim_path="{ENV_REGEX_NS}/Robot")

        scene = InteractiveScene(_UR5SceneCfg(num_envs=total_envs, env_spacing=2.5, replicate_physics=True))
        sim.reset()
        robot = scene["robot"]
        arm_ids = [robot.joint_names.index(j) for j in defn.arm_joints]
        built_friction = torch.as_tensor(N(robot.data.joint_friction_coeff)[:, arm_ids],
                                         dtype=torch.float32, device=device)
        base_q0 = torch.as_tensor(N(robot.data.default_joint_pos), dtype=torch.float32, device=device)
        print(f"[ur5_sysid] ready: {total_envs} envs, horizon={horizon}, substeps={substeps}", flush=True)
        gen = 0
        try:
            while True:
                if (work_dir / "STOP").exists():
                    break
                req_path = work_dir / f"req_{gen}.json"
                if not req_path.exists():
                    time.sleep(0.25)
                    continue
                candidates = json.loads(req_path.read_text())["candidates"]
                arm_arr = np.tile(BASELINE["armature"], (total_envs, 1))
                vf_arr = np.tile(BASELINE["viscous_friction"], (total_envs, 1))
                kp_arr = np.tile(BASELINE["stiffness"], (total_envs, 1))
                kd_arr = np.tile(BASELINE["damping"], (total_envs, 1))
                has_pd = any("stiffness" in r or "damping" in r for r in candidates)
                for c_idx, row in enumerate(candidates):
                    sl = slice(c_idx * n_eps, (c_idx + 1) * n_eps)
                    if "armature" in row:
                        arm_arr[sl] = row["armature"]
                    if "viscous_friction" in row:
                        vf_arr[sl] = row["viscous_friction"]
                    if "stiffness" in row:
                        kp_arr[sl] = row["stiffness"]
                    if "damping" in row:
                        kd_arr[sl] = row["damping"]
                robot.write_joint_armature_to_sim_index(
                    armature=torch.as_tensor(arm_arr, dtype=torch.float32, device=device),
                    joint_ids=arm_ids, env_ids=env_ids)
                robot.write_joint_friction_coefficient_to_sim_index(
                    joint_friction_coeff=built_friction,
                    joint_viscous_friction_coeff=torch.as_tensor(vf_arr, dtype=torch.float32, device=device),
                    joint_ids=arm_ids, env_ids=env_ids)
                if has_pd:
                    robot.write_joint_stiffness_to_sim_index(
                        stiffness=torch.as_tensor(kp_arr, dtype=torch.float32, device=device),
                        joint_ids=arm_ids, env_ids=env_ids)
                    robot.write_joint_damping_to_sim_index(
                        damping=torch.as_tensor(kd_arr, dtype=torch.float32, device=device),
                        joint_ids=arm_ids, env_ids=env_ids)

                q0 = base_q0.clone()
                v0 = torch.zeros_like(q0)
                for c_idx in range(popsize):
                    for e_idx, ep in enumerate(eps):
                        q0[c_idx * n_eps + e_idx, arm_ids] = torch.as_tensor(
                            ep["obs_q"][0], dtype=torch.float32, device=device)
                robot.write_joint_state_to_sim(q0, v0)
                sim.forward()

                traj = np.zeros((popsize, n_eps, horizon, N_JOINTS), dtype=np.float32)
                for t in range(horizon):
                    cmd = np.zeros((total_envs, N_JOINTS), dtype=np.float32)
                    for c_idx in range(popsize):
                        for e_idx, ep in enumerate(eps):
                            step_i = min(t, len(ep["cmd_q"]) - 1)
                            cmd[c_idx * n_eps + e_idx] = ep["cmd_q"][step_i]
                    robot.set_joint_position_target_index(
                        target=torch.as_tensor(cmd, dtype=torch.float32, device=device), joint_ids=arm_ids)
                    for _ in range(substeps):
                        scene.write_data_to_sim()
                        sim.step(render=False)
                        scene.update(preset.physics_dt)
                    q_now = N(robot.data.joint_pos)[:, arm_ids]
                    traj[:, :, t, :] = q_now.reshape(popsize, n_eps, N_JOINTS)

                out_tmp = work_dir / f"res_{gen}.tmp.npz"
                np.savez(out_tmp, joints=traj)
                out_tmp.replace(work_dir / f"res_{gen}.npz")
                gen += 1
        finally:
            close_scene(sim)


def fit(work_dir: Path, episodes_dir: Path, stage: str = "arm12", generations: int = 50,
        popsize: int = 24, sigma0: float = 0.25) -> dict:
    """Host CMA-ES loop talking to ``serve`` through ``req_<g>.json`` / ``res_<g>.npz``."""
    import cma

    work_dir, episodes_dir = Path(work_dir), Path(episodes_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((episodes_dir / "split.json").read_text())
    eps = [load_episode(episodes_dir / name) for name in split["train"]]

    x0 = encode(BASELINE, stage)
    es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, {"bounds": [0.0, 1.0], "popsize": popsize, "seed": 1234})
    best = {"loss": float("inf"), "params": None, "generation": -1}

    for g in range(generations):
        xs = es.ask()
        candidates = [decode(x, stage) for x in xs]
        tmp = work_dir / f"req_{g}.tmp.json"
        tmp.write_text(json.dumps({"generation": g, "candidates": candidates}))
        tmp.replace(work_dir / f"req_{g}.json")

        res_path = work_dir / f"res_{g}.npz"
        while not res_path.exists():
            time.sleep(0.25)
        joints = np.load(res_path)["joints"]

        losses = []
        for c_idx in range(len(candidates)):
            ep_losses = [episode_loss(joints[c_idx, e_idx], ep["obs_q"], ep["cmd_gripper"])["loss"]
                         for e_idx, ep in enumerate(eps)]
            losses.append(float(np.mean(ep_losses)))
        es.tell(xs, losses)

        min_i = int(np.argmin(losses))
        if losses[min_i] < best["loss"]:
            best = {"loss": losses[min_i], "params": candidates[min_i], "generation": g, "stage": stage}
            (work_dir / "best.json").write_text(json.dumps(best, indent=2) + "\n")
        with (work_dir / "generations.jsonl").open("a") as f:
            f.write(json.dumps({"gen": g, "best": float(losses[min_i]), "mean": float(np.mean(losses))}) + "\n")
        print(f"gen {g:3d}: best={losses[min_i]:.4f} mean={np.mean(losses):.4f} overall={best['loss']:.4f}")

    (work_dir / "STOP").write_text("done\n")
    return best


def write_settings_yaml(best_path: Path, name: str, out_dir: Path | None = None) -> Path:
    """Write a ``realm/config/robots/<name>.yaml`` settings file from ``best.json``."""
    import yaml

    best = json.loads(Path(best_path).read_text())
    params = best["params"]
    overrides = {}
    for group, idx in JOINT_GROUPS.items():
        overrides[group] = {
            key: {JOINT_NAMES[j]: vals[j] for j in idx}
            for key, vals in params.items()
        }
    doc = {
        "name": name,
        "definition": "ur5",
        "control": "joint",
        "actuator_overrides": overrides,
        "wrist_camera": True,
        "ee_height_offset": 0.0,
    }
    dest = (Path(out_dir) if out_dir else Path(__file__).resolve().parents[3] / "realm/config/robots") / f"{name}.yaml"
    dest.write_text(
        f"# Fitted UR5e arm dynamics ({best.get('stage')}, loss={best.get('loss'):.4f} on {DEFAULT_REPO}).\n"
        + yaml.safe_dump(doc, sort_keys=False)
    )
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="download and stratify UR5e episodes from Hugging Face")
    p_exp.add_argument("--out", required=True, type=Path)
    p_exp.add_argument("--repo", default=DEFAULT_REPO)
    p_exp.add_argument("--count", type=int, default=24)
    p_exp.add_argument("--held-out", type=int, default=HELD_OUT)

    p_srv = sub.add_parser("serve", help="GPU container rollout server for CMA-ES")
    p_srv.add_argument("--dir", required=True, type=Path)
    p_srv.add_argument("--episodes-dir", required=True, type=Path)
    p_srv.add_argument("--popsize", type=int, default=24)
    p_srv.add_argument("--preset", default="physx")
    p_srv.add_argument("--device", default="cuda:0")

    p_fit = sub.add_parser("fit", help="host CMA-ES optimizer loop")
    p_fit.add_argument("--dir", required=True, type=Path)
    p_fit.add_argument("--episodes-dir", required=True, type=Path)
    p_fit.add_argument("--stage", default="arm12", choices=tuple(STAGES))
    p_fit.add_argument("--generations", type=int, default=50)
    p_fit.add_argument("--popsize", type=int, default=24)

    p_set = sub.add_parser("settings", help="write realm/config/robots/<name>.yaml from best.json")
    p_set.add_argument("--best", required=True, type=Path)
    p_set.add_argument("--name", required=True)
    p_set.add_argument("--out-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "export":
        split = export_episodes(args.out, repo=args.repo, count=args.count, held_out=args.held_out)
        print(f"Exported {len(split['episodes'])} episodes ({len(split['train'])} train, "
              f"{len(split['held_out'])} held-out) at {split['fps']} Hz to {args.out}")
    elif args.cmd == "serve":
        serve(args.dir, args.episodes_dir, popsize=args.popsize, preset_name=args.preset, device=args.device)
    elif args.cmd == "fit":
        fit(args.dir, args.episodes_dir, stage=args.stage, generations=args.generations, popsize=args.popsize)
    elif args.cmd == "settings":
        dest = write_settings_yaml(args.best, args.name, out_dir=args.out_dir)
        print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
