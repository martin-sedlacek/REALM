"""DROID arm physics sys-id against real DROID 1.0.1 trajectories, controller gains frozen (CMA-ES).

    # host: the episode npz files and the train / held-out split
    uv run python -m tooling.robots.arm_replay.droid_replay export --out tmp/sysid/episodes \\
        --root /mnt/datasets/lerobot/droid_1.0.1
    uv run python -m tooling.robots.arm_replay.sysid split --episodes-dir tmp/sysid/episodes
    # GPU (one wave of popsize x train episodes, kept alive across generations)
    srun --jobid=<hold> --overlap ./scripts/run_apptainer.sh python -u -m tooling.robots.arm_replay.sysid serve \\
        --dir /app/tmp/sysid/fit_arm14 --episodes-dir /app/tmp/sysid/episodes --popsize 32
    # host (the pycma package, not a REALM dependency)
    uv run --with cma==4.0.0 python -m tooling.robots.arm_replay.sysid fit --dir tmp/sysid/fit_arm14 \\
        --stage arm14 --generations 60
    uv run python -m tooling.robots.arm_replay.sysid settings --best tmp/sysid/fit_full28/best.json --name DROID_sysid28

**Objective.** Every train episode's recorded ``action.joint_position`` rows go open loop through REALM's joint-mode
path (``droid_replay.BatchReplay``, bare scene, gripper commands as recorded: open over the scored window). Per
episode, over its free span (sim steps before the first gripper-close command, capped at ``--window``; the real robot
is in contact after it and the sim has no matching object), sim_t against real row t + ``REAL_OFFSET`` (2; a fixed
offset, not the best lag: matching the real arm's lag is the point):
``loss = mean_j w_j mean_t |dq| [deg] + 0.5 mean_j w_j mean_t |d(dq/dt)| [deg/step] + mean_t |dTCP| [cm]``,
w_j = 1, the TCP the panda_hand origin by the reference Panda's FK. The candidate's loss is the mean over episodes.

**Parameters** (``PARAMS``; the controller's KQ/KQD/KX/KXD/limits never change): ``arm14`` armature (log scale,
[0.01, 1], joint7 >= 0.03, the PhysX chatter floor) and viscous joint friction ([0, 5] N m s/rad) of joints 1-7;
``full28`` adds the static joint friction ([0, 1] N m, absolute) and the link mass scale ([0.8, 1.25], inertia
with it) of links 1-7. CMA-ES searches the unit box; a generation is one pass of the wave (env = candidate x
episode, per-env writes: ``droid_replay.ArmParams``).

**Protocol.** ``serve`` (container) builds the wave once, then answers ``req_<g>.json`` (one parameter row per
candidate) with ``res_<g>.npz`` (the (candidates, episodes, T, 7) joints) until ``STOP`` appears. ``fit`` (host) runs
the CMA loop over those files and logs ``generations.jsonl`` and ``best.json``. ``score`` (host) reads
``droid_replay replay`` npz directories into the per-joint / lag / TCP table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from tooling.robots.arm_replay.droid_replay import (
    REAL_OFFSET, aligned, best_lag, episode_list, free_end, hand, load_episode)

#: (name, size, lower, upper, log scale). Armature lower bound per joint: joint7's 0.03 is the PhysX chatter floor
#: (realm/robots/definitions/droid.yaml).
ARMATURE_LO = (0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.03)
PARAMS = {
    "armature": (np.array(ARMATURE_LO), np.ones(7), True),
    "viscous_friction": (np.zeros(7), np.full(7, 5.0), False),
    "friction": (np.zeros(7), np.ones(7), False),
    "link_mass_scale": (np.full(7, 0.8), np.full(7, 1.25), False),
}
STAGES = {"arm14": ("armature", "viscous_friction"),
          "full28": ("armature", "viscous_friction", "friction", "link_mass_scale")}
#: The pre-fit DROID values (`--robot DROID_v15pre`; droid.yaml before 1.5.0's fit) the arm14 search started from.
BASELINE = {"armature": [0.25, 0.50, 0.25, 0.50, 0.25, 0.15, 0.03], "viscous_friction": [0.0] * 7,
            "friction": [0.0] * 7, "link_mass_scale": [1.0] * 7}
VEL_WEIGHT = 0.5
WINDOW = 240
#: Held-out episodes per split (of the 23 in droid_episodes.yaml).
HELD_OUT = 7
JOINT_GROUPS = {"panda_shoulder": range(0, 4), "panda_forearm": range(4, 7)}


# ---- parameters ----------------------------------------------------------------------------------------------------

def encode(row: dict, stage: str, params=None) -> np.ndarray:
    "A parameter row -> the unit-box vector of ``stage`` (values clipped into the bounds)."
    out = []
    for key in STAGES[stage]:
        lo, hi, log = (params or PARAMS)[key]
        v = np.clip(np.asarray(row.get(key, BASELINE[key]), float), lo, hi)
        out.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if log else (v - lo) / (hi - lo))
    return np.concatenate(out)


def decode(u, stage: str, params=None) -> dict:
    "Unit-box vector -> a parameter row ({key: 7 floats}); out-of-box coordinates are clipped."
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    row = {}
    for k, key in enumerate(STAGES[stage]):
        lo, hi, log = (params or PARAMS)[key]
        x = u[7 * k:7 * k + 7]
        v = np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))) if log else lo + x * (hi - lo)
        row[key] = [float(round(a, 6)) for a in v]
    return row


# ---- objective -----------------------------------------------------------------------------------------------------

def window_end(cmd, window: int = WINDOW) -> int:
    return min(free_end(cmd), window)


def episode_loss(sim, real, cmd, window: int = WINDOW, chain=None) -> dict:
    "The objective's terms over one episode's scored window (sim_t vs real row t + REAL_OFFSET)."
    a, b = aligned(sim, real)
    stop = min(window_end(cmd, window), len(a))
    a, b = a[:stop], b[:stop]
    joint = np.degrees(np.abs(a - b).mean(0))
    vel = np.degrees(np.abs(np.diff(a, axis=0) - np.diff(b, axis=0)).mean(0)) if stop > 1 else np.zeros(7)
    tcp = 100 * np.linalg.norm(hand(a, chain) - hand(b, chain), axis=1).mean()
    loss = float(joint.mean() + VEL_WEIGHT * vel.mean() + tcp)
    return dict(loss=loss, joint=joint.tolist(), vel=vel.tolist(), tcp_cm=float(tcp), steps=int(stop))


def speed(e) -> float:
    "Mean |per-step joint motion| of the real arm [rad/step]."
    return float(np.abs(np.diff(np.asarray(e["meas"], float)[:, :7], axis=0)).mean())


def split(episodes: dict, held_out: int = HELD_OUT) -> dict:
    """Stratified by motion speed: episodes sorted by :func:`speed`, the held-out ones at evenly spaced ranks
    (round((i + 0.5) * n / held_out)), the rest train. Deterministic."""
    order = sorted(episodes, key=lambda ep: (speed(episodes[ep]), ep))
    n = len(order)
    picks = {order[min(n - 1, int(round((i + 0.5) * n / held_out - 0.5)))] for i in range(held_out)}
    return dict(train=[ep for ep in order if ep not in picks], held_out=[ep for ep in order if ep in picks],
                speed={str(ep): speed(episodes[ep]) for ep in order})


# ---- container: the wave server -------------------------------------------------------------------------------------

def serve(args) -> int:
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset_from_args

    from tooling.robots.arm_replay.droid_replay import BatchReplay

    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    plan = json.loads((d / "plan.json").read_text())
    episodes = [load_episode(args.episodes_dir, ep) for ep in plan["episodes"]]
    pop = int(plan["popsize"])
    slots = [(k, j) for k in range(pop) for j in range(len(episodes))]
    steps = max(window_end(e["cmd"], plan["window"]) for e in episodes) + REAL_OFFSET
    preset = resolve_preset_from_args(args)
    print(f"SYSID serve {len(episodes)} episodes x {pop} candidates = {len(slots)} envs, {steps} steps", flush=True)
    with launch(preset, args, cameras=False):
        t0 = time.time()
        batch = BatchReplay([episodes[j] for _, j in slots], preset, args.device, plan["task"], plan["seed"],
                            max_steps=steps)
        (d / "built.json").write_text(json.dumps(dict(built=batch.params.built_values(), envs=len(slots),
                                                      steps=steps, build_s=time.time() - t0)))
        print(f"SYSID built in {time.time() - t0:.0f} s: {batch.params.built_values()}", flush=True)
        try:
            g = 0
            while not (d / "STOP").exists():
                req = d / f"req_{g:04d}.json"
                if not req.exists():
                    time.sleep(0.5)
                    continue
                rows = json.loads(req.read_text())
                if len(rows) != pop:
                    raise ValueError(f"{req}: {len(rows)} rows for popsize {pop}")
                t = time.time()
                sim, gap = batch.run([rows[k] for k, _ in slots])
                sim = sim.reshape(pop, len(episodes), steps, 7)
                tmp = d / f".res_{g:04d}.npz"
                with open(tmp, "wb") as fh:
                    np.savez(fh, sim=sim, start_gap=gap.reshape(pop, len(episodes)))
                tmp.replace(d / f"res_{g:04d}.npz")
                print(f"SYSID gen {g} done in {time.time() - t:.1f} s", flush=True)
                g += 1
        finally:
            batch.close()
    print("SYSID_DONE 0", flush=True)
    sys.stdout.flush()
    os._exit(0)


# ---- container: stability of a robot setting ----------------------------------------------------------------------

#: ``stability``: a 10 s hold at the reset pose, then small joint steps (rad) held for the same time, one env each.
HOLD_STEPS = 150
STEP_SIZES = (0.005, 0.02)


def stability_cases(reset, sizes=STEP_SIZES) -> list:
    "(name, (T, 8) commands, reset) per env: the hold, then one +step per joint and size (the gripper open)."
    reset = np.asarray(reset, float)
    hold = np.c_[np.tile(reset, (HOLD_STEPS, 1)), np.zeros(HOLD_STEPS)]
    cases = [("hold", hold)]
    for size in sizes:
        for j in range(7):
            cmd = hold.copy()
            cmd[:, j] += size
            cases.append((f"step_j{j + 1}_{size:g}", cmd))
    return cases


def stability_summary(names, sim, qd, commands, reset) -> dict:
    "Per case: max drift from the reset (hold), steady |cmd - q| over the last second, joint7 velocity statistics."
    out = {}
    last = slice(-FPS_STEPS, None)
    for i, name in enumerate(names):
        q, v = sim[i], qd[i]
        target = commands[i][0, :7]
        sign = np.sign(v[HOLD_STEPS // 3:, 6])
        out[name] = dict(
            max_drift=float(np.abs(q - reset).max()) if name == "hold" else None,
            steady_error=np.abs(q[last] - target).mean(0).tolist(),
            j7_vel_rms_last5s=float(np.sqrt(np.mean(v[-5 * FPS_STEPS:, 6] ** 2))),
            j7_vel_sign_changes=int((np.diff(sign[sign != 0]) != 0).sum()),
            max_joint_speed=float(np.abs(v).max()))
    return out


FPS_STEPS = 15


def stability(args) -> int:
    "GPU: :func:`stability_cases` for ``--robot``, run ``--repeats`` times in one process (determinism)."
    from realm.robots.definition import load_definition
    from realm.sim.arrays import N
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset_from_args

    from tooling.robots.arm_replay.droid_replay import BatchReplay

    reset = np.asarray(load_definition("droid").reset_joint_pos, float)
    cases = stability_cases(reset, args.step_sizes)
    episodes = [dict(cmd=c, meas=np.c_[np.tile(reset, (len(c), 1)), np.zeros(len(c))]) for _, c in cases]
    preset = resolve_preset_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with launch(preset, args, cameras=False):
        batch = BatchReplay(episodes, preset, args.device, robot=args.robot)
        print(f"STABILITY {args.robot} built: {json.dumps(batch.params.built_values())}", flush=True)
        env, arm = batch.env, batch.env.handles.arm_joint_ids
        try:
            for repeat in range(args.repeats):
                env.reset()
                sim, qd = [], []
                for command in batch.commands:
                    obs = env.step(command).obs
                    sim.append(np.asarray(obs.joint_pos, float).copy())
                    qd.append(N(env.handles.robot.data.joint_vel)[:, arm].astype(float).copy())
                sim, qd = np.stack(sim, 1), np.stack(qd, 1)
                names = [n for n, _ in cases]
                summary = stability_summary(names, sim, qd, [c for _, c in cases], reset)
                np.savez(out / f"{args.robot}_r{repeat}.npz", sim=sim, qd=qd, names=np.asarray(names))
                (out / f"{args.robot}_r{repeat}.json").write_text(json.dumps(summary, indent=1))
                print(f"STABILITY {args.robot} repeat {repeat}: hold drift {summary['hold']['max_drift']:.2e} rad, "
                      f"j7 vel rms {summary['hold']['j7_vel_rms_last5s']:.2e}", flush=True)
        finally:
            batch.close()
    print("STABILITY_DONE 0", flush=True)
    sys.stdout.flush()
    os._exit(0)


# ---- host: the CMA loop --------------------------------------------------------------------------------------------

def _wait(path: Path, timeout: float, poll: float = 1.0):
    t = time.time()
    while not path.exists():
        if time.time() - t > timeout:
            raise TimeoutError(f"no {path} after {timeout:.0f} s: is the serve step alive?")
        time.sleep(poll)


def evaluate(d: Path, g: int, rows: list, episodes: list, window: int, chain, timeout: float) -> np.ndarray:
    "Write one request, wait for its result; (candidates, episodes) loss matrix and the term details."
    (d / f".req_{g:04d}.json").write_text(json.dumps(rows))
    (d / f".req_{g:04d}.json").replace(d / f"req_{g:04d}.json")
    _wait(d / f"res_{g:04d}.npz", timeout)
    sim = np.load(d / f"res_{g:04d}.npz")["sim"]
    detail = [[episode_loss(sim[k, j], e["meas"], e["cmd"], window, chain) for j, e in enumerate(episodes)]
              for k in range(len(rows))]
    return np.array([[x["loss"] for x in r] for r in detail]), detail


def fit(args) -> int:
    import cma

    from realm.robots.droid_control import panda_chain

    d = Path(args.dir)
    plan = json.loads((d / "plan.json").read_text())
    episodes = [load_episode(args.episodes_dir, ep) for ep in plan["episodes"]]
    chain = panda_chain()
    stage, pop = args.stage, int(plan["popsize"])
    start = dict(BASELINE)
    if args.warm:
        start.update(json.loads(Path(args.warm).read_text())["row"])
    params = dict(PARAMS)
    if args.friction_max is not None:   # a tighter static-friction bound (N m), e.g. against a stiction dead band
        params["friction"] = (np.zeros(7), np.full(7, float(args.friction_max)), False)
    x0 = np.clip(encode(start, stage, params), 0.02, 0.98)   # off the box faces (viscous / friction start at 0)
    es = cma.CMAEvolutionStrategy(x0, args.sigma0, dict(popsize=pop, bounds=[0.0, 1.0], seed=args.seed,
                                                       verbose=-9))
    log = (d / "generations.jsonl").open("a")
    best = dict(loss=np.inf)
    g = int(args.first_request)
    # Generation 0 of a fresh fit scores the start point itself in every slot (the reference for the curve).
    for gen in range(args.generations):
        t = time.time()
        xs = es.ask()
        rows = [decode(x, stage, params) for x in xs]
        if gen == 0 and not args.warm:
            rows[0] = {k: list(map(float, start[k])) for k in STAGES[stage]}
            xs[0] = encode(rows[0], stage, params)
        losses, detail = evaluate(d, g, rows, episodes, plan["window"], chain, args.timeout)
        per = losses.mean(1)
        es.tell(xs, per.tolist())
        k = int(np.argmin(per))
        if per[k] < best["loss"]:
            best = dict(loss=float(per[k]), row=rows[k], generation=gen, request=g, stage=stage,
                        per_episode=losses[k].tolist(), episodes=plan["episodes"],
                        joint=np.mean([x["joint"] for x in detail[k]], 0).tolist(),
                        tcp_cm=float(np.mean([x["tcp_cm"] for x in detail[k]])))
            (d / "best.json").write_text(json.dumps(best, indent=1))
        rec = dict(gen=gen, request=g, stage=stage, best=float(per[k]), median=float(np.median(per)),
                   best_so_far=best["loss"], sigma=float(es.sigma), seconds=time.time() - t, row=rows[k])
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"gen {gen:3d} best {per[k]:.4f} median {np.median(per):.4f} so far {best['loss']:.4f} "
              f"sigma {es.sigma:.3f} {time.time() - t:.0f} s", flush=True)
        g += 1
    print(json.dumps(best["row"]))
    return 0


# ---- host: tables and settings ------------------------------------------------------------------------------------

def score_dir(directory, episodes=None, window: int = WINDOW, chain=None) -> dict:
    """{episode: {row: stats}} of a ``droid_replay replay`` directory: the objective, per-joint aligned error over the
    free span and the whole episode [deg], best fixed extra lag [steps], TCP [cm]."""
    out = {}
    for path in sorted(Path(directory).glob("droid_ep*_*.npz")):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if episodes is not None and meta["episode"] not in episodes:
            continue
        sim, real, cmd = z["sim"], z["real"], z["cmd"]
        stop = free_end(cmd)
        a, b = aligned(sim, real)
        whole = np.degrees(np.abs(a - b).mean(0))
        tcp_whole = 100 * np.linalg.norm(hand(a, chain) - hand(b, chain), axis=1).mean()
        out.setdefault(meta["episode"], {})[meta.get("row") or 0] = dict(
            **episode_loss(sim, real, cmd, window, chain), free_joint=np.degrees(np.abs(a[:stop] - b[:stop]).mean(0)).tolist(),
            whole_joint=whole.tolist(), whole_worst=float(whole.max()), whole_tcp_cm=float(tcp_whole),
            lag=best_lag(sim, real, stop=stop), real_lag=_real_lag(real, cmd, stop))
    return out


def _real_lag(real, cmd, stop, max_lag: int = 10) -> int:
    "Steps from command row t to the real state row that best matches it (command-to-state lag of the real arm)."
    real, cmd = np.asarray(real, float)[:stop, :7], np.asarray(cmd, float)[:stop, :7]
    errs = [np.abs(real[k:] - cmd[:len(cmd) - k]).mean() for k in range(min(max_lag, len(real) - 2) + 1)]
    return int(np.argmin(errs))


def table(scores: dict, label: str, row: int = 0) -> list:
    "Markdown row of parameter row ``row``: medians over episodes of each joint's free-span error, worst joint, TCP, lag."
    eps = sorted(e for e in scores if row in scores[e])
    rows = [scores[e][row] for e in eps]
    joint = np.median([r["free_joint"] for r in rows], 0)
    return [f"| {label} | " + " | ".join(f"{v:.2f}" for v in joint)
            + f" | {np.median([max(r['free_joint']) for r in rows]):.2f} | {np.median([r['tcp_cm'] for r in rows]):.2f}"
            + f" | {np.median([r['whole_worst'] for r in rows]):.2f} | {np.median([r['whole_tcp_cm'] for r in rows]):.2f}"
            + f" | {np.median([r['lag'] for r in rows]):.0f} | {np.median([r['loss'] for r in rows]):.3f} | {len(rows)} |"]


TABLE_HEAD = ["| run | j1 | j2 | j3 | j4 | j5 | j6 | j7 | worst (free) | TCP cm (free) | worst (whole) | TCP cm (whole) "
              "| extra lag | loss | n |", "|" + "---|" * 15]


def settings_yaml(row: dict, note: str, name: str = "DROID_sysid28") -> str:
    """``realm/config/robots/<name>.yaml`` text for a fitted parameter row (an opt-in ``--robot``; the default DROID's
    arm is realm/robots/definitions/droid.yaml, the arm14 fit since 1.5.0)."""
    names = [f"panda_joint{i}" for i in range(1, 8)]
    lines = [
        f"# Robot settings for `--robot {name}`: DROID joint-position control with the arm's passive dynamics",
        "# fitted to real DROID 1.0.1 trajectories (tooling/robots/arm_replay/sysid.py). Opt-in. The controller",
        "# (realm/robots/droid_control.py KQ / KQD / KX / KXD / EFFORT_LIMIT) is not part of the fit.",
        "#",
    ] + [f"# {line}" for line in note.splitlines()] + [
        f"name: {name}", "definition: droid", "control: joint", "actuator_overrides:"]
    for group, idx in JOINT_GROUPS.items():
        lines.append(f"  {group}:")
        for key in ("armature", "viscous_friction", "friction"):
            if key in row:
                body = ", ".join(f"{names[i]}: {row[key][i]:.6g}" for i in idx)
                lines.append(f"    {key}: {{{body}}}")
    if "link_mass_scale" in row:
        body = ", ".join(f"panda_link{i + 1}: {v:.6g}" for i, v in enumerate(row["link_mass_scale"]))
        lines.append(f"link_mass_scale: {{{body}}}")
    lines += ["wrist_camera: true", "ee_height_offset: 0.0", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="host: the speed-stratified train / held-out split")
    s.add_argument("--episodes-dir", type=Path, required=True)
    s.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("plan", help="host: write <dir>/plan.json for serve and fit")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--popsize", type=int, default=32)
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--task", default="put_green_block_into_bowl")
    p.add_argument("--seed", type=int, default=1234)
    v = sub.add_parser("serve", help="GPU: the wave server")
    v.add_argument("--dir", type=Path, required=True)
    v.add_argument("--episodes-dir", type=Path, required=True)
    f = sub.add_parser("fit", help="host: the CMA loop (needs the cma package)")
    f.add_argument("--dir", type=Path, required=True)
    f.add_argument("--episodes-dir", type=Path, required=True)
    f.add_argument("--stage", choices=sorted(STAGES), required=True)
    f.add_argument("--generations", type=int, default=60)
    f.add_argument("--sigma0", type=float, default=0.25)
    f.add_argument("--seed", type=int, default=1)
    f.add_argument("--warm", type=Path, default=None, help="best.json of an earlier stage to start from")
    f.add_argument("--first-request", type=int, default=0, help="the serve step's next request number")
    f.add_argument("--timeout", type=float, default=1800.0)
    f.add_argument("--friction-max", type=float, default=None, help="static friction upper bound [N m] (default 1)")
    c = sub.add_parser("score", help="host: table of droid_replay replay directories")
    c.add_argument("dirs", nargs="+", type=Path)
    c.add_argument("--split", type=Path, default=None)
    c.add_argument("--set", choices=("train", "held_out", "all"), default="held_out")
    b = sub.add_parser("stability", help="GPU: hold drift, small-step steady error, joint7 chatter, determinism")
    b.add_argument("--robot", default="DROID")
    b.add_argument("--repeats", type=int, default=2)
    b.add_argument("--step-sizes", type=float, nargs="+", default=list(STEP_SIZES), help="joint steps [rad]")
    b.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("settings", help="host: print a robot settings yaml for a best.json")
    w.add_argument("--name", default="DROID_sysid28")
    w.add_argument("--best", type=Path, required=True)
    w.add_argument("--note", default="")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["serve"], ["stability"]):
        from tooling.common import add_launcher_args, add_preset_args

        for parser_ in (v, b):
            add_launcher_args(parser_)
            if "--sim_preset" not in parser_._option_string_actions:
                add_preset_args(parser_)
    args = parser.parse_args(argv)
    if args.cmd == "split":
        eps = {ep: load_episode(args.episodes_dir, ep) for ep in episode_list()}
        result = split(eps)
        text = json.dumps(result, indent=1)
        if args.out:
            args.out.write_text(text + "\n")
        print(text)
        return 0
    if args.cmd == "plan":
        sp = json.loads(args.split.read_text())
        args.dir.mkdir(parents=True, exist_ok=True)
        (args.dir / "plan.json").write_text(json.dumps(dict(
            episodes=sp["train"], held_out=sp["held_out"], popsize=args.popsize, window=args.window, task=args.task,
            seed=args.seed), indent=1))
        return 0
    if args.cmd == "serve":
        return serve(args)
    if args.cmd == "stability":
        return stability(args)
    if args.cmd == "fit":
        return fit(args)
    if args.cmd == "score":
        from realm.robots.droid_control import panda_chain

        chain = panda_chain()
        keep = None
        if args.split and args.set != "all":
            keep = set(json.loads(args.split.read_text())[args.set])
        print("\n".join(TABLE_HEAD))
        for directory in args.dirs:
            scores = score_dir(directory, keep, chain=chain)
            for row in sorted({r for e in scores.values() for r in e}):
                print("\n".join(table(scores, f"{directory} p{row}", row)))
        return 0
    if args.cmd == "settings":
        best = json.loads(args.best.read_text())
        print(settings_yaml(best["row"], args.note, args.name), end="")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
