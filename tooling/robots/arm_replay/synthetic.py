"""R3.1 control response for DROID: synthetic episodes in ``droid_replay``'s npz format, and their analysis (host).

    uv run python -m tooling.robots.arm_replay.synthetic write --out tmp/r31/episodes          # host
    ./scripts/run_apptainer.sh python -u -m tooling.robots.arm_replay.droid_replay replay \\
        --episodes-dir /logs/r31/episodes --episode 900001 --control joint --sim_preset physx --out /logs/r31/runs
    uv run python -m tooling.robots.arm_replay.synthetic analyze --episodes tmp/r31/episodes --runs tmp/r31/runs

``write`` makes the episodes of :data:`EPISODES` as ``droid_ep<id>.npz`` with the keys ``droid_replay`` reads
(``cmd`` joint + closure, ``meas`` = the commanded ideal with row 0 the reset pose, ``cart_cmd`` / ``cart_meas`` the
reference Panda's flange pose in the base frame, xyz + extrinsic xyz Euler, ``cart_vel`` the per-step pose change
over ``EE_DELTA_LIMITS`` clipped to [-1, 1]). The flange pose is ``panda_chain``'s link 7 frame moved 0.107 m along
its z, which reproduces DROID 1.0.1's ``observation.state.cartesian_position`` from its joints (0 mm / 0 deg on
episode 0; ``tests/test_r31_synthetic.py`` pins the construction). So one episode drives all three control modes
along the same path. ``analyze`` reads each replay (``droid_ep<id>_<preset>_<control>.npz``) against its episode:

* 900001 step: per joint a +0.1 rad step held 2 s and back: rise (90 %), overshoot, settling into 2 %, steady error
  (``controller_response.step_metrics``), in the commanded space (joints; EE modes: the flange position).
* 900002 chirp: per joint 0.05 rad, 0.1 to 3 Hz over 10 s: tracking error and amplitude ratio per frequency band.
* 900003 gravity hold: a forward-loaded pose (joint 2 at +0.6 rad, joint 4 at -1.4 rad: the flange 0.70 m out,
  0.34 m above the base), held 10 s: drift (max |q - q_end of the ramp|).
* 900004 joint limits: per joint a ramp to 0.1 rad past the reference limit and back: the largest excursion past
  the limit and whether the joint returns (no runaway).
* 900005 unreachable EE target: the flange commanded 1.2 m out along base x for 5 s: largest joint speed, finite
  state, how far the flange moved and whether it returns (the command saturates as documented, no runaway).
* 900006 gripper: close / open three times in free space (R3.3): 90 % close / open times.
* 900007 / 900008: 900005 with the start pose held 20 s, or reached through a pose above the stuck one
  (:data:`UNREACHABLE`): whether the arm ever recovers (A-R38 b; the host solver does not, tests/test_droid_ik.py).

Everything is reported; the verdict line (``R31 ...``) only gates on finite state, each step reaching half its
amplitude, no joint more than ``LIMIT_OVERRUN_RAD`` past its limit, and a return from every ramp / unreachable
command (``RETURN_TOL``).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

FPS = 15
#: The synthetic episode ids (outside the DROID 1.0.1 range) and what each one drives.
EPISODES = {900001: "step", 900002: "chirp", 900003: "gravity_hold", 900004: "joint_limits",
            900005: "unreachable_ee", 900006: "gripper", 900007: "unreachable_ee_long", 900008: "unreachable_ee_via"}
#: The unreachable-target variants (A-R38 b): (seconds out, [(segment, seconds, flange position or None = start)]).
#: ``via`` passes through a reachable pose above the stuck one (0.62, 0, 0.87 m: joint 4 moves 0.07 rad away from its
#: keep-out on the host solver) before the start pose; ``long`` holds the start-pose command for 20 s.
UNREACHABLE = {"unreachable_ee": (5.0, [("back", 3.0, None)]),
               "unreachable_ee_long": (5.0, [("back", 20.0, None)]),
               "unreachable_ee_via": (5.0, [("via", 3.0, (0.62, 0.0, 0.87)), ("back", 10.0, None)])}
#: Reset pose: the flange about 0.45 m in front of and 0.35 m above the base, clear of a twin's table.
Q0 = np.array([0.0, -0.4, 0.0, -2.2, 0.0, 1.85, 0.785])
FLANGE_M = 0.107
STEP_RAD, CHIRP_RAD, CHIRP_HZ, CHIRP_S = 0.1, 0.05, (0.1, 3.0), 10.0
CHIRP_JOINTS = (0, 3, 5)
LIMIT_PAST_RAD, UNREACHABLE_M = 0.1, 1.2
LOADED_J2_J4 = (0.6, -1.4)
#: A step that moves the flange less than this [m] is read as a rotation (the joint 7 roll).
MIN_STEP_M = 1e-3
LIMIT_OVERRUN_RAD, RETURN_TOL = 0.05, 0.02


def joint_limits() -> np.ndarray:
    "(7, 2) reference Panda joint ranges [rad] from ``realm/robots/robot_ik/franka/panda.xml``."
    from realm.robots import droid_control

    root = ET.parse(Path(droid_control.__file__).parent / droid_control.PANDA_XML).getroot()
    ranges = {j.get("name"): [float(v) for v in j.get("range").split()] for j in root.iter("joint") if j.get("range")}
    return np.array([ranges[f"panda_joint{i}"] for i in range(1, 8)])


def flange_pose(q, chain=None) -> np.ndarray:
    "(T, 6) flange pose in the base frame (xyz, extrinsic xyz Euler) of joint rows ``q`` (T, 7)."
    from scipy.spatial.transform import Rotation

    from realm.robots.droid_control import panda_chain

    chain = chain or panda_chain()
    out = []
    for row in np.atleast_2d(np.asarray(q, float)):
        rot, pos = np.eye(3), np.zeros(3)
        for i in range(7):
            pos = pos + rot @ chain["offset"][i]
            rot = rot @ chain["rotation"][i] @ Rotation.from_euler("z", row[i]).as_matrix()
        out.append(np.r_[pos + rot @ [0.0, 0.0, FLANGE_M], Rotation.from_matrix(rot).as_euler("xyz")])
    return np.asarray(out)


def pose_velocity(cart) -> tuple:
    """(T, 6) normalised ``cart_vel`` whose per-step delta (base frame, left composition) moves ``cart`` row to row,
    clipped to [-1, 1], and the share of rows that the clip changed."""
    from scipy.spatial.transform import Rotation

    from tooling.robots.arm_replay.droid_replay import EE_DELTA_LIMITS

    delta = np.zeros_like(cart)
    delta[1:, :3] = np.diff(cart[:, :3], axis=0)
    rots = Rotation.from_euler("xyz", cart[:, 3:])
    delta[1:, 3:] = (rots[1:] * rots[:-1].inv()).as_euler("xyz")
    # the command at step t moves the state of step t to the pose of step t + 1
    vel = np.r_[delta[1:], np.zeros((1, 6))] / EE_DELTA_LIMITS
    clipped = np.clip(vel, -1.0, 1.0)
    return clipped, float(np.any(clipped != vel, axis=1).mean())


def _hold(q, seconds):
    return np.repeat(np.asarray(q, float)[None], max(1, round(seconds * FPS)), axis=0)


def _ramp(a, b, seconds):
    n = max(1, round(seconds * FPS))
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * (np.arange(1, n + 1) / n)[:, None]


def joint_path(kind: str) -> tuple:
    "(T, 7) joint commands, (T,) closure command and the segment table [(label, start, end)] of one episode kind."
    segments, parts, t = [], [_hold(Q0, 1.0)], round(1.0 * FPS)

    def add(label, rows):
        nonlocal t
        parts.append(rows)
        segments.append((label, t, t + len(rows)))
        t += len(rows)

    gripper = None
    if kind == "step":
        for j in range(7):
            target = Q0.copy()
            target[j] += STEP_RAD
            add(f"j{j + 1}_up", _hold(target, 2.0))
            add(f"j{j + 1}_down", _hold(Q0, 2.0))
    elif kind == "chirp":
        n = round(CHIRP_S * FPS)
        time = np.arange(n) / FPS
        f0, f1 = CHIRP_HZ
        phase = 2 * math.pi * (f0 * time + (f1 - f0) * time ** 2 / (2 * CHIRP_S))
        for j in CHIRP_JOINTS:
            rows = np.repeat(Q0[None], n, axis=0)
            rows[:, j] += CHIRP_RAD * np.sin(phase)
            add(f"j{j + 1}_chirp", rows)
            add(f"j{j + 1}_rest", _hold(Q0, 1.0))
    elif kind == "gravity_hold":
        loaded = Q0.copy()
        loaded[1], loaded[3] = LOADED_J2_J4
        add("ramp", _ramp(Q0, loaded, 2.0))
        add("hold", _hold(loaded, 10.0))
    elif kind == "joint_limits":
        limits = joint_limits()
        for j in range(7):
            # the limit on the side that lifts the hand or keeps it clear of the table: lower for joint 2 (leans
            # back), upper for the others
            side = 0 if j == 1 else 1
            past = Q0.copy()
            past[j] = limits[j, side] + (LIMIT_PAST_RAD if side else -LIMIT_PAST_RAD)
            add(f"j{j + 1}_out", _ramp(Q0, past, 3.0))
            add(f"j{j + 1}_held", _hold(past, 1.0))
            add(f"j{j + 1}_back", _ramp(past, Q0, 2.0))
            add(f"j{j + 1}_rest", _hold(Q0, 1.0))
    elif kind == "gripper":
        add("hold", _hold(Q0, 13.0))
    elif kind in UNREACHABLE:
        out_s, later = UNREACHABLE[kind]
        add("hold", _hold(Q0, out_s + sum(seconds for _, seconds, _ in later)))
    else:
        raise ValueError(f"unknown episode kind {kind!r}")
    q = np.concatenate(parts)
    gripper = np.zeros(len(q))
    if kind == "gripper":
        start = segments[0][1]
        for k in range(3):
            gripper[start + k * 60:start + k * 60 + 30] = 1.0
        segments = [("hold", start, len(q))] + [(f"close_{k}", start + k * 60, start + k * 60 + 30) for k in range(3)]
    return q, gripper, segments


def episode(kind: str) -> dict:
    "One synthetic episode's arrays in ``droid_replay``'s npz layout."
    q, gripper, segments = joint_path(kind)
    cart = flange_pose(q)
    if kind in UNREACHABLE:
        out_s, later = UNREACHABLE[kind]
        t = segments[0][1]
        n_out = round(out_s * FPS)
        cart[t:t + n_out, 0] += UNREACHABLE_M
        segments = [("out", t, t + n_out)]
        t += n_out
        for label, seconds, position in later:
            n = round(seconds * FPS)
            if position is not None:
                cart[t:t + n, :3] = position
            segments.append((label, t, t + n))
            t += n
    vel, clipped = pose_velocity(cart)
    cmd = np.c_[q, gripper]
    return dict(cmd=cmd, meas=cmd.copy(), cart_cmd=cart, cart_meas=cart.copy(), cart_vel=vel,
                task=np.asarray(f"synthetic {kind}"), episode_kind=np.asarray(kind),
                segments=np.asarray(json.dumps(segments)), cart_vel_clipped=np.asarray(clipped))


def write(out) -> list:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, kind in EPISODES.items():
        path = out / f"droid_ep{number:06d}.npz"
        np.savez_compressed(path, episode=np.asarray(number), **episode(kind))
        paths.append(path)
    return paths


def base_frame_ee(run) -> np.ndarray:
    "(T, 3) flange position in the robot base frame from a replay npz's ``ee_env`` and root pose."
    from scipy.spatial.transform import Rotation

    root = Rotation.from_quat(np.asarray(run["root_quat"], float))
    return root.inv().apply(np.asarray(run["ee_env"], float)[:, :3] - np.asarray(run["root_pos_env"], float))


def rotation_progress(run, ep, a, b) -> tuple:
    """(angle along the commanded rotation per step of ``a:b``, start 0, target angle) of the flange in the base
    frame: the rotation vector of R(t) R(a - 1)^-1 projected on the commanded one's axis."""
    from scipy.spatial.transform import Rotation

    root = Rotation.from_quat(np.asarray(run["root_quat"], float))
    sim = root.inv() * Rotation.from_quat(np.asarray(run["ee_env"], float)[:, 3:7])
    ref = Rotation.from_euler("xyz", np.asarray(ep["cart_cmd"], float)[:, 3:])
    wanted = (ref[a] * ref[a - 1].inv()).as_rotvec()
    axis = wanted / max(np.linalg.norm(wanted), 1e-12)
    got = (sim[a:b] * ref[a - 1].inv()).as_rotvec() @ axis
    return got, 0.0, float(np.linalg.norm(wanted))


def analyze_run(kind, ep, run, control) -> dict:
    "One replay against its episode: the metrics of the kind and the gating problems."
    from tooling.robots.controller_response import step_metrics

    segments = json.loads(str(ep["segments"]))
    sim_q = np.asarray(run["sim"], float)[:, :7]
    problems = []
    if not np.isfinite(run["sim"]).all() or not np.isfinite(run["ee_env"]).all():
        problems.append("non-finite state")
    ee = base_frame_ee(run)
    ref_ee = np.asarray(ep["cart_cmd"], float)[:, :3]
    out = dict(kind=kind, control=control)
    if kind == "step":
        rows = []
        for label, a, b in segments:
            if not label.endswith("_up"):
                continue
            j = int(label[1]) - 1
            if control == "joint":
                m = step_metrics(sim_q[a:b, j], float(ep["cmd"][a - 1, j]), float(ep["cmd"][a, j]), FPS)
            else:
                move = ref_ee[a] - ref_ee[a - 1]
                if np.linalg.norm(move) >= MIN_STEP_M:
                    axis = move / np.linalg.norm(move)
                    m = step_metrics(ee[a:b] @ axis, float(ref_ee[a - 1] @ axis), float(ref_ee[a] @ axis), FPS)
                else:   # a wrist roll: the step is a rotation of the flange about its own axis
                    m = step_metrics(*rotation_progress(run, ep, a, b), FPS)
            m["joint"] = j + 1
            rows.append(m)
            if not m["reached"] >= 0.5:
                problems.append(f"{label}: reached {m['reached']:.2f} of the step")
        out["steps"] = rows
    elif kind == "chirp":
        bands = []
        for label, a, b in segments:
            if not label.endswith("_chirp"):
                continue
            j = int(label[1]) - 1
            cmd = np.asarray(ep["cmd"], float)[a:b, j] - Q0[j]
            got = sim_q[a:b, j] - Q0[j]
            for k, (lo, hi) in enumerate(((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1))):
                s = slice(round(lo * len(cmd)), round(hi * len(cmd)))
                bands.append(dict(joint=j + 1, band=k, amplitude_ratio=float(np.std(got[s]) / max(np.std(cmd[s]), 1e-9)),
                                  error_rad=float(np.abs(got[s] - cmd[s]).mean())))
        out["chirp"] = bands
    elif kind == "gravity_hold":
        (_, a, b), = [s for s in segments if s[0] == "hold"]
        out["drift_rad"] = float(np.abs(sim_q[a:b] - sim_q[a]).max())
        out["error_rad"] = float(np.abs(sim_q[a:b] - np.asarray(ep["cmd"], float)[a:b, :7]).max())
    elif kind == "joint_limits":
        limits = joint_limits()
        rows = []
        for label, a, b in segments:
            if not label.endswith("_held"):
                continue
            j = int(label[1]) - 1
            side = 0 if j == 1 else 1
            past = (sim_q[a:b, j] - limits[j, 1]) if side else (limits[j, 0] - sim_q[a:b, j])
            (_, _, back_end), = [s for s in segments if s[0] == f"j{j + 1}_rest"]
            returned = abs(float(sim_q[back_end - 1, j]) - Q0[j])
            rows.append(dict(joint=j + 1, past_limit_rad=float(past.max()), returned_error_rad=returned))
            if past.max() > LIMIT_OVERRUN_RAD:
                problems.append(f"joint {j + 1} {past.max():.3f} rad past its limit")
            if returned > RETURN_TOL:
                problems.append(f"joint {j + 1} did not return ({returned:.3f} rad)")
        out["limits"] = rows
    elif kind in UNREACHABLE:
        (_, a, b), *later = segments
        d = later[-1][2]
        speed = np.abs(np.diff(sim_q, axis=0)).max() * FPS
        out.update(max_joint_speed_rad_s=float(speed), moved_m=float(np.linalg.norm(ee[a:b] - ee[a - 1], axis=1).max()),
                   returned_m=float(np.linalg.norm(ee[d - 1] - ref_ee[d - 1])),
                   segment_end_error_m={label: float(np.linalg.norm(ee[e - 1] - ref_ee[e - 1])) for label, _, e in later})
        if control != "joint" and out["returned_m"] > RETURN_TOL * 5:
            problems.append(f"flange did not return ({out['returned_m']:.3f} m)")
    elif kind == "gripper":
        grip = np.asarray(run["sim"], float)[:, 7]
        times = []
        for label, a, b in segments:
            if label.startswith("close_"):
                close = np.flatnonzero(grip[a:b] >= 0.9 * grip[a:b].max())
                reopen = np.flatnonzero(grip[b:b + 30] <= 0.1 * grip[a:b].max())
                times.append(dict(close_steps=int(close[0]) + 1 if len(close) else None,
                                  open_steps=int(reopen[0]) + 1 if len(reopen) else None,
                                  closed_value=float(grip[a:b].max())))
        out["gripper"] = times
    out["problems"] = problems
    return out


def analyze(episodes_dir, runs_dir) -> list:
    results = []
    for path in sorted(Path(runs_dir).glob("droid_ep9000*_*.npz")):
        run = np.load(path, allow_pickle=False)
        meta = json.loads(str(run["meta"]))
        ep = np.load(Path(episodes_dir) / f"droid_ep{int(meta['episode']):06d}.npz", allow_pickle=False)
        result = analyze_run(str(ep["episode_kind"]), ep, run, meta["control"])
        result.update(episode=int(meta["episode"]), preset=meta["preset"])
        results.append(result)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--episodes", type=Path, required=True)
    a.add_argument("--runs", type=Path, required=True)
    a.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "write":
        for path in write(args.out):
            print(path)
        return 0
    results = analyze(args.episodes, args.runs)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    failed = 0
    for r in results:
        failed += bool(r["problems"])
        print(f"R31 {r['episode']} {r['kind']} {r['preset']} {r['control']}: "
              + ("ok" if not r["problems"] else "; ".join(r["problems"])))
    print(f"R31 {'PASSED' if not failed and results else 'FAILED'} -- {len(results)} runs, {failed} with problems")
    return 0 if results and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
