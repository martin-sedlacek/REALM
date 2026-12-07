"""R3.2 sim-vs-real alignment of the DROID replays: the log's index convention, the real arm's delay, joint / EE error
and motion gain (host; reads ``droid_replay replay`` npz).

    uv run python -m tooling.robots.arm_replay.alignment summary logs/r32/runs/current        # replay npz directory
    python -m tooling.robots.arm_replay.alignment timing <droid raw>/<lab>/success/<date>/<time>/trajectory.h5 ...

**Index convention** (``timing``, on DROID 1.0.1 raw ``trajectory.h5``: ``observation/timestamp/control`` and
``.../robot_state``). Row t's joint state is read at the start of its control period; row t's command is sent
(``control_start``) about 63 ms later, about 7 ms before row t + 1's state is read; the period is 70-72 ms. The
absolute targets (``action.joint_position`` / ``cartesian_position``) are composed on a state read at send time
(``action/robot_state``), which equals row t + 1's observation. The LeRobot conversion keeps no such field: its
``timestamp`` is ``frame_index / 15``. A replay's sim state after step t is one control period after command t, so
its real counterpart is row t + 2 (:data:`droid_replay.REAL_OFFSET`): two rows of index convention, one from each log.
Whatever lag remains on top (:func:`droid_replay.best_lag`) is the real arm's delay.

**Statistics** per episode, on the 7 arm joints: ``joint`` the mean over joints and steps of |sim - real| (deg),
``worst`` the largest per-joint mean (deg), ``ee`` the mean over steps of the panda_hand distance (mm, the reference
Panda's FK on both sides; panda_hand = link7 + 0.107 m z, :data:`inertial_compare.FLANGE`). Three index pairings:
``same`` sim_t vs real_t (the 2026-11-05 statistic of the "EE < 1 cm / joint < 1 deg" bar), ``aligned`` sim_t vs real
row t + 2, ``lag`` aligned plus the episode's best fixed delay. ``free`` limits each to the steps before the first
gripper-close command (the replay has no objects). ``gain``: per joint, the least-squares slope of the measured
per-step motion on the commanded per-step motion at the best command-to-state lag, median over joints (real and sim
separately: how much of each commanded step the arm covers).
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

from tooling.robots.arm_replay.droid_replay import REAL_OFFSET, aligned, best_lag

PAIRINGS = ("same", "aligned", "lag")
#: Command-to-state lag searched by :func:`motion_gain` (steps).
GAIN_MAX_LAG = 10


def hand(q, chain=None) -> np.ndarray:
    "(n, 3) panda_hand origin in the robot base frame for arm joints ``q`` (n, >= 7), the reference Panda's FK."
    from realm.robots.droid_control import panda_chain

    from tooling.robots.inertial_compare import FLANGE, forward

    rotation, origin = forward(np.asarray(q, float)[:, :7], panda_chain() if chain is None else chain)
    return origin[:, -1] + rotation[:, -1] @ FLANGE


def free_end(cmd) -> int:
    "Steps before the first gripper-close command (closure-valued: > 0.5 closes); all steps when it never closes."
    closed = np.nonzero(np.asarray(cmd, float)[:, 7] > 0.5)[0]
    return int(closed[0]) if len(closed) else len(cmd)


def errors(sim, real, lag=0, offset=REAL_OFFSET, stop=None, chain=None) -> dict:
    "joint / worst (deg) and ee (mm) of sim_t against real_{t + offset + lag} over sim steps [0, ``stop``)."
    a, b = aligned(sim, real, lag, offset)
    a, b = a[:stop], b[:stop]
    per_joint = np.degrees(np.abs(a - b).mean(0))
    ee = 1000 * np.linalg.norm(hand(a, chain) - hand(b, chain), axis=1).mean()
    return dict(joint=float(per_joint.mean()), worst=float(per_joint.max()), ee=float(ee), steps=len(a))


def fractional_lag(sim, real, offset=REAL_OFFSET, max_lag=5, step=0.05, stop=None) -> float:
    """Real-arm delay in steps (sub-step, linear interpolation of the real rows) on top of ``offset`` that minimises
    the mean joint error over sim steps [0, ``stop``)."""
    sim, real = np.asarray(sim, float)[:, :7], np.asarray(real, float)[:, :7]
    rows = np.arange(len(real))
    best, arg = np.inf, 0.0
    for d in np.arange(0.0, max_lag + 1e-9, step):
        t = np.arange(len(sim))[:stop] + offset + d
        t = t[t <= len(real) - 1]
        if len(t) < 2:
            break
        r = np.stack([np.interp(t, rows, real[:, j]) for j in range(7)], 1)
        e = np.abs(sim[:len(t)] - r).mean()
        if e < best:
            best, arg = e, float(d)
    return arg


def motion_gain(cmd, meas, max_lag=GAIN_MAX_LAG) -> float:
    """Median over joints of the slope of ``meas``'s per-step motion on ``cmd``'s at each joint's best command-to-state
    lag (RMS fit, 0..``max_lag``): 1 covers each commanded step, below 1 covers less. NaN without commanded motion."""
    cmd, meas = np.asarray(cmd, float)[:, :7], np.asarray(meas, float)[:, :7]
    n = min(len(cmd), len(meas))
    gains = []
    for j in range(7):
        c, m = cmd[:n, j], meas[:n, j]
        k = int(np.argmin([np.sqrt(np.mean((m[k:] - c[:n - k]) ** 2)) for k in range(min(max_lag, n - 2) + 1)]))
        dc, dm = np.diff(c[:n - k]), np.diff(m[k:])
        if np.dot(dc, dc) > 1e-8:
            gains.append(np.dot(dc, dm) / np.dot(dc, dc))
    return float(np.median(gains)) if gains else float("nan")


def episode(sim, real, cmd, max_lag=5, chain=None) -> dict:
    "Every statistic of one replay: {pairing: {whole, free}}, best_lag, lag_fraction, free_steps, gain_real, gain_sim."
    lag = best_lag(sim, real, max_lag)
    k = free_end(cmd)
    shifts = dict(same=(0, 0), aligned=(0, REAL_OFFSET), lag=(lag, REAL_OFFSET))
    out = {name: dict(whole=errors(sim, real, d, o, chain=chain), free=errors(sim, real, d, o, stop=k, chain=chain))
           for name, (d, o) in shifts.items()}
    out.update(best_lag=lag, lag_fraction=fractional_lag(sim, real, max_lag=max_lag, stop=k), free_steps=k,
               gain_real=motion_gain(cmd, real), gain_sim=motion_gain(cmd, sim))
    return out


def preset_of(path) -> str:
    "``droid_ep000007_physx+device=cuda:0_joint`` -> ``physx``."
    return Path(path).stem.split("_")[2].split("+")[0]


def summary(directory, control="joint", max_lag=5) -> dict:
    "{preset: {episode: episode(...)}} over ``<directory>/droid_ep*_<control>.npz``; printed by ``main``."
    from realm.robots.droid_control import panda_chain

    chain = panda_chain()
    out = {}
    for path in sorted(glob.glob(str(Path(directory) / f"droid_ep*_{control}.npz"))):
        z = np.load(path, allow_pickle=False)
        out.setdefault(preset_of(path), {})[int(Path(path).stem[8:14])] = episode(
            z["sim"], z["real"], z["cmd"], max_lag, chain)
    return out


def format_summary(result, continuity=(0, 1, 3, 7)) -> list:
    "Printed lines: per preset, the continuity statistic, then median / mean over episodes per pairing and span."
    lines = []
    for preset, rows in result.items():
        eps = sorted(rows)
        lags = np.bincount([rows[e]["best_lag"] for e in eps], minlength=6)
        frac = np.array([rows[e]["lag_fraction"] for e in eps])
        lines.append(f"=== {preset}: {len(eps)} episodes; best lag on top of row t + {REAL_OFFSET} (count per 0..5 "
                     f"steps) {lags.tolist()}; sub-step lag median {np.median(frac):.2f} (range {frac.min():.2f}-"
                     f"{frac.max():.2f}) steps, free space")
        four = [e for e in continuity if e in rows]
        if four:
            j, m = ([np.mean([rows[e][name]["whole"][k] for e in four]) for name in PAIRINGS] for k in ("joint", "ee"))
            gr, gs = ([rows[e][k] for e in four] for k in ("gain_real", "gain_sim"))
            lines.append(f"2026-11-05 statistic (same index, whole episodes {'/'.join(map(str, four))}, mean): joint "
                         f"{j[0]:.2f} deg ({np.radians(j[0]):.4f} rad), EE {m[0]:.1f} mm; same episodes aligned "
                         f"{j[1]:.2f} deg / {m[1]:.1f} mm, lag {j[2]:.2f} deg / {m[2]:.1f} mm; gain real "
                         f"{min(gr):.2f}-{max(gr):.2f}, sim {min(gs):.2f}-{max(gs):.2f}")
        for name in PAIRINGS:
            for span in ("whole", "free"):
                v = {k: np.array([rows[e][name][span][k] for e in eps]) for k in ("joint", "worst", "ee")}
                inside = int(((v["joint"] < 1) & (v["ee"] < 10)).sum())
                lines.append(
                    f"{name:7s} {span:5s}: joint {np.median(v['joint']):.2f} / {v['joint'].mean():.2f} deg, worst joint "
                    f"{np.median(v['worst']):.2f} / {v['worst'].mean():.2f} deg, EE {np.median(v['ee']):.1f} / "
                    f"{v['ee'].mean():.1f} mm (median / mean over episodes); inside 1 deg & 1 cm {inside}/{len(eps)}")
        gr = np.array([rows[e]["gain_real"] for e in eps])
        gs = np.array([rows[e]["gain_sim"] for e in eps])
        lines.append(f"gain (whole episode, median over joints): real {np.nanmin(gr):.2f}-{np.nanmax(gr):.2f} (median "
                     f"{np.nanmedian(gr):.2f}), sim {np.nanmin(gs):.2f}-{np.nanmax(gs):.2f} (median {np.nanmedian(gs):.2f})")
    return lines


def command_timing(log) -> dict:
    """Medians (ms) of one raw DROID ``trajectory.h5`` (a mapping of its dataset paths to arrays): the control period,
    command send after the row's state read, the next row's state read after the send; and how far the send-time
    state (``action/robot_state``) is from row t's and row t + 1's observed joints (mrad, mean)."""
    start = np.asarray(log["observation/timestamp/control/step_start"], float)
    send = np.asarray(log["observation/timestamp/control/control_start"], float)
    read = np.asarray(log["observation/timestamp/robot_state/read_end"], float)
    obs = np.asarray(log["observation/robot_state/joint_positions"], float)
    at_send = np.asarray(log["action/robot_state/joint_positions"], float)
    return dict(period=float(np.median(np.diff(start))), send_after_read=float(np.median(send - read)),
                next_read_after_send=float(np.median(read[1:] - send[:-1])),
                send_state_vs_row=float(1000 * np.abs(at_send - obs).mean()),
                send_state_vs_next_row=float(1000 * np.abs(at_send[:-1] - obs[1:]).mean()))


TIMING_KEYS = ("observation/timestamp/control/step_start", "observation/timestamp/control/control_start",
               "observation/timestamp/robot_state/read_end", "observation/robot_state/joint_positions",
               "action/robot_state/joint_positions")


def read_timing(path) -> dict:
    "The :data:`TIMING_KEYS` of one raw ``trajectory.h5``, read in place by path (needs h5py, not a REALM dependency)."
    import h5py

    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in TIMING_KEYS}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("dir", type=Path)
    s.add_argument("--control", default="joint")
    s.add_argument("--max-lag", type=int, default=5)
    t = sub.add_parser("timing")
    t.add_argument("h5", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "summary":
        result = summary(args.dir, args.control, max_lag=args.max_lag)
        if not result:
            parser.error(f"no droid_ep*_{args.control}.npz under {args.dir}")
        print("\n".join(format_summary(result)))
        return 0
    try:
        import h5py  # noqa: F401  (optional: reads the raw DROID logs, by path; not a REALM dependency)
    except ImportError:
        parser.exit(2, "alignment timing needs the h5py package (not a REALM dependency): run it with a Python "
                       "that has h5py\n")
    rows = []
    for path in args.h5:
        rows.append(command_timing(read_timing(path)))
        print(path, " ".join(f"{k}={v:.1f}" for k, v in rows[-1].items()))
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        print(f"{k}: median {np.median(v):.1f}, range {v.min():.1f}-{v.max():.1f} over {len(v)} episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
