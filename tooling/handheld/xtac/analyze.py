"""Check the TacVerse conventions and measure the motion envelopes on a downloaded sample.

    uv run --locked python -m tooling.handheld.xtac.analyze --root <TacVerse dir> \
        --out <dir>/xtac_analysis.json --markdown <dir>/xtac_analysis.md

``--root`` is any directory holding TacVerse task directories (``<task>/meta/info.json``); the
sample used for the README is the ModelScope ``XenseRobotics/TacVerse-Samples`` repository. Writes
one JSON with every number (per task and pooled over tasks) and a markdown page of the tables the
README quotes. Exits non-zero when a convention check fails, so it can gate a re-download.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac import checks
from tooling.handheld.xtac.dataset import load_columns, metadata, task_dirs


#: Card claims the sample contradicts (README, "Missing and inconsistent"): reported, never gated on.
KNOWN_DEVIATIONS = {"last_action_holds_final_state"}


def analyse_task(task):
    meta = metadata(task)
    cols = load_columns(task)
    state, action = cols["observation.state"], cols["action"]
    ep, frame, ts = cols["episode_index"], cols["frame_index"], cols["timestamp"]
    conf = cols.get("observation.tracker_confidence")
    head = checks.has_head(state)
    result = {
        "meta": meta,
        "names": checks.check_names(meta["state_names"], head),
        "action_names_match": meta["action_names"] == meta["state_names"],
        "rot6d": checks.check_rot6d(state),
        "action_shift": checks.check_action_shift(state, action, ep, frame),
        "timing": checks.check_timing(ts, ep, frame, meta["fps"]),
        "gripper": checks.check_gripper(state),
        "axes": checks.check_axes(state),
        "axes_if_same_axes_v0": checks.check_axes(checks.to_same_axes(state)),
        "world_anchor": checks.check_world_anchor(state, ep, frame),
        "tracker_confidence": None if conf is None else {
            side: {"frac_below_1": float(np.mean(conf[:, i] < 1)), "min": float(conf[:, i].min())}
            for i, side in enumerate(checks.HANDS)},
    }
    return result, cols


def pooled(columns):
    "Concatenate tasks' columns, giving every episode a unique index."
    out = {k: [] for k in ("observation.state", "episode_index", "frame_index", "timestamp", "observation.tracker_confidence")}
    for i, cols in enumerate(columns):
        for k in out:
            if k == "episode_index":
                out[k].append(cols[k].astype(np.int64) + 100000 * i)
            elif k in cols:
                out[k].append(cols[k])
    return {k: np.concatenate(v) for k, v in out.items() if v}


def verdict(result):
    "The convention checks that must hold for the card to be right on this task."
    return {"names": result["names"]["ok"] and result["action_names_match"], "rot6d": result["rot6d"]["ok"],
            "action_is_next_state": result["action_shift"]["exact"],
            "last_action_holds_final_state": result["action_shift"]["last_holds_final_state"], "timing": result["timing"]["ok"],
            "gripper_in_0_1": all(result["gripper"][s]["ok"] for s in checks.HANDS),
            "mirrored_v1": result["axes"]["mirrored_v1"],
            "convention_tag": result["meta"]["tcp_frame_convention"] == "mirrored-v1"}


def _f(v, digits=3):
    return "-" if v is None else f"{v:.{digits}f}"


def markdown(report):
    lines = ["# XTac-UMI-G1 on the TacVerse sample: generated tables", "",
             f"Tasks: {len(report['tasks'])}; episodes: {report['pooled']['episodes']}; "
             f"frames: {report['pooled']['frames']}.", "",
             "## Convention checks per task", "",
             "| task | dim | names | 6D max dev | action=next | last action - final state (max abs) | timing | gripper [0,1] | mirrored-v1 | R z-up p50 | L z-up p50 | "
             "X away from head (cols / rows) | head anchor std (m, deg) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in report["tasks"].items():
        rot = r["rot6d"]
        dev = max(max(rot[s]["max_norm_c1"], rot[s]["max_norm_c2"], rot[s]["max_dot"]) for s in checks.HANDS)
        away = r["axes"]["right"].get("tool_axis_away_from_head", {})
        anchor = r["world_anchor"]
        lines.append(
            f"| {name} | {r['meta']['state_dim']} | {r['names']['ok']} | {dev:.1e} | "
            f"{r['action_shift']['exact']} ({r['action_shift']['max_abs_within_episode']:.1e}) | "
            f"{r['action_shift']['max_abs_last_frame']:.4f} (step {r['action_shift']['max_abs_last_step']:.4f}) | {r['timing']['ok']} | "
            f"{r['verdict']['gripper_in_0_1']} | {r['axes']['mirrored_v1']} | {_f(r['axes']['right']['z_up']['p50'], 2)} | "
            f"{_f(r['axes']['left']['z_up']['p50'], 2)} | {_f(away.get('columns'), 2)} / {_f(away.get('rows'), 2)} | "
            f"{_f(max(anchor.get('head_start_position_std', [0])), 3)}, {_f(anchor.get('heading_deg_std'), 2)} |")
    lines += ["", "## Metadata per task", "",
              "| task | episodes | extrinsics file version | world_frame (devices file) | legacy episodes | "
              "gripper_open_rad (L, R) | tracker_to_ee variants | wrist intrinsics in meta |", "|---|---|---|---|---|---|---|---|"]
    for name, r in report["tasks"].items():
        m = r["meta"]
        opens = "; ".join(f"{json.loads(o)['left']:.4f}, {json.loads(o)['right']:.4f}" for o in m["gripper_open_rad"]
                          if o != "null")
        world = ", ".join(map(str, m.get("world_frame", []))) or "-"
        lines.append(f"| {name} | {m['total_episodes']} | {m['extrinsics_version']} | {world} | {m.get('legacy_episodes')} | "
                     f"{opens} | {len(m['tracker_to_ee'])} | {m.get('wrist_intrinsics_present')} |")
    lines += ["", "## Gripper opening (pooled)", "", "| hand | min | p1 | p50 | p99 | max | frames at 0 | frames at 1 |",
              "|---|---|---|---|---|---|---|---|"]
    for side in checks.HANDS:
        g = report["pooled"]["gripper"][side]
        lines.append(f"| {side} | {g['min']:.4f} | {g['p1']:.4f} | {g['p50']:.4f} | {g['p99']:.4f} | {g['max']:.4f} | "
                     f"{g['at_0']} | {g['at_1']} |")
    env = report["pooled"]["envelopes"]
    for mode in ("smoothed", "raw"):
        lines += ["", f"## Motion envelopes, pooled ({mode}"
                  + (f", Savitzky-Golay {env['smooth_window_frames']} frames" if mode == "smoothed" else ", 30 Hz differences")
                  + ")", "", "| hand | quantity | unit | p50 | p90 | p95 | p99 | p99.9 | max |", "|---|---|---|---|---|---|---|---|---|"]
        for side in checks.HANDS:
            for q in ("lin_speed", "lin_acc", "ang_speed", "ang_acc", "open_rate"):
                s = env[side][q][mode]
                lines.append(f"| {side} | {q} | {env['units'][q]} | {s['p50']:.3f} | {s['p90']:.3f} | {s['p95']:.3f} | "
                             f"{s['p99']:.3f} | {s['p99.9']:.3f} | {s['max']:.3f} |")
    lines += ["", "## Start poses (pooled over episodes)", "",
              "| hand | start xyz mean (m) | start xyz std (m) | start minus head mean (m) | tool pitch down p50 (deg) | "
              "start opening p50 | episode min z p5 / p50 / p95 (m) | min z below head p50 (m) |",
              "|---|---|---|---|---|---|---|---|"]
    for side in checks.HANDS:
        s = report["pooled"]["start_poses"][side]
        mz = s["episode_min_z"]
        below = s.get("episode_min_z_below_head", {})
        lines.append(f"| {side} | {np.round(s['start_xyz_mean'], 3).tolist()} | {np.round(s['start_xyz_std'], 3).tolist()} | "
                     f"{np.round(s.get('start_minus_head_mean', [np.nan] * 3), 3).tolist()} | "
                     f"{s['start_tool_pitch_down_deg']['p50']:.1f} | {s['start_opening']['p50']:.3f} | "
                     f"{mz['p5']:.3f} / {mz['p50']:.3f} / {mz['p95']:.3f} | {_f(below.get('p50'))} |")
    lines += ["", "## Start poses and table-height proxy per task", "",
              "| task | R start xyz mean | L start xyz mean | min TCP z p50 (R / L) | head start z |", "|---|---|---|---|---|"]
    for name, sp in report["start_poses_per_task"].items():
        lines.append(f"| {name} | {np.round(sp['right']['start_xyz_mean'], 3).tolist()} | "
                     f"{np.round(sp['left']['start_xyz_mean'], 3).tolist()} | {sp['right']['episode_min_z']['p50']:.3f} / "
                     f"{sp['left']['episode_min_z']['p50']:.3f} | {_f(report['tasks'][name]['world_anchor'].get('head_start_position_mean', [None] * 3)[2])} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="directory holding TacVerse task directories")
    parser.add_argument("--tasks", nargs="*", help="task name suffixes (default: all found)")
    parser.add_argument("--out", required=True, help="JSON report path")
    parser.add_argument("--markdown", help="markdown tables path")
    args = parser.parse_args(argv)

    tasks = task_dirs(args.root, args.tasks)
    if not tasks:
        parser.error(f"no task directories under {args.root}")
    report, columns = {"root_name": Path(args.root).name, "tasks": {}, "start_poses_per_task": {}}, []
    for task in tasks:
        result, cols = analyse_task(task)
        result["verdict"] = verdict(result)
        report["tasks"][task.name] = result
        report["start_poses_per_task"][task.name] = checks.start_poses(cols["observation.state"], cols["episode_index"],
                                                                       cols["frame_index"])
        columns.append(cols)
        print(f"{task.name}: {result['verdict']}", flush=True)
    pool = pooled(columns)
    state, ep, frame, ts = pool["observation.state"], pool["episode_index"], pool["frame_index"], pool["timestamp"]
    report["pooled"] = {"episodes": int(len(np.unique(ep))), "frames": int(len(ep)),
                        "gripper": checks.check_gripper(state), "axes": checks.check_axes(state),
                        "envelopes": checks.envelopes(state, ts, ep, frame, pool.get("observation.tracker_confidence")),
                        "envelopes_all_frames": checks.envelopes(state, ts, ep, frame),
                        "start_poses": checks.start_poses(state, ep, frame)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    if args.markdown:
        Path(args.markdown).write_text(markdown(report))
    failed = {name: [k for k, ok in r["verdict"].items() if not ok and k not in KNOWN_DEVIATIONS]
              for name, r in report["tasks"].items()}
    failed = {k: v for k, v in failed.items() if v}
    deviations = sorted({k for r in report["tasks"].values() for k in KNOWN_DEVIATIONS if not r["verdict"][k]})
    print("XTAC_ANALYSIS " + json.dumps({"tasks": len(tasks), "failed": failed, "known_deviations": deviations}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
