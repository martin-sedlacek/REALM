"""R1 tables (host) from ``tooling/physics/drawer_probe.py`` records.

    uv run python -m tooling.physics.drawer_probe_summary <root> [--markdown]

Reads every ``<mode>__<task>__<kind>__<preset>__s<seed>__n<envs>.json`` under ``root`` and prints one table per mode:
``force`` (R1.3) per run and force level, ``arm`` (R1.4 / R1.5) per run, ``credit`` (R1.6) per run and policy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def load(root) -> list:
    out = []
    for path in sorted(Path(root).rglob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("mode") in ("force", "arm", "credit"):
            record["path"] = str(path)
            out.append(record)
    return out


def label(r) -> str:
    """task | setting | preset | seed | damping | tree: the drawer's base damping (the plan's articulation, before
    B-HOBJ) and the commit the record names (``R15_COMMIT``), so cells of different trees stay apart."""
    kind = r["kind"] + (f"-{r['hobj']}" if r.get("hobj") else "")
    damping = ((r.get("plan_main") or {}).get("articulation") or {}).get("damping")
    tree = (r.get("commit") or "-")[:7]
    arm = (r.get("runs") or {}).get("arm") or {}
    if arm.get("rev") == 2:
        tree += " rev2" + (" fast" if arm.get("approach") == "fast" else "") + \
            (" wrist-choice" if arm.get("orientation_choice") else " fixed-wrist")
    return f"{r['task']} | {kind} | {r['preset']} | {r['seed']} | " + \
        ("-" if damping is None else f"{damping:g}") + f" | {tree}"


def _f(v, digits=3):
    return "-" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def force_rows(records) -> list:
    rows = []
    for r in records:
        if r["mode"] != "force":
            continue
        run = r["runs"].get("force", {})
        if "error" in run or "envs" not in run:
            rows.append([label(r), "error", run.get("error", "no result")[:80]] + [""] * 10)
            continue
        by = defaultdict(list)
        for e in run["envs"]:
            by[e["force_n"]].append(e)
        for force, envs in sorted(by.items()):
            speeds = [e["speed_mps"] for e in envs if e["speed_mps"] is not None]
            limit = [e["steps_to_limit"] for e in envs]
            rows.append([label(r), f"{force:g}", len(envs),
                         _f(float(np.median(speeds))) if speeds else "-",
                         _f(float(max(e["peak_speed_mps"] or 0 for e in envs))),
                         "-" if None in limit else f"{max(limit) / 15:.1f}",
                         _f(1000 * max(e["overshoot_m"] for e in envs), 1),
                         f"{sum(e['thresholds_in_order'] for e in envs)}/{len(envs)}",
                         f"{sum(e['full_held_with_force'] for e in envs)}/{len(envs)}",
                         _f(1000 * max(e["creep_m"] or 0 for e in envs), 2),
                         _contact(envs, "carcass_stroke_peak_n"), _contact(envs, "carcass_rest_peak_n"),
                         sum(e["diverged"] or e["nonfinite"] for e in envs)])
    return rows


FORCE_HEAD = ["task | kind | preset | seed | damping N s/m | tree", "force N", "envs", "speed m/s (median)", "peak m/s", "to limit s (max)",
              "overshoot mm", "thresholds in order", "end stage held w/ force", "creep after release mm (max)",
              "drawer-carcass N, stroke (max)", "drawer-carcass N, at rest (max)", "faults"]


def _contact(envs, key) -> str:
    "Max of a carcass-contact field over the envs; ``n/m`` when not measured (Newton, or a record before the column)."
    values = [e.get(key) for e in envs if e.get(key) is not None]
    return _f(max(values), 2) if values else "n/m"


def arm_cell_rows(records) -> list:
    """Per arm cell (A-R16.3): the pull speed, the FULL rate (FULL met within the 500-step horizon), the FULL rate
    inside the 20 % horizon margin (NOTE 109.2: FULL by step 400), the steps used to FULL (median and max of the envs
    that met it), the pads' slide along the bar over the pull (max) and the peak pad force."""
    from tooling.physics import drawer_probe as dp

    rows = []
    for r in records:
        if r["mode"] != "arm" or "envs" not in r["runs"].get("arm", {}):
            continue
        run = r["runs"]["arm"]
        envs = [{**x, **e} for x, e in zip(_from_steps(run, r["task"] == "open_drawer") or [{}] * len(run["envs"]),
                                            run["envs"])]
        used = [e["full_step"] for e in envs if e.get("full_step") is not None and e["full_step"] < dp.HORIZON_STEPS]
        margin = [k for k in used if k < margin_steps()]
        slide = run.get("pad_slip_m")
        profile = run.get("pull_profile")
        speed = f"profile {profile['name']} (ep {profile['episode']})" if profile else \
            _f(run.get("pull_speed", r.get("pull_speed")))
        rows.append([label(r), speed,
                     f"{len(used)}/{len(envs)}",
                     f"{len(margin)}/{len(envs)}",
                     "-" if not used else f"{int(np.median(used))} / {max(used)}",
                     _f(max(slide)) if slide else "n/m",
                     _f(max(e["peak_pad_force_n"] for e in envs), 1)])
    return rows


#: The share of the evaluation horizon a positive reference leaves unused (NOTE 109.2: B-HOBJ rows report against it).
HORIZON_MARGIN = 0.2


def margin_steps() -> int:
    "FULL must come before this step to leave ``HORIZON_MARGIN`` of the 500-step horizon (400)."
    from tooling.physics import drawer_probe as dp

    return int(round((1.0 - HORIZON_MARGIN) * dp.HORIZON_STEPS))


ARM_CELL_HEAD = ["task | kind | preset | seed | damping N s/m | tree", "pull speed m/s", "FULL within 500 steps",
                 "FULL within 400 steps (20 % margin)", "steps to FULL (median / max)",
                 "pad slide along the bar m (max)", "peak pad force N"]


def arm_env_rows(records) -> list:
    """Per env of every arm record (A-R14): the largest opening against FULL and the stroke, the EE-to-command
    distance and the j4 margin over the pull / push, the last credited stage, slips and the cause of a miss."""
    rows = []
    for r in records:
        if r["mode"] != "arm" or "envs" not in r["runs"].get("arm", {}):
            continue
        run = r["runs"]["arm"]
        stroke = float((r.get("drawer") or [{}])[0].get("range_m", [0.0, 0.3])[1])
        slips = run.get("slips", [None] * len(run["envs"]))
        recomputed = _from_steps(run, r["task"] == "open_drawer")
        for i, e in enumerate(run["envs"]):
            e = {**recomputed[i], **e} if recomputed else e
            peak = e.get("openness_peak", e.get("openness_max"))
            miss = e.get("miss")
            if miss == "other" and slips[i] and slips[i] > 0:
                miss = "handle_slip"
            rows.append([label(r), i, _f(peak * stroke if peak is not None else None),
                         _f(0.95 * stroke), _f(stroke), _f(e.get("ee_residual_max_m")),
                         _f(e.get("j4_margin_min_rad")),
                         f"{_f(e.get('joint_margin_min_rad'))} (j{e.get('joint_margin_min_joint', '-')})",
                         e.get("last_stage") or "-", "-" if slips[i] is None else slips[i],
                         "-" if e.get("full_step") is None else e["full_step"], miss or "-"])
    return rows


def _from_steps(run, opening) -> list:
    """Per env, the per-env arm fields a record from before the probe wrote them (9e25aa8), recomputed from its step
    rows (``runs.arm.steps``: tag, openness, joint_margin (the smallest over the arm), ee, bar per step): no
    per-joint margins (j4 then '-') and no command (EE-command '-'); the last stage from ``credited``."""
    from tooling.physics import drawer_probe as dp

    steps = run.get("steps")
    if not steps:
        return []
    tags = [st["tag"] for st in steps]
    o = np.array([st["openness"] for st in steps], float)
    m = np.array([st["joint_margin"] for st in steps], float)
    stroke = np.array([t in ("pull", "push") for t in tags])
    out = []
    for i, e in enumerate(run["envs"]):
        d = dp.stroke_detail(o[:, i], None, np.full(len(tags), np.nan), stroke, None, [], opening)
        sel = stroke if stroke.any() else np.ones(len(tags), bool)
        d["joint_margin_min_rad"] = float(m[sel, i].min())
        if d["miss"] == "other" and d["joint_margin_min_rad"] <= dp.IK_KEEP_OUT_RAD + dp.KEEP_OUT_BAND_RAD \
                and not (run.get("slips") or [0] * (i + 1))[i]:
            d["miss"] = "ik_keep_out"
        credited = e.get("credited") or {}
        d["last_stage"] = max(credited, key=credited.get) if credited else None
        d["ee_residual_max_m"] = None
        out.append(d)
    return out


ARM_ENV_HEAD = ["task | kind | preset | seed | damping N s/m | tree", "env", "peak opening m (open: max, close: min)", "FULL m", "stroke m", "EE-command max m",
                "j4 margin min rad", "joint margin min rad", "last stage", "slips", "FULL at step", "miss"]


def arm_rows(records) -> list:
    rows = []
    for r in records:
        if r["mode"] != "arm":
            continue
        run = r["runs"].get("arm", {})
        if "error" in run or "envs" not in run:
            rows.append([label(r), "error", run.get("error", "no result")[:100]] + [""] * 9)
            continue
        envs = run["envs"]
        n = len(envs)
        ok = [e["success_any"] and not (e["diverged"] or e["nonfinite"]) for e in envs]
        rows.append([label(r), f"{sum(ok)}/{n}", f"{sum(e['success_end'] for e in envs)}/{n}",
                     _f(float(np.median([e["openness_end"] for e in envs]))),
                     _f(float(max(e["peak_cabinet_force_n"] for e in envs)), 1),
                     _f(float(max(e["peak_pad_force_n"] for e in envs)), 1),
                     f"{min(e['gripper_q_range'][0] for e in envs):.3f}-{max(e['gripper_q_range'][1] for e in envs):.3f}",
                     sum(run.get("slips", [0] * n)),
                     _f(float(min(e["min_joint_margin_rad"] for e in envs)), 3),
                     sum(e["env_contact_steps"] > 0 for e in envs),
                     sum(e["diverged"] or e["nonfinite"] for e in envs)])
    return rows


ARM_HEAD = ["task | kind | preset | seed | damping N s/m | tree", "success (no fault)", "success at end", "openness end (median)",
            "peak force on cabinet N", "peak pad force N", "finger q range rad", "slips", "min arm joint margin rad",
            "envs with env contact", "faults"]


def credit_rows(records) -> list:
    rows = []
    for r in records:
        if r["mode"] != "credit":
            continue
        for policy, run in r["runs"].items():
            if "error" in run or "envs" not in run:
                rows.append([label(r), policy, "error", run.get("error", "no result")[:100], "", "", ""])
                continue
            envs = run["envs"]
            n = len(envs)
            stages = Counter(s for e in envs for s in e["credited"])
            order = [s for s in run["stage_names"] if s in stages]
            rows.append([label(r), policy, ", ".join(f"{s} {stages[s]}/{n}" for s in order) or "none",
                         f"{sum(e['success_any'] for e in envs)}/{n}",
                         f"{sum(e['done'] for e in envs)}/{n}",
                         _f(float(np.median([e["openness_end"] for e in envs]))),
                         sum(e["diverged"] or e["nonfinite"] for e in envs)])
    return rows


CREDIT_HEAD = ["task | kind | preset | seed | damping N s/m | tree", "policy", "stages credited (envs)", "success", "drawer done at end",
               "openness end (median)", "faults"]


def outcome(e: dict, slips, horizon) -> str:
    """One arm env's outcome: FULL within the evaluation's 500 steps; "needs a longer horizon" (FULL after 500, within
    the run's ``horizon``); else "cannot" with the cause and the limiting joint (smallest margin over the stroke)."""
    from tooling.physics import drawer_probe as dp

    full, miss = e.get("full_step"), e.get("miss")
    if full is not None and full < dp.HORIZON_STEPS:
        return f"FULL at {full}"
    if full is not None and (horizon is None or full < horizon):
        return f"needs a longer horizon (FULL at {full})"
    if miss == "other" and slips:
        miss = "handle_slip"
    return f"cannot: {miss or 'other'} (j{e.get('joint_margin_min_joint', '-')} {_f(e.get('joint_margin_min_rad'))} rad)"


def arm_pose_rows(records) -> list:
    "Per env of every arm record with a pose draw (A-R24.1): the main's xyz / yaw offsets from Default, the outcome."
    rows = []
    for r in records:
        run = r["runs"].get("arm", {})
        if r["mode"] != "arm" or "envs" not in run or not r.get("pose_draw"):
            continue
        slips = run.get("slips", [None] * len(run["envs"]))
        ori = run.get("orientation") or {}
        for i, (e, pose) in enumerate(zip(run["envs"], r["pose_draw"])):
            dx, dy, dz = pose["dxyz"]
            wrist = "fixed" if not ori.get("chosen_yaw_deg") else \
                f"yaw {ori['chosen_yaw_deg'][i]:+.0f}{' flip' if ori['chosen_flip'][i] else ''} " \
                f"(IK margin pre {_f(ori['margin_pre_rad'][i])} / pull {_f(ori['margin_pull_rad'][i])}; " \
                f"fixed {_f(ori['fixed_margin_pre_rad'][i])} / {_f(ori['fixed_margin_pull_rad'][i])})"
            rows.append([label(r), i, _f(dx), _f(dy), _f(dz), _f(pose["dyaw_deg"], 2), wrist,
                         outcome(e, slips[i], run.get("horizon_steps"))])
    return rows


ARM_POSE_HEAD = ["task | kind | preset | seed | damping N s/m | tree", "env", "dx m", "dy m", "dz m", "dyaw deg",
                 "wrist", "outcome (horizon 500; longer = FULL after 500 within the run)"]


def table(head, rows) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    args = parser.parse_args(argv)
    records = load(args.root)
    for name, head, rows in (("R1.3 force step", FORCE_HEAD, force_rows(records)),
                             ("R1.4 / R1.5 arm probe", ARM_HEAD, arm_rows(records)),
                             ("R1.4 / R1.5 arm probe per cell", ARM_CELL_HEAD, arm_cell_rows(records)),
                             ("R1.4 / R1.5 arm probe per env", ARM_ENV_HEAD, arm_env_rows(records)),
                             ("Arm probe per env against its pose draw", ARM_POSE_HEAD, arm_pose_rows(records)),
                             ("R1.6 credit", CREDIT_HEAD, credit_rows(records))):
        if rows:
            print(f"### {name}\n\n{table(head, rows)}\n")


if __name__ == "__main__":
    main()
