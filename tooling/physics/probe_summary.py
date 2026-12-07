"""P8.3 / P8.5 probe summaries (host): the tables behind wiki/Simulation-Truth.md's computation and hand rows.

    uv run python -m tooling.physics.probe_summary computation <dir of computation_probe JSON>
    uv run python -m tooling.physics.probe_summary hand <hand_probe JSON> ...

``computation``: per task and preset, every probe at each env count and step: slide distance and the friction it
implies, mu_eff = v^2 / (2 g d) at the probe's 0.5 m/s, drop rebound over height and the largest energy after the
impact over the energy before release (> 1 would be energy gained), rest drift, tilt and kinetic energy; tilt /
tiltramp: how many envs slid, the onset angle and its tangent (the static friction delivered). Toggled runs (``--as_box``,
``--one_hull``, ``--mj_override``, ...) are their own block, named by their variant, with the probed object's shapes.
``hand``: per file and variant, both pads' normal force on the object through the squeeze (env mean every third
step), its spread over the last second, and the object's height change at the end of each carry phase; whether the
approach put the object between the pads; for ``press`` the peak and held contact force, the arm's torque over its
limit, the main object's energy gain and the energy-balance excess (> 0: energy no drive put in).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from tooling.physics.computation_probe import G

#: The slide probe's initial speed (m/s), ``computation_probe --slide_speed``'s default.
SLIDE_SPEED = 0.5
CARRY_PHASES = ("lift", "hold1s", "hold5s", "move", "stop", "back", "end")


def stats(xs) -> str:
    xs = np.asarray([x for x in xs if x is not None], float)
    if not len(xs):
        return "n/a"
    return f"{xs.mean():.4f} (sd {xs.std():.1e}, min {xs.min():.4f}, max {xs.max():.4f})"


def mu_eff(distance: float, speed: float = SLIDE_SPEED):
    "The Coulomb friction coefficient that stops a body sliding at ``speed`` in ``distance``: v^2 / (2 g d)."
    return speed ** 2 / (2 * G * distance) if distance > 1e-6 else None


def summarize_computation(directory) -> str:
    rows = collections.defaultdict(dict)
    shapes = {}
    for path in sorted(Path(directory).glob("*.json")):
        d = json.loads(path.read_text())
        key = (d["task"], d["preset"], d.get("variant", "base"))
        shapes[key] = d.get("probed_shapes") or d.get("probed_material")
        for p, res in d["probes"].items():
            rows[key][(p, d["num_envs"], d["dt_div"])] = (res, d)
    out = []
    for (task, preset, variant), probes in sorted(rows.items()):
        out.append(f"\n== {task} / {preset}" + ("" if variant == "base" else f" / {variant}") + " ==")
        if shapes[(task, preset, variant)] is not None:
            out.append(f"  probed object's shapes: {shapes[(task, preset, variant)]}")
        for (p, n, dt), (res, d) in sorted(probes.items(), key=lambda t: (t[0][0], t[0][2], t[0][1])):
            if isinstance(res, str):
                out.append(f"  {p:28s} n={n:<3d} dt/{dt}: {res}")
                continue
            if p.startswith(("tilt:", "tiltramp:")):
                out.append(f"  {p:22s} n={n:<3d} dt/{dt}: slid {sum(r['slid'] for r in res)}/{len(res)}; "
                           f"onset {stats([r['onset_deg'] for r in res])} deg; "
                           f"tan(onset) {stats([r['tan_onset'] for r in res])}; "
                           f"along slope {stats([r['along_m'] for r in res])} m; "
                           f"tilt max {max(r['tilt_deg'] for r in res):.2f} deg")
            elif p == "slide":
                dist = [r["distance_m"] for r in res]
                out.append(f"  slide n={n:<3d} dt/{dt} (dt {d['actual_dt']:.5f}): distance {stats(dist)} m; "
                           f"mu_eff = v^2/(2 g d) {stats([mu_eff(x) for x in dist])}; "
                           f"|dz| max {max(abs(r['min_dz_m']) for r in res):.4f}; "
                           f"tilt max {max(r['tilt_deg'] for r in res):.2f} deg; "
                           f"first-step speed {stats([r['first_speed'] for r in res])}")
            elif p.startswith(("drop", "dropobj", "drop_on")):
                gain = [None if r["energy_max_after_J_per_kg"] is None else
                        r["energy_max_after_J_per_kg"] / r["energy_before_J_per_kg"] for r in res]
                out.append(f"  {p:22s} n={n:<3d} dt/{dt}: rebound/h {stats([r['rebound_ratio'] for r in res])}; "
                           f"E_after_max/E_before {stats(gain)}; "
                           f"settled offset {stats([r['settled_offset_m'] for r in res])} m; "
                           f"xy after {stats([r['xy_after_m'] for r in res])} m; mass {res[0]['mass_kg']:.3f}")
            elif p in ("rest", "stack"):
                by = collections.defaultdict(list)
                for r in res:
                    by[r["object"]].append(r)
                for obj, rs in by.items():
                    if obj == "robot":
                        out.append(f"  {p} n={n} dt/{dt} robot joint drift max {rs[0]['joint_drift_max_rad']:.2e} rad")
                        continue
                    out.append(f"  {p} n={n} dt/{dt} {obj:18s} drift {stats([r['drift_m'] for r in rs])} m; tilt max "
                               f"{max(r['tilt_deg'] for r in rs):.2f} deg; last-half drift max "
                               f"{max(r['drift_last_half_m'] for r in rs):.2e}; peak KE/m max "
                               f"{max(r['peak_ke_J_per_kg'] for r in rs):.2e}; mean KE/m last half max "
                               f"{max(r['mean_ke_last_half_J_per_kg'] for r in rs):.2e}")
    return "\n".join(out) + "\n"


def drive_line(record, row, pad_total) -> str:
    """The gripper drive at the end of the squeeze: the PD law on the final state (stiffness x (closed - q)), the
    declared cap, Isaac Lab's telemetry (clipped PD), the engine's DOF force, and the pads' total per N m of each."""
    q = np.asarray(row["gripper_q"], float)
    pd_law = record.get("gripper_stiffness", np.nan) * (record.get("closed_target", np.nan) - q)
    cap = record.get("gripper_effort_limit", np.nan)
    parts = [f"drive at end: PD law {pd_law.round(2).tolist()} N m (cap {cap:g})"]
    for key, label in (("gripper_torque", "telemetry"), ("gripper_dof_force", "engine DOF force")):
        value = row.get(key)
        if value is not None:
            value = np.asarray(value, float)
            parts.append(f"{label} {value.round(2).tolist()} N m, pads per N m "
                         f"{(np.asarray(pad_total, float) / np.where(np.abs(value) > 1e-9, np.abs(value), np.nan)).round(1).tolist()}")
    parts.append(f"pads per N m of min(PD law, cap) "
                 f"{(np.asarray(pad_total, float) / np.minimum(pd_law, cap)).round(1).tolist()}")
    return "; ".join(parts)


def summarize_hand(paths) -> str:
    out = []
    keys = ("main", "main_mass", "gripper_joint", "gripper_limits", "gripper_effort_limit", "gripper_stiffness",
            "gripper_damping", "closed_target", "gripper_override", "gripper_dof_force_error")
    for path in paths:
        d = json.loads(Path(path).read_text())
        out.append(f"== {Path(path).name} {({k: d[k] for k in keys if k in d})}")
        for v, approach in (d.get("approach") or {}).items():
            out.append(f"   {v} approach: {approach}")
        if d.get("grasp_at", "bounds") != "bounds":
            out.append(f"   grasp at {d['grasp_at']}: " + str(d.get("reference_grasp", [{}])[0] if d["grasp_at"] ==
                                                                "reference" else d.get("com_env0")))
        if "contact_material" in d:
            out.append(f"   contact material: {d['contact_material']}")
        if "main_bodies" in d:
            out.append(f"   main bodies {d['main_bodies']}" + ("" if d["main_bodies"] > 1 else
                                                               ": welded, cap drift 0 by construction"))
        for v, all_rows in d["variants"].items():
            if isinstance(all_rows, dict) and "metrics" in all_rows:     # close
                for i, m in enumerate(all_rows["metrics"]):
                    out.append(f"   {v} env {i}: {m}")
                continue
            if isinstance(all_rows, dict):           # press
                out.append(f"   {v} on {d.get('press', {}).get('on')}: " +
                           "; ".join(f"{k} {np.round(np.asarray(x, float), 3).tolist()}"
                                     for k, x in all_rows["summary"].items()))
                continue
            errs = [r for r in all_rows if r.get("tag") == "error"]
            if errs:
                out.append(f"   {v} ERROR {errs[0]['error']}")
            rows = [r for r in all_rows if r.get("tag") != "error"]
            if not rows:
                continue
            tags = [r["tag"] for r in rows]
            F = np.array([r["finger_force"] for r in rows])      # (T, N, 2)
            q = np.array([r["gripper_q"] for r in rows])
            obj = np.array([r["obj"] for r in rows])
            sq = [i for i, t in enumerate(tags) if t.startswith("squeeze")]
            if sq:
                f = F[sq].sum(axis=2)        # (T, N) both pads' normal force
                out.append(f"  {v}: squeeze per step (env mean of both pads' normal force, N): " +
                           " ".join(f"{x:.1f}" for x in f.mean(axis=1)[:45:3]))
                out.append(f"     final pad forces env0 {F[sq[-1], 0].round(2).tolist()}, max total {f.max():.1f} N, "
                           f"gripper q at end {q[sq[-1]].round(3).tolist()}, "
                           f"force std over last 1 s {f[-15:].std(axis=0).round(2).tolist()}")
                out.append("     " + drive_line(d, rows[sq[-1]], f[-1]))
            z0 = obj[sq[0] if sq else 0, :, 2]
            net = [r.get("finger_net") for r in rows]
            for tag in CARRY_PHASES:
                idx = [i for i, t in enumerate(tags) if t == tag]
                if idx:
                    extra = ""
                    if net[idx[-1]] is not None:
                        extra = f", finger net (any contact) {np.round(np.asarray(net[idx[-1]], float), 1).tolist()} N"
                    out.append(f"     {tag:6s} end: object dz {(obj[idx[-1], :, 2] - z0).round(3).tolist()} m, "
                               f"pad force {F[idx[-1]].sum(axis=1).round(1).tolist()} N{extra}")
            bodies = [r.get("main_bodies") for r in rows if r.get("main_bodies") is not None]
            if bodies:
                from tooling.physics.hand_probe import body_drift

                arr = np.asarray(bodies, float)                           # (T, N, B, 3)
                out.append(f"     main body drift (cap vs body 0) per env "
                           f"{[round(1000 * body_drift(arr[:, i]), 2) for i in range(arr.shape[1])]} mm")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("computation", help="computation_probe outputs").add_argument("directory", type=Path)
    sub.add_parser("hand", help="hand_probe outputs").add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    text = summarize_computation(args.directory) if args.command == "computation" else summarize_hand(args.paths)
    print(text, end="")


if __name__ == "__main__":
    main()
