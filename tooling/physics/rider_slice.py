"""A-R41.1 rider-rule GPU slice (host): the same ``rest_credit_probe`` cell before and after the rider rule.

    uv run python -m tooling.physics.rider_slice <root> [--json FILE]

``<root>`` holds ``before_<cell>/`` and ``after_<cell>/`` run directories (``tmp/code-quality/r15/laneA/rider``:
``laneA/bin/run.sh rider/before_<cell> ...`` on the frozen tree before the rule, ``rider/after_<cell>`` on the
branch). Each holds the probe's ``probe/wave_*.npz`` (``PROBE_POLICY=hold``). Per cell:

- per side, ``rest_credit_summary.wave_stats``: objects, off support, tipped, ejected (and in which envs), fell off
  support, peak speed;
- post-warm-up pose differences of every object (matched by env and name; the probe's first record is the first
  step after the warm-up): xy (m), z (m) and tilt (deg, the angle between the body up axes), at that first record and
  at the last; max and median, and every object moved more than ``XY_M`` / ``Z_M`` / ``TILT_DEG``;
- ``flips``: objects tipped (``rest_credit_summary.TIP_DEG`` from their settle up axis) at the end on one side only,
  i.e. the settled layouts a policy sees that differ materially.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.physics.rest_credit_summary import TIP_DEG, _up, wave_stats

#: An object listed as moved between before and after when its xy, z or tilt differs by more than this.
XY_M = 0.02
Z_M = 0.01
TILT_DEG = 10.0


def _tilt_deg(qa, qb) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((_up(qa) * _up(qb)).sum(-1), -1.0, 1.0)))


def poses(npz) -> dict:
    """``{(env, name): dict(first=(pos, quat), last=(pos, quat), tipped=bool)}`` of one wave file."""
    d = np.load(npz, allow_pickle=True)
    out = {}
    if "obj_pos" not in d or d["obj_pos"].size == 0:
        return out
    pos, quat = d["obj_pos"], d["obj_quat"]
    settle_q = d["settle_quat"] if "settle_quat" in d else quat[0]
    tip = _tilt_deg(quat[-1], settle_q) > TIP_DEG
    run_ids = d["run_ids"] if "run_ids" in d else np.arange(int(d["obj_env"].max()) + 1)
    for i, (env, name) in enumerate(zip(d["obj_env"], d["obj_name"])):
        out[(int(run_ids[int(env)]), str(name))] = dict(first=(pos[0, i], quat[0, i]), last=(pos[-1, i], quat[-1, i]),
                                                        tipped=bool(tip[i]))
    return out


def side(run: Path) -> tuple:
    "(``wave_stats`` summed over the run's waves, poses of every object) of one run directory."
    stats, all_poses = None, {}
    for f in sorted(run.glob("probe/wave_*.npz")):
        w = wave_stats(f)
        if stats is None:
            stats = {k: w[k] for k in ("objects", "off_support", "tipped", "ejected", "fell_off_support", "nonfinite")}
            stats.update(ejected_envs=list(w["ejected_envs"]), speed_max_mps=w["speed_max_mps"])
        else:
            for k in ("objects", "off_support", "tipped", "ejected", "fell_off_support", "nonfinite"):
                stats[k] += w[k]
            stats["ejected_envs"] = sorted(set(stats["ejected_envs"]) | set(w["ejected_envs"]))
            stats["speed_max_mps"] = max(stats["speed_max_mps"], w["speed_max_mps"])
        all_poses.update(poses(f))
    return stats, all_poses


def compare(before: dict, after: dict) -> dict:
    "Pose differences of the objects both sides have (:func:`poses` dicts), at the first and the last record."
    keys = sorted(before.keys() & after.keys())
    out = dict(objects=len(keys), only_before=len(before.keys() - after.keys()),
               only_after=len(after.keys() - before.keys()), moved=[], flips=[])
    for when in ("first", "last"):
        if not keys:
            out[when] = None
            continue
        pa = np.array([before[k][when][0] for k in keys])
        pb = np.array([after[k][when][0] for k in keys])
        xy = np.linalg.norm(pb[:, :2] - pa[:, :2], axis=1)
        z = pb[:, 2] - pa[:, 2]
        tilt = _tilt_deg(np.array([before[k][when][1] for k in keys]), np.array([after[k][when][1] for k in keys]))
        out[when] = dict(xy_max_m=float(np.nanmax(xy)), xy_median_m=float(np.nanmedian(xy)),
                         z_max_abs_m=float(np.nanmax(np.abs(z))), z_median_m=float(np.nanmedian(z)),
                         tilt_max_deg=float(np.nanmax(tilt)), tilt_median_deg=float(np.nanmedian(tilt)))
        if when == "last":
            for k, a, b, c in zip(keys, xy, z, tilt):
                if a > XY_M or abs(b) > Z_M or c > TILT_DEG or not np.isfinite([a, b, c]).all():
                    out["moved"].append(dict(env=k[0], name=k[1], xy_m=round(float(a), 4), z_m=round(float(b), 4),
                                             tilt_deg=round(float(c), 1)))
    out["flips"] = [dict(env=k[0], name=k[1], tipped_before=before[k]["tipped"], tipped_after=after[k]["tipped"])
                    for k in keys if before[k]["tipped"] != after[k]["tipped"]]
    return out


def summarise(root: Path) -> list:
    rows = []
    for b in sorted(Path(root).glob("before_*")):
        cell = b.name[len("before_"):]
        a = Path(root) / f"after_{cell}"
        row = dict(cell=cell, before_ok=(b / "OK").exists(), after_ok=(a / "OK").exists())
        if row["before_ok"] and row["after_ok"]:
            (sb, pb), (sa, pa) = side(b), side(a)
            row.update(before=sb, after=sa, poses=compare(pb, pa))
        rows.append(row)
    return rows


def markdown(rows) -> str:
    lines = ["| cell | off support b / a | tipped b / a | ejected b / a (envs) | xy max / median after warm-up (mm) "
             "| z max (mm) | tilt max (deg) | end: xy max (mm), tilt max (deg) | moved at end | flips |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "poses" not in r:
            lines.append(f"| {r['cell']} | missing (before OK {r['before_ok']}, after OK {r['after_ok']}) |||||||||")
            continue
        b, a, p = r["before"], r["after"], r["poses"]
        f, e = p["first"] or {}, p["last"] or {}
        lines.append(
            f"| {r['cell']} | {b['off_support']} / {a['off_support']} | {b['tipped']} / {a['tipped']} "
            f"| {b['ejected']} {b['ejected_envs']} / {a['ejected']} {a['ejected_envs']} "
            f"| {1e3 * f.get('xy_max_m', np.nan):.1f} / {1e3 * f.get('xy_median_m', np.nan):.1f} "
            f"| {1e3 * f.get('z_max_abs_m', np.nan):.1f} | {f.get('tilt_max_deg', np.nan):.1f} "
            f"| {1e3 * e.get('xy_max_m', np.nan):.1f}, {e.get('tilt_max_deg', np.nan):.1f} | {len(p['moved'])} "
            f"| {len(p['flips'])} |")
    for r in rows:
        for item in (r.get("poses") or {}).get("flips", []) + (r.get("poses") or {}).get("moved", []):
            lines.append(f"- {r['cell']}: {item}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    rows = summarise(args.root)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=float) + "\n")
    print(markdown(rows))
    return 0 if rows and all("poses" in r for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
