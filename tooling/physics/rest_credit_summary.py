"""R2.3 / R5.1 summary (host): rest-and-energy rates and the credit table from ``rest_credit_probe`` cells.

    python -m tooling.physics.rest_credit_summary <out root> [--json FILE]

Layout read: ``<root>/<preset>/<policy>/<kind>/s<seed>/<task>/`` holding the run's report CSV
(``run/**/reports/*.csv``) and the probe's ``probe/wave_*.npz``; a directory without an ``OK`` marker is listed as
missing. Per cell (one wave of N envs):

- faults: report rows whose ``stage`` is a simulator-fault verdict (``PHYSICS_*``) and ``sim_fault_reason``;
  non-finite object poses in the probe records;
- off support: a dynamic object whose centre ends more than :data:`OFF_SUPPORT_DROP_M` below its reset-settle
  height; rate = such objects / all dynamic objects of the wave;
- tipped: a dynamic object whose up axis ends more than :data:`TIP_DEG` from its settle up axis;
- drift: an object's largest displacement from its first recorded position (hold: should be millimetres);
- energy: the largest translational kinetic energy per kg, ``max 0.5 v^2`` over steps and objects (J/kg);
- ejection (A-R35.1, the speed / energy criterion): a non-finite object; one faster than :data:`EJECT_MPS` (kinetic
  energy above :data:`EJECT_KE_J_PER_KG` per kg) at a step where it is still at its support (centre less than
  :data:`OFF_SUPPORT_DROP_M` below its settle height, or above it: thrown up); one already faster than
  :data:`EARLY_MPS` at the first record (set moving during the reset settle or the warm-up: a step-0 event; resting,
  settling and rolling objects stay under 0.2 m/s there in the R2.3 cells); or one ending more than :data:`EJECT_M` from its settle position
  without leaving its support (knocked along the desk). A hold or noise row: never expected; a push row:
  listed. ``ejected_envs`` counts the envs with at least one, the fling column beside the fault flag (A-R35.4);
- fell off support (geometry): an object that ends off its support and is not ejected: it left the support slowly
  (rolled or slid off an edge) and reached its speed in the fall. Counted in the off-support rate, never as an
  ejection;
- credit: the stages the live ladder credited (``task_progression_timestamps``); forbidden per
  :func:`tooling.physics.credit_table.forbidden` (hold / noise: none; sweep / push: no grasp, lift or placement);
- push validity (NOTE 88): a push row whose main object moved less than :data:`PUSH_MIN_M` is invalid, not
  "0 credit".

``--step0`` (A-R35.1, cells run with ``rest_credit_probe --probe_step0 <envs>``): per listed env and phase
(``settle``: after the reset settle, before the warm-up; ``warm``: after it) each object's planned box against its
delivered colliders' box (the engine's shapes at their live poses, :func:`plan_vs_delivered`), the contact / rest
offsets the engine reports, the prim's composed asset reference (the B1 split path: one prototype per env), and every
pair of an object with another object or a support whose delivered boxes overlap (:func:`aabb_overlap_depth`, an
upper bound of the penetration: boxes bound the colliders), deepest first, against the pair's contact offsets.

``--light-census objects.json`` (the R2.2 value census, ``tooling.physics.value_census objects``): A-R7.1's split.
Each cell is marked ``light`` when its plan journal (``run/**/plans/*.jsonl``) spawns an asset with a body under the
2 g floor (any of ``authored_light`` / ``light_part`` / ``mass<2g`` in the census), with the lightest such body and
its ratio to the heaviest dynamic body of the cell (the worst mass ratio a contact pair in it can have; the gripper
fingers are not in the census: ``--finger-kg`` adds the finger-to-light ratio). The faults, off-support, ejection
and energy rates are then printed per policy for light vs other cells.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
from pathlib import Path

import numpy as np

from tooling.physics.credit_table import forbidden

OFF_SUPPORT_DROP_M = 0.05
TIP_DEG = 60.0
EJECT_M = 0.5
EJECT_MPS = 3.0
EJECT_KE_J_PER_KG = 0.5 * EJECT_MPS ** 2
EARLY_MPS = 1.0
PUSH_MIN_M = 0.02
MOVED_M = 0.02


def _up(quat_xyzw):
    "(..., 3) the body z axis of xyzw quaternions."
    q = np.asarray(quat_xyzw, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def stage_names(text) -> list:
    """The credited stages of a report row's ``task_progression_timestamps``: JSON, or the Python dict repr some
    writers emit (``{'REACH': 104}``); empty for an empty cell."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = ast.literal_eval(text)
    if not isinstance(value, dict):
        raise ValueError(f"task_progression_timestamps is not a mapping: {text[:80]!r}")
    return list(value)


def ejection_split(settle_z, pos_z, speed, end_dist, finite):
    """(ejected, fell_off_support) per object from its settle height (M,), heights (S, M), speeds (S, M), distance of
    the end pose from the settle pose (M,) and finiteness (M,): the module docstring's rules."""
    settle_z, pos_z, speed = np.asarray(settle_z, float), np.asarray(pos_z, float), np.asarray(speed, float)
    finite = np.asarray(finite, bool)
    rise = np.nan_to_num(pos_z, nan=np.inf) - settle_z[None]          # (S, M), > 0 above the settle height
    at_support = rise >= -OFF_SUPPORT_DROP_M
    fast = np.nan_to_num(speed, nan=np.inf) > EJECT_MPS
    off = finite & (-rise[-1] > OFF_SUPPORT_DROP_M)
    early = np.nan_to_num(speed[0], nan=np.inf) > EARLY_MPS
    ejected = ~finite | (fast & at_support).any(axis=0) | early | (finite & ~off & (np.asarray(end_dist) > EJECT_M))
    return ejected, off & ~ejected


def aabb_overlap_depth(lo_a, hi_a, lo_b, hi_b) -> float:
    """Depth (m) two axis-aligned boxes overlap by: the smallest per-axis overlap when they overlap on every axis,
    else minus the largest per-axis gap (<= 0: apart by that much along the axis that separates them most)."""
    lo_a, hi_a, lo_b, hi_b = (np.asarray(x, float) for x in (lo_a, hi_a, lo_b, hi_b))
    return float((np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)).min())


def plan_vs_delivered(plan_lo, plan_hi, lo, hi) -> dict:
    "The delivered collider box against the planned box: centre offset (m, xyz and norm) and size change per axis."
    plan_lo, plan_hi, lo, hi = (np.asarray(x, float) for x in (plan_lo, plan_hi, lo, hi))
    centre = (lo + hi) / 2 - (plan_lo + plan_hi) / 2
    return dict(centre_offset_m=centre.round(5).tolist(), centre_offset_norm_m=round(float(np.linalg.norm(centre)), 5),
                size_change_m=((hi - lo) - (plan_hi - plan_lo)).round(5).tolist())


def step0_pairs(objects) -> list:
    """Overlapping delivered boxes of one env, deepest first: ``objects`` [{name, lower, upper, fixed}], every pair
    with at least one movable member; each row names both, the depth and whether one is fixed (a support)."""
    rows = []
    for i, a in enumerate(objects):
        for b in objects[i + 1:]:
            if a.get("fixed") and b.get("fixed"):
                continue
            depth = aabb_overlap_depth(a["lower"], a["upper"], b["lower"], b["upper"])
            if depth > 0:
                rows.append(dict(a=a["name"], b=b["name"], depth_m=round(depth, 5),
                                 support=bool(a.get("fixed") or b.get("fixed"))))
    return sorted(rows, key=lambda r: -r["depth_m"])


def step0_lines(cell: Path) -> list:
    "The ``--step0`` block of one cell (``probe/step0.json``), one line per object and per overlapping pair."
    out = []
    path = cell / "probe" / "step0.json"
    if not path.exists():
        return out
    for rec in json.loads(path.read_text()):
        head = f"  env {rec['env']} {rec['phase']}"
        if rec.get("error"):
            out.append(f"{head}: ERROR {rec['error']}")
            continue
        for o in rec["objects"]:
            d = o.get("delivered") or {}
            out.append(f"{head} {o['name']:24s} plan->delivered centre {d.get('centre_offset_m')} "
                       f"(|{d.get('centre_offset_norm_m')}| m), size change {d.get('size_change_m')}; "
                       f"contact/rest offset {o.get('contact_offset')}/{o.get('rest_offset')}; ref {o.get('reference')}")
        for pr in rec["pairs"][:8]:
            out.append(f"{head} overlap {pr['a']} x {pr['b']}: {1000 * pr['depth_m']:.1f} mm"
                       f"{' (support)' if pr['support'] else ''}")
    return out


def cell_rows(cell: Path):
    "Report rows of one cell (list of dicts)."
    rows = []
    for f in sorted(cell.glob("run/**/reports/*.csv")):
        rows += list(csv.DictReader(open(f)))
    return rows


def wave_stats(npz: Path) -> dict:
    d = np.load(npz, allow_pickle=True)
    out = dict(objects=0, off_support=0, tipped=0, ejected=0, fell_off_support=0, ejected_envs=[], nonfinite=0,
               moved=0, drift_max_m=0.0,
               ke_max_j_per_kg=0.0, speed_max_mps=0.0, main_disp=None, worst=[])
    if "obj_pos" not in d or d["obj_pos"].size == 0:
        return out
    pos, speed = d["obj_pos"], d["obj_speed"]               # (S, M, 3), (S, M)
    settle = d["settle_pos"] if "settle_pos" in d else pos[0]
    names, envs = d["obj_name"], d["obj_env"]
    roles = d["obj_role"] if "obj_role" in d else np.array([""] * len(names))
    finite = np.isfinite(pos).all((0, 2)) & np.isfinite(speed).all(0)
    out["objects"] = len(names)
    out["nonfinite"] = int((~finite).sum())
    end = pos[-1]
    drop = settle[:, 2] - end[:, 2]
    dist = np.linalg.norm(end - settle, axis=1)
    disp = np.linalg.norm(pos - pos[0], axis=2).max(0)
    peak = np.nan_to_num(speed, nan=np.inf).max(0)
    off = finite & (drop > OFF_SUPPORT_DROP_M)
    tip = np.zeros(len(names), bool)
    if "obj_quat" in d and "settle_quat" in d:
        cos = np.clip((_up(d["obj_quat"][-1]) * _up(d["settle_quat"])).sum(-1), -1, 1)
        tip = finite & (np.degrees(np.arccos(cos)) > TIP_DEG)
    ej, fell = ejection_split(settle[:, 2], pos[:, :, 2], speed, dist, finite)
    run_ids = d["run_ids"] if "run_ids" in d else np.arange(int(envs.max()) + 1)
    out.update(off_support=int(off.sum()), tipped=int(tip.sum()), ejected=int(ej.sum()), fell_off_support=int(fell.sum()),
               ejected_envs=sorted({int(run_ids[e]) for e in envs[ej]}),
               moved=int((finite & (disp > MOVED_M)).sum()),
               drift_max_m=float(np.where(finite, disp, 0).max()),
               speed_max_mps=float(np.where(finite, peak, 0).max()),
               ke_max_j_per_kg=float(0.5 * np.where(finite, peak, 0).max() ** 2))
    main = roles == "main"
    out["main_disp"] = {int(run_ids[e]): float(v) for e, v in zip(envs[main], disp[main])}   # keyed by run id
    for i in np.flatnonzero(off | tip | ej):
        out["worst"].append(dict(env=int(envs[i]), name=str(names[i]), role=str(roles[i]), drop_m=round(float(drop[i]), 3),
                                 dist_m=round(float(dist[i]), 3), peak_mps=round(float(peak[i]), 2),
                                 off=bool(off[i]), tipped=bool(tip[i]), ejected=bool(ej[i]),
                                 fell_off_support=bool(fell[i])))
    return out


def summarise(root: Path) -> list:
    cells = []
    for cell in sorted(p.parent for p in Path(root).glob("*/*/*/s*/*/cmd.txt")):
        preset, policy, kind, seed, task = cell.relative_to(root).parts
        rec = dict(preset=preset, policy=policy, kind=kind, seed=int(seed[1:]), task=task, ok=(cell / "OK").exists(),
                   refused=(cell / "REFUSED").exists())
        rows = cell_rows(cell)
        waves = [wave_stats(f) for f in sorted(cell.glob("probe/wave_*.npz"))]
        rec["envs"] = len(rows)
        rec["faults"] = collections.Counter(r["stage"] for r in rows if r["stage"].startswith("PHYSICS"))
        rec["fault_reasons"] = collections.Counter(r["sim_fault_reason"] for r in rows if r.get("sim_fault_reason"))
        for key in ("objects", "off_support", "tipped", "ejected", "fell_off_support", "nonfinite", "moved"):
            rec[key] = sum(w[key] for w in waves)
        rec["ejected_envs"] = sorted({e for w in waves for e in w["ejected_envs"]})
        for key in ("drift_max_m", "ke_max_j_per_kg", "speed_max_mps"):
            rec[key] = max((w[key] for w in waves), default=None)
        rec["worst"] = [x for w in waves for x in w["worst"]][:12]
        main_disp = {}
        for w in waves:
            main_disp.update(w["main_disp"] or {})
        credited, bad, invalid = collections.Counter(), [], 0
        for r in rows:
            stages = stage_names(r["task_progression_timestamps"])
            run = int(r["run_id"])
            if policy == "push" and main_disp.get(run, 1.0) < PUSH_MIN_M:
                invalid += 1
                continue
            for s in stages:
                credited[s] += 1
            if forbidden(policy, stages):
                bad.append(dict(run=run, stages=stages, last=r["stage"]))
        rec.update(credited=dict(credited), forbidden=bad, push_invalid=invalid,
                   success=sum(float(r["binary_SR"] or 0) for r in rows),
                   main_out_of_scene=sum(r["main_out_of_scene"] == "True" for r in rows),
                   main_tipped=sum(r["main_tipped"] == "True" for r in rows))
        cells.append(rec)
    return cells


def _asset_key(text) -> str:
    "A census or plan asset reference reduced to its asset name (``registry/x`` / a USD path -> ``x``)."
    text = str(text or "").rstrip("/")
    if "/assets/objects/" in text:
        text = text.split("/assets/objects/")[1].split("/")[0]
    return text.rsplit("/", 1)[-1].removesuffix(".usd").removesuffix(".usda").removeprefix("registry/")


def light_assets(census_json: Path) -> dict:
    "{asset name: lightest body kg} of every census asset with a body under the 2 g floor."
    from tooling.physics.value_census import MIN_MASS_KG

    out = {}
    for b in json.loads(Path(census_json).read_text())["bodies"]:
        if b.get("mass_kg") is not None and b["mass_kg"] < MIN_MASS_KG:
            key = _asset_key(b.get("asset"))
            out[key] = min(out.get(key, 1.0), float(b["mass_kg"]))
    return out


def mark_light(cell: Path, rec: dict, light: dict, census_masses: dict, finger_kg=None) -> None:
    "Set ``rec['light']`` (and the lightest body, mass ratios) from the cell's plan journal."
    names, heavy = set(), 0.0
    for f in cell.glob("run/**/plans/*.jsonl"):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            for o in json.loads(line).get("env_spec", {}).get("objects", []):
                if o.get("fixed_base"):
                    continue
                key = _asset_key(o.get("asset") or o.get("usd_path") or "")
                names.add(key)
                heavy = max(heavy, float(o.get("mass_kg") or census_masses.get(key) or 0.0))
    hits = {k: light[k] for k in names if k in light}
    rec["light"] = bool(hits)
    rec["lightest_kg"] = min(hits.values()) if hits else None
    rec["heavy_to_light"] = heavy / rec["lightest_kg"] if hits and heavy else None
    rec["finger_to_light"] = finger_kg / rec["lightest_kg"] if hits and finger_kg else None


def light_split(cells) -> str:
    "A-R7.1: per policy, rates in cells with a body under 2 g against the other cells."
    lines = ["| policy | cells | light | envs | faults / env | off support / objects | ejected / objects | "
             "KE max J/kg | lightest kg | heaviest / lightest |", "|" + "---|" * 10]
    groups = collections.defaultdict(list)
    for c in cells:
        if c["ok"] and "light" in c:
            groups[(c["policy"], c["light"])].append(c)
    for (policy, light), cs in sorted(groups.items()):
        envs, objs = sum(c["envs"] for c in cs), sum(c["objects"] for c in cs)
        faults = sum(sum(c["faults"].values()) for c in cs)
        lightest = min((c["lightest_kg"] for c in cs if c["lightest_kg"]), default=None)
        ratio = max((c["heavy_to_light"] for c in cs if c["heavy_to_light"]), default=None)
        lines.append(f"| {policy} | {len(cs)} | {'yes' if light else 'no'} | {envs} | {faults / max(envs, 1):.4f} | "
                     f"{sum(c['off_support'] for c in cs)} / {objs} | {sum(c['ejected'] for c in cs)} / {objs} | "
                     f"{max((c['ke_max_j_per_kg'] or 0) for c in cs):.3g} | {lightest if lightest is None else f'{lightest:.4f}'} | "
                     f"{'-' if ratio is None else f'{ratio:.0f}'} |")
    return "\n".join(lines)


def table(cells, policy_filter=None) -> str:
    head = ("| preset | policy | kind | seed | task | envs | faults | envs with an ejection | off support / objects | "
            "fell off support | tipped | ejected | drift max mm | KE max J/kg | credited (envs) | forbidden | "
            "push invalid |\n|" + "---|" * 17)
    lines = [head]
    for c in cells:
        if policy_filter and c["policy"] not in policy_filter:
            continue
        if not c["ok"]:
            lines.append(f"| {c['preset']} | {c['policy']} | {c['kind']} | {c['seed']} | {c['task']} | "
                         f"{'REFUSED' if c['refused'] else 'MISSING/FAILED'} |" + " |" * 11)
            continue
        cr = ", ".join(f"{k} {v}" for k, v in sorted(c["credited"].items())) or "-"
        lines.append(f"| {c['preset']} | {c['policy']} | {c['kind']} | {c['seed']} | {c['task']} | {c['envs']} | "
                     f"{sum(c['faults'].values()) or 0}{' ' + dict(c['faults']).__repr__() if c['faults'] else ''} | "
                     f"{len(c['ejected_envs'])} | {c['off_support']} / {c['objects']} | {c['fell_off_support']} | "
                     f"{c['tipped']} | {c['ejected']} | "
                     f"{1000 * (c['drift_max_m'] or 0):.1f} | {c['ke_max_j_per_kg'] or 0:.3g} | {cr} | "
                     f"{len(c['forbidden'])} | {c['push_invalid']} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--light-census", type=Path, help="R2.2 objects.json: split rates by a body under 2 g")
    parser.add_argument("--finger-kg", type=float, help="Robotiq inner-finger link mass for the finger/light ratio")
    parser.add_argument("--step0", action="store_true", help="print the cells' probe/step0.json blocks (A-R35.1)")
    args = parser.parse_args()
    cells = summarise(args.root)
    if args.light_census:
        light = light_assets(args.light_census)
        masses = {}
        for b in json.loads(args.light_census.read_text())["bodies"]:
            key = _asset_key(b.get("asset"))
            masses[key] = max(masses.get(key, 0.0), float(b.get("object_kg") or b.get("mass_kg") or 0.0))
        for c in cells:
            mark_light(args.root / c["preset"] / c["policy"] / c["kind"] / f"s{c['seed']}" / c["task"], c, light, masses,
                       args.finger_kg)
    if args.json:
        args.json.write_text(json.dumps(cells, indent=1, default=dict))
    print(table(cells))
    done = [c for c in cells if c["ok"]]
    print(f"\ncells {len(cells)}, ok {len(done)}; faults {sum(sum(c['faults'].values()) for c in done)}; "
          f"off support {sum(c['off_support'] for c in done)} / {sum(c['objects'] for c in done)} objects; "
          f"ejected {sum(c['ejected'] for c in done)} (envs {sum(len(c['ejected_envs']) for c in done)}); "
          f"fell off support {sum(c['fell_off_support'] for c in done)}; nonfinite {sum(c['nonfinite'] for c in done)}; "
          f"forbidden credit rows {sum(len(c['forbidden']) for c in done)}")
    if args.step0:
        for c in cells:
            lines = step0_lines(args.root / c["preset"] / c["policy"] / c["kind"] / f"s{c['seed']}" / c["task"])
            if lines:
                print(f"\nstep 0: {c['preset']} {c['policy']} {c['kind']} s{c['seed']} {c['task']}\n" + "\n".join(lines))
    if args.light_census:
        print("\nA-R7.1 split: cells with a body under 2 g vs the rest\n" + light_split(cells))


if __name__ == "__main__":
    main()
