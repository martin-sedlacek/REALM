"""R4.3 layout diversity per (task, setting), DROID (host): does every setting draw what its row says, across rollouts?

    uv run python -m tooling.physics.release_layouts --out tmp/r15/layouts [--seeds 1234 2026] [--repeats 25]

The ten twins (the drawers planned through the planner, their execution gate untouched) x every setting, each seed
one evaluation stream as ``realm.eval`` plans it (``layout_diversity.eval_stream``: one generator, rollouts
0..R-1). Per (task, setting, seed):

* ``plans``: distinct plan hashes (``layout_diversity.layout_digest``: the env spec without run id and notes);
* ``layouts``: distinct object layouts (:func:`object_layout`: every object's name, role, model (with the driven
  joint of an articulated one), extent and pose, 1e-4 m / 1e-4 rounded; cameras, lights, instruction and physics
  factors are not layout);
* ``main poses`` and the closest pair of main-object poses (translation m, rotation deg);
* ``min layout distance``: over pairs of rollouts, the largest displacement of an object both share (m), minimised.

Verdict per (task, setting): Default is the twin, one layout by design. A layout setting (:data:`LAYOUT_KINDS`, its
row changes an object) collapses when every rollout has the same object layout. Any other setting must keep
Default's object layout (it does not say it moves one) and draw something (more than one plan hash). Writes
``<out>.json`` and ``<out>.md``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

SEEDS = (1234, 2026)
REPEATS = 25
#: Settings whose row in Tasks-and-Perturbations changes an object (a model, a pose, an extent, a role).
LAYOUT_KINDS = ("V-SC", "SB-NOUN", "SB-VRB", "VB-POSE", "VB-MOBJ", "VSB-NOBJ")
DECIMALS = 4


def _rounded(values) -> tuple:
    return tuple(float(v) for v in np.round(np.asarray(values, float), DECIMALS) + 0.0)


def object_layout(env_spec: dict) -> tuple:
    """Every object of the env spec as (name, role, model and driven joint, extent, position, xyzw with w >= 0), sorted
    by name."""
    rows = []
    for o in env_spec["objects"]:
        q = np.asarray(o["orientation"], float)
        q = q * (1.0 if q[3] > 0 or (q[3] == 0 and q[np.argmax(np.abs(q))] > 0) else -1.0)
        model = o.get("asset") or o.get("usd_path") or json.dumps(o.get("primitive"), sort_keys=True)
        if o.get("articulation"):   # the driven joint is part of the object (SB-NOUN's drawer by location)
            model = f"{model}#{o['articulation'].get('joint')}"
        rows.append((o["name"], o["role"], model, _rounded(o.get("bounding_box") or o.get("native_extent") or ()),
                     _rounded(o["position"]), _rounded(q)))
    return tuple(sorted(rows))


def layout_distance(a: tuple, b: tuple) -> float:
    "The largest displacement (m) of an object two :func:`object_layout` s share; inf when they share none."
    pa, pb = {r[0]: np.asarray(r[4]) for r in a}, {r[0]: np.asarray(r[4]) for r in b}
    common = pa.keys() & pb.keys()
    return max((float(np.linalg.norm(pa[n] - pb[n])) for n in common), default=float("inf"))


def declared(task, kind):
    "The declared refusal of the cell (``twin_matrix.plan_cell``'s), or None."
    from realm.config.shared import COMPATIBILITY_MATRIX, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.planner import load_task_config
    from tooling.common import twin_config

    task_type = load_task_config(twin_config(task))["task_type"]
    if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
        return f"declared {kind}/{task_type} incompatibility"
    if kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]:
        return f"declared verb opt-out for {task_type}"
    return None


def cell(args) -> dict:
    "One (task, kind, seed): the stream's diversity, its object layouts and whether it keeps Default's."
    from tooling.physics.layout_diversity import diversity, eval_stream

    task, kind, seed, repeats = args
    out = dict(task=task, kind=kind, seed=seed)
    reason = declared(task, kind)
    if reason:
        return dict(out, status="refused", reason=reason)
    try:
        specs = eval_stream("DROID", task, kind, repeats, seed)
        default = object_layout(eval_stream("DROID", task, "Default", 1, seed)[0])
    except Exception as exc:  # noqa: BLE001 - an unplannable stream is a row
        return dict(out, status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
    layouts = [object_layout(s) for s in specs]
    d = diversity(specs)
    distance = min((layout_distance(layouts[i], layouts[j]) for i in range(len(layouts))
                    for j in range(i + 1, len(layouts))), default=None)
    return dict(out, status="ok", rollouts=d["episodes"], plans=d["layouts"], layouts=len(set(layouts)),
                main_poses=d["main_poses"], min_translation_m=d["min_translation_m"],
                min_rotation_deg=d["min_rotation_deg"], min_layout_distance_m=distance,
                keeps_default=all(lay == default for lay in layouts))


def verdict(rows) -> tuple:
    "(verdict, flagged) of one (task, kind) over its seeds (see the module docstring)."
    kind = rows[0]["kind"]
    if any(r["status"] == "error" for r in rows):
        return "error", True
    if rows[0]["status"] == "refused":
        return "refused (declared)", False
    if kind == "Default":
        ok = all(r["plans"] == 1 and r["layouts"] == 1 for r in rows)
        return ("one twin layout (by design)" if ok else "Default varies"), not ok
    if kind in LAYOUT_KINDS:
        collapsed = [r["seed"] for r in rows if r["layouts"] == 1]
        if collapsed:
            return f"COLLAPSES to one layout (seed {', '.join(map(str, collapsed))})", True
        return "layouts vary", False
    moved = [r["seed"] for r in rows if not r["keeps_default"]]
    if moved:
        return f"MOVES the layout (seed {', '.join(map(str, moved))})", True
    still = [r["seed"] for r in rows if r["plans"] == 1]
    if still:
        return f"DRAWS NOTHING (one plan, seed {', '.join(map(str, still))})", True
    return "Default's layout, plans vary", False


def run(groups, jobs=1) -> list:
    if jobs <= 1:
        return [cell(g) for g in groups]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(cell, groups, chunksize=2))


def groups(seeds=SEEDS, repeats=REPEATS, tasks=None, kinds=None) -> list:
    from realm.eval import SUPPORTED_TASKS
    from tooling.gallery.cells import kinds as all_kinds

    return [(t, k, s, repeats) for t in (tasks or SUPPORTED_TASKS) for k in (kinds or all_kinds()) for s in seeds]


def merged(results) -> list:
    "One row per (task, kind): the per-seed numbers joined with ' / ', and the verdict."
    by = defaultdict(list)
    for r in results:
        by[r["task"], r["kind"]].append(r)
    out = []
    for (task, kind), rows in by.items():
        text, flagged = verdict(rows)
        out.append(dict(task=task, kind=kind, verdict=text, flagged=flagged, seeds=[r["seed"] for r in rows],
                        rows=rows))
    return out


def markdown(results) -> str:
    rows = merged(results)
    flagged = [r for r in rows if r["flagged"]]
    seeds = sorted({r["seed"] for r in results})

    def joined(r, key, fmt="{}"):
        values = [s.get(key) for s in r["rows"]]
        return " / ".join("" if v is None else fmt.format(v) for v in values)

    lines = ["# Layout diversity per (task, setting), DROID (R4.3)", "",
             f"{len(rows)} (task, setting) pairs, seeds {seeds} (values per seed, in that order), "
             f"{results[0].get('rollouts', '') if results else ''} rollouts per stream; "
             f"{sum(r['verdict'].startswith('refused') for r in rows)} declared refusals; flagged: {len(flagged)}.", "",
             "| task | setting | plans | object layouts | main poses | min main translation (m) | its rotation (deg) "
             "| min layout distance (m) | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["rows"][0]["status"] != "ok":
            lines.append(f"| {r['task']} | {r['kind']} | | | | | | | {r['verdict']} |")
            continue
        lines.append(f"| {r['task']} | {r['kind']} | {joined(r, 'plans')} | {joined(r, 'layouts')} "
                     f"| {joined(r, 'main_poses')} | {joined(r, 'min_translation_m', '{:.4f}')} "
                     f"| {joined(r, 'min_rotation_deg', '{:.1f}')} | {joined(r, 'min_layout_distance_m', '{:.4f}')} "
                     f"| {r['verdict']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output stem: <out>.json, <out>.md")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--kinds", nargs="*")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    results = run(groups(args.seeds, args.repeats, args.tasks, args.kinds), args.jobs)
    rows = merged(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(dict(results=results, merged=rows), indent=1,
                                                         default=float) + "\n")
    text = markdown(results)
    args.out.with_suffix(".md").write_text(text)
    print(text)
    return 1 if any(r["flagged"] for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
