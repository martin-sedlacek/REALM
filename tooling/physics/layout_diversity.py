"""P8.4.4 layout diversity (host): how many different layouts do a cell's episodes see?

    uv run python -m tooling.physics.layout_diversity --out tmp/p8/layout_diversity [--jobs 6] [--repeats 25]

Two samples per robot x task x kind of the twin matrix:

* ``matrix``: the twin matrix's seeds (``twin_matrix.SEEDS``, run id 0 each), the plans the goldens pin;
* ``eval``: one evaluation stream as ``realm.eval`` / ``realm.shared_eval`` plan it: one generator seeded with
  ``DEFAULT_SEED``, ``--repeats`` rollouts in order (run ids 0..R-1). Every env draws its own task stream from
  that generator (``planner.build_plan``: one draw per env), so planning one env per call gives the plans a wave
  of any width gives (asserted for DROID on the first wave by ``tests/test_layout_diversity.py``).

Per sample: distinct layout hashes (:func:`layout_digest`: the env spec without its run id and notes), distinct
main-object poses (position rounded to 1 mm, orientation to 1e-3), and the minimum pairwise main-object
translation (m) and rotation (deg) over the episodes. Writes ``<out>.json`` and ``<out>.md``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

#: Run-specific fields of an env spec that are not layout: the run id (extras) and free-text notes.
NOT_LAYOUT = ("notes",)
NOT_LAYOUT_EXTRAS = ("run_id",)


def layout_digest(env_spec: dict) -> str:
    "sha256 of the env spec dict without :data:`NOT_LAYOUT` fields and :data:`NOT_LAYOUT_EXTRAS` extras."
    spec = {k: v for k, v in env_spec.items() if k not in NOT_LAYOUT}
    spec["extras"] = {k: v for k, v in (env_spec.get("extras") or {}).items() if k not in NOT_LAYOUT_EXTRAS}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main_pose(env_spec: dict) -> tuple:
    "(position (3,), xyzw (4,)) of the main object."
    main = next(o for o in env_spec["objects"] if o["role"] == "main")
    return np.asarray(main["position"], float), np.asarray(main["orientation"], float)


def rotation_deg(q0, q1) -> float:
    "Angle (deg) between two xyzw orientations."
    dot = abs(float(np.dot(q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1))))
    return float(np.degrees(2 * np.arccos(min(1.0, dot))))


def diversity(env_specs: list) -> dict:
    "Distinct layouts and main poses, and the closest pair of main poses, over ``env_specs`` (dicts)."
    poses = [main_pose(spec) for spec in env_specs]
    keys = {(tuple(np.round(p, 3)), tuple(np.round(q * np.sign(q[np.argmax(np.abs(q))]), 3))) for p, q in poses}
    out = dict(episodes=len(env_specs), layouts=len({layout_digest(s) for s in env_specs}), main_poses=len(keys),
               min_translation_m=None, min_rotation_deg=None, closest_pair=None)
    best = None
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            d = float(np.linalg.norm(poses[i][0] - poses[j][0]))
            a = rotation_deg(poses[i][1], poses[j][1])
            if best is None or (d, a) < best[:2]:
                best = (d, a, (i, j))
    if best is not None:
        out.update(min_translation_m=best[0], min_rotation_deg=best[1], closest_pair=list(best[2]))
    return out


def plan_one(robot, task, kind, rng, run_id, seed) -> dict:
    """The one-env plan dict of the cell, run ``run_id``, drawn from ``rng`` as the robot's evaluation driver does
    (DROID: ``ScenePlan.to_dict``; the planner itself, so a parked task plans too)."""
    from realm.environments.planner import build_plan, default_background
    from tooling.common import twin_background, twin_config

    cfg = twin_config(task)
    if robot == "DROID":
        plan = build_plan(cfg, kind, 1, rng, seed=seed, run_ids=[run_id])
        for spec in plan.env_specs:
            spec.extras.setdefault("background", default_background(cfg))
        return plan.to_dict()
    from realm.environments.shared_planner import build_plan as shared_plan
    from realm.robots.registry import shared_profiles

    PROFILES = shared_profiles()

    return shared_plan(cfg, PROFILES[robot](), rng, [run_id], kind, twin_background(task), seed=seed)


def plan_env(robot, task, kind, rng, run_id, seed):
    "One env's spec dict of the cell, run ``run_id``, drawn from ``rng`` as the robot's evaluation driver does."
    return plan_one(robot, task, kind, rng, run_id, seed)["env_specs"][0]


def eval_stream(robot, task, kind, repeats, seed):
    "The env specs of one evaluation of the cell: one generator, rollouts 0..repeats-1 in order."
    rng = np.random.default_rng(seed)
    return [plan_env(robot, task, kind, rng, run_id, seed) for run_id in range(repeats)]


def matrix_specs(robot, task, kind):
    "The twin matrix's plans of the cell (one per seed), ready ones only."
    from tooling.physics.twin_matrix import SEEDS, plan_cell

    rows = [plan_cell(robot, task, kind, seed) for seed in SEEDS]
    return [row["plan"]["env_specs"][0] for row in rows if row["status"] == "ready"]


def audit_group(args) -> dict:
    robot, task, kind, repeats, seed = args
    out = dict(robot=robot, task=task, kind=kind)
    try:
        out["matrix"] = diversity(matrix_specs(robot, task, kind))
        out["eval"] = diversity(eval_stream(robot, task, kind, repeats, seed)) if repeats else None
        out["status"] = "ok"
    except Exception as exc:  # a refused cell (UnsupportedCell, declared incompatibility) is reported as such
        out.update(status="refused", reason=f"{type(exc).__name__}: {exc}"[:300])
    return out


def run(robots=None, repeats=25, seed=None, jobs=1) -> list:
    from realm.config.shared import DEFAULT_SEED
    from tooling.gallery.cells import kinds, tasks
    from tooling.physics.twin_matrix import ROBOTS

    seed = DEFAULT_SEED if seed is None else seed
    from tooling.common import twin_tasks

    groups = [(r, t, k, repeats, seed) for r in (robots or ROBOTS) for t in twin_tasks(r, tasks(parked=())[0])
              for k in kinds()]
    if jobs <= 1:
        return [audit_group(g) for g in groups]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(audit_group, groups, chunksize=2))


def markdown(results) -> str:
    "Per task x kind: DROID's numbers, then the lowest over the shared robots."
    lines = ["| task | kind | robot | matrix layouts / main poses | eval episodes | eval layouts | eval main poses "
             "| eval min translation (m) | eval min rotation of that pair (deg) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["status"] != "ok":
            lines.append(f"| {r['task']} | {r['kind']} | {r['robot']} | refused | | | | | |")
            continue
        m, e = r["matrix"], r["eval"] or {}
        trans = "" if e.get("min_translation_m") is None else f"{e['min_translation_m']:.4f}"
        rot = "" if e.get("min_rotation_deg") is None else f"{e['min_rotation_deg']:.1f}"
        lines.append(f"| {r['task']} | {r['kind']} | {r['robot']} | {m['layouts']} / {m['main_poses']} "
                     f"| {e.get('episodes', '')} | {e.get('layouts', '')} | {e.get('main_poses', '')} | {trans} | {rot} |")
    return "\n".join(lines) + "\n"


def flags(results, min_translation=0.01, min_rotation=5.0) -> list:
    "Cells whose evaluation repeats a layout or a main pose, or has two main poses closer than both bounds."
    out = []
    for r in results:
        e = r.get("eval")
        if r["status"] != "ok" or not e:
            continue
        close = (e["min_translation_m"] is not None and e["min_translation_m"] < min_translation
                 and e["min_rotation_deg"] < min_rotation)
        if e["layouts"] < e["episodes"] or e["main_poses"] < e["episodes"] or close:
            out.append(dict(robot=r["robot"], task=r["task"], kind=r["kind"], **e))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robots", nargs="+")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--seed", type=int, default=None, help="evaluation seed (default DEFAULT_SEED)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    results = run(args.robots, args.repeats, args.seed, args.jobs)
    flagged = flags(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(dict(results=results, flags=flagged), indent=1) + "\n")
    text = markdown(results)
    counts = defaultdict(int)
    for r in results:
        counts[r["status"]] += 1
    text += f"\n{dict(counts)}; flagged (repeated layout or main pose, or a pair < 1 cm and < 5 deg): {len(flagged)}\n"
    args.out.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
