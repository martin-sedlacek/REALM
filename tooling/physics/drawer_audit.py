"""R1.1 drawer reset audit (host): reset geometry, robot clearance and the stage margins of both drawer twins.

    uv run python -m tooling.physics.drawer_audit --out tmp/r15/drawer_audit [--seeds 1234 2026] [--repeats 25]

For ``REALM_DROID10_TWIN/open_drawer`` and ``close_drawer`` under every ready setting (the declared refusals are
listed, not planned), each seed plans rollouts ``0..repeats-1`` on one generator through the planner itself
(``layout_diversity.plan_one``: the execution gate of ``realm.environments.availability`` is not on that path and is
left in place). Per rollout:

* reset geometry: ``reset_geometry.pair_rows`` over the twin's bodies plus the driven drawer, measured from the
  cabinet USD (:func:`drawer_geometry`): its body box at the planned openness (judged against the robot and every
  dynamic body) and its swept travel box from closed to fully open (judged against dynamic bodies: a distractor
  there blocks the drawer). A pair deeper than ``reset_geometry.TOLERANCE_M`` (1 mm) is a violation;
* clearance (m) of the robot's start pose, its occupancy surface cubes, to the cabinet, the drawer at its
  planned openness, the drawer's travel box and the cut table (the twin's support, built with its top under the
  cabinet): > 0 proves the start pose clear;
* stages: ``reset_audit.stage_rows`` of the task's ladder on the reset state, with the drawer in the robot's touch
  clearance; the margin to each threshold (``JOINT_MOVE_THRESHOLD``, ``OPEN_JOINT_*``, ``CLOSE_JOINT_*`` in
  openness fractions) at the end of the warm-up, where the reference openness is the planned one.

The openness at the end of the warm-up is the planned one: the joint has no drive stiffness (``stiffness: 0``), so
nothing on the host moves it; that it stays there through the settle is a GPU check (R1.3). Writes ``<out>.json``
and ``<out>.md``. Host only; numpy at module scope, realm and pxr imported in functions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

TASKS = ("open_drawer", "close_drawer")
SEEDS = (1234, 2026)
REPEATS = 25
#: Clearances reported per rollout: the robot to each named box.
CLEARANCES = ("cabinet", "drawer", "travel", "table")


# ------------------------------------------------------------------------------------------------
# the drawer, from the cabinet USD
# ------------------------------------------------------------------------------------------------
def _usd(path: str) -> str:
    from realm.paths import REPO_ROOT

    return path.replace("${REALM_REPO}", str(REPO_ROOT))


@lru_cache(maxsize=8)
def drawer_geometry(usd_path: str, joint: str) -> dict:
    """The prismatic ``joint``'s drawer in the frame of the opened cabinet file (where ``native_origin_offset`` is
    measured): its body's closed box (``lower``, ``upper``), the travel per metre of joint position (``axis``) and
    the joint's limits (m)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from realm.assets.usd_kinematics import link_poses

    path = _usd(usd_path)
    stage = Usd.Stage.Open(path)
    prim = next(p for p in stage.Traverse() if p.GetName() == joint and p.IsA(UsdPhysics.PrismaticJoint))
    spec = UsdPhysics.PrismaticJoint(prim)
    child = stage.GetPrimAtPath(spec.GetBody1Rel().GetTargets()[0])
    parent = stage.GetPrimAtPath(spec.GetBody0Rel().GetTargets()[0])
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(child).ComputeAlignedRange()
    lower, upper = float(spec.GetLowerLimitAttr().Get()), float(spec.GetUpperLimitAttr().Get())
    # the child's origin in the parent's frame at the two limits, then into the file's frame
    name = child.GetName()
    at = [link_poses(path, {joint: q})[name][:3, 3] for q in (lower, upper)]
    world = UsdGeom.XformCache().GetLocalToWorldTransform(parent)
    a, b = (np.array(world.Transform(Gf.Vec3d(*map(float, p)))) for p in at)
    return dict(lower_m=lower, upper_m=upper, axis=(b - a) / (upper - lower), body=name,
                box=(np.array(box.GetMin(), float), np.array(box.GetMax(), float)))


def _env_box(obj, lower, upper):
    "Env-frame oriented box ``(centre, R, half)`` of an asset-frame box of ``obj`` (its AABB-centre convention)."
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_quat(obj.orientation).as_matrix()
    scale = np.asarray(obj.scale, float)
    offset = np.asarray(obj.native_origin_offset or (0.0, 0.0, 0.0), float)
    centre = np.asarray(obj.position, float) + rot @ (scale * ((lower + upper) / 2 - offset))
    return centre, rot, scale * (upper - lower) / 2


def drawer_boxes(obj, openness: float) -> dict:
    """The driven drawer of an articulated ``ObjectSpec`` as env-frame oriented boxes: ``drawer`` at ``openness``
    (fraction of the joint range) and ``travel``, the box swept from closed to fully open; with the joint facts."""
    geo = drawer_geometry(obj.usd_path, obj.articulation["joint"])
    lo, hi = geo["box"]
    span = geo["upper_m"] - geo["lower_m"]

    def shifted(fraction):
        d = geo["axis"] * (geo["lower_m"] + fraction * span)
        return lo + d, hi + d

    closed, full = shifted(0.0), shifted(1.0)
    return dict(drawer=_env_box(obj, *shifted(openness)),
                travel=_env_box(obj, np.minimum(closed[0], full[0]), np.maximum(closed[1], full[1])),
                out_m=float(openness * span), joint=obj.articulation["joint"], range_m=span)


# ------------------------------------------------------------------------------------------------
# clearances
# ------------------------------------------------------------------------------------------------
def obb_clearance(points, cell, part) -> float:
    "Smallest distance (m) from robot surface cubes ``points`` (side ``cell``) to the box ``part``; <= 0: overlap."
    centre, rot, half = part
    if not len(points):
        return float("inf")
    local = np.abs((np.asarray(points, float) - centre) @ rot)
    gap = np.maximum(local - half, 0.0)
    return float(np.min(np.linalg.norm(gap, axis=1)) - cell * np.sqrt(3) / 2)


def robot_clearance(boxes, part) -> tuple:
    "(clearance, link) of the robot link nearest ``part`` (every link of the occupancy model, welded ones too)."
    from realm.environments.legalize import _robot_points

    best = (float("inf"), None)
    for box in boxes:
        value = obb_clearance(_robot_points(box), float(box.get("cell_m", 0.0)), part)
        if value < best[0]:
            best = (value, box["name"])
    return best


def _part(obj):
    from scipy.spatial.transform import Rotation

    return (np.asarray(obj.position, float), Rotation.from_quat(obj.orientation).as_matrix(),
            np.asarray(obj.extent, float) / 2)


# ------------------------------------------------------------------------------------------------
# one rollout
# ------------------------------------------------------------------------------------------------
def audit_plan(plan: dict) -> dict:
    """Reset geometry, clearances and stage margins of a one-env drawer plan (``ScenePlan.to_dict``)."""
    from realm.environments.ladder import stage_lists
    from realm.environments.spec import ScenePlan
    from tooling.physics import reset_audit, reset_geometry

    spec = ScenePlan.from_dict(plan).env_specs[0]
    main = spec.main_object()
    openness = float(main.articulation.get("init_openness", spec.init_joint_openness or 0.0))
    drawer = drawer_boxes(main, openness)
    bodies = reset_geometry.twin_bodies(plan["env_specs"][0], "DROID")
    bodies.append(reset_geometry.body("drawer@reset", "static", [drawer["drawer"]]))
    travel = reset_geometry.body("drawer:travel", "static", [drawer["travel"]])
    rows = reset_geometry.pair_rows(bodies)
    rows += [r for r in reset_geometry.pair_rows([travel] + [b for b in bodies if b["kind"] == "dynamic"])
             if r["a"] == "drawer:travel" or r["b"] == "drawer:travel"]
    _, boxes, _ = reset_audit.droid_robot(spec)
    support = next(o for o in spec.objects if o.role == "surface")
    parts = dict(cabinet=_part(main), drawer=drawer["drawer"], travel=drawer["travel"], table=_part(support))
    clear = {name: robot_clearance(boxes, part) for name, part in parts.items()}
    distractors = [b for b in bodies if b["kind"] == "dynamic"]
    travel_gap = min((-reset_geometry.sat_depth(drawer["travel"], p) for b in distractors for p in b["parts"]),
                     default=None)
    moved = layout_moves(spec)
    state = reset_audit.reset_state(plan)   # touch: the robot to the cabinet's box or the drawer at reset
    stages = reset_audit.stage_rows(stage_lists()[spec.task_type], state)
    return dict(task_type=spec.task_type, openness=openness, out_m=drawer["out_m"], joint=drawer["joint"],
                range_m=drawer["range_m"], violations=[r for r in rows if r["exception"] is None],
                excepted=[r for r in rows if r["exception"] is not None],
                clearance={k: dict(m=v[0], link=v[1]) for k, v in clear.items()},
                distractor_travel_gap=travel_gap, distractors=len(distractors), layout_moves=moved, stages=stages,
                credited=reset_audit.ladder_credit(stages))


def layout_moves(spec) -> list:
    """The layout rules (``layout_rules.legalize``, both stages, in order) applied again to the planned ``spec``: the
    objects they would still move or turn (> 1e-9), or the rule's refusal. A legal plan is a fixed point: []."""
    import copy

    from realm.environments.layout_rules import AUTHORED, PERTURBED, legalize
    from realm.placement import PlacementError

    again = copy.deepcopy(spec)
    try:
        legalize(again, AUTHORED)
        legalize(again, PERTURBED)
    except PlacementError as exc:
        return [f"PlacementError: {exc}"[:200]]
    before = {o.name: (o.position, o.orientation) for o in spec.objects}
    return [o.name for o in again.objects if o.name not in before
            or not np.allclose(before[o.name][0], o.position, atol=1e-9, rtol=0)
            or not np.allclose(before[o.name][1], o.orientation, atol=1e-9, rtol=0)]


def cells(seeds=SEEDS) -> list:
    "Every (task, kind, seed) of the drawers, refused kinds included (they are reported, not planned)."
    from tooling.gallery.cells import kinds

    return [(task, kind, seed) for task in TASKS for kind in kinds() for seed in seeds]


def audit_cell(args) -> dict:
    "One (task, kind, seed): rollouts 0..repeats-1 on one generator; a declared refusal is a row with its reason."
    from realm.config.shared import UNSUPPORTED_BY_PERTURBATION
    from tooling.physics.layout_diversity import plan_one

    task, kind, seed, repeats = args
    cell = dict(task=task, kind=kind, seed=seed)
    if task in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
        return dict(cell, status="refused", reason=f"declared {kind}/{task} incompatibility")
    rng = np.random.default_rng(seed)
    try:
        runs = [audit_plan(plan_one("DROID", task, kind, rng, run_id, seed)) for run_id in range(repeats)]
    except Exception as exc:  # noqa: BLE001 - a planning failure is a row, not a crash of the audit
        return dict(cell, status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
    return dict(cell, status="ok", **summarise_runs(runs))


def summarise_runs(runs) -> dict:
    "Per cell: violations, the smallest clearance per box, the distractor gap and per stage the smallest margin."
    clear = {k: min((r["clearance"][k] for r in runs), key=lambda c: c["m"]) for k in CLEARANCES}
    gaps = [r["distractor_travel_gap"] for r in runs if r["distractor_travel_gap"] is not None]
    stages = {}
    for k, row in enumerate(runs[0]["stages"]):
        rows = [r["stages"][k] for r in runs]
        worst = min(rows, key=lambda s: s["margin"])
        stages[row["stage"]] = dict(min_margin=worst["margin"], satisfied=sum(s["satisfied"] for s in rows),
                                    decided=worst["decided"], binding=worst["binding"], threshold=worst["threshold"])
    return dict(rollouts=len(runs), violations=sum(len(r["violations"]) for r in runs),
                layout_moves=sorted({m for r in runs for m in r["layout_moves"]}),
                worst=max((v for r in runs for v in r["violations"]), key=lambda v: v["depth"], default=None),
                excepted=sum(len(r["excepted"]) for r in runs), clearance=clear,
                distractor_travel_gap=min(gaps) if gaps else None, credited=max(r["credited"] for r in runs),
                openness=sorted({round(r["openness"], 6) for r in runs}), out_m=max(r["out_m"] for r in runs),
                joint=runs[0]["joint"], range_m=runs[0]["range_m"], stages=stages)


def run(groups, jobs=1) -> list:
    if jobs <= 1:
        return [audit_cell(g) for g in groups]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(audit_cell, groups))


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def _merge(results) -> list:
    "One row per (task, kind) over its seeds: sums and minima."
    groups = defaultdict(list)
    for r in results:
        groups[r["task"], r["kind"]].append(r)
    out = []
    for (task, kind), rows in groups.items():
        ok = [r for r in rows if r["status"] == "ok"]
        if len(ok) != len(rows):
            out.append(dict(task=task, kind=kind, status=rows[0]["status"], reason=rows[0].get("reason", ""),
                            seeds=[r["seed"] for r in rows]))
            continue
        clear = {k: min((r["clearance"][k] for r in ok), key=lambda c: c["m"]) for k in CLEARANCES}
        gaps = [r["distractor_travel_gap"] for r in ok if r["distractor_travel_gap"] is not None]
        stages = {s: min((r["stages"][s] for r in ok), key=lambda v: v["min_margin"]) for s in ok[0]["stages"]}
        for s in stages:
            stages[s] = dict(stages[s], satisfied=sum(r["stages"][s]["satisfied"] for r in ok))
        out.append(dict(task=task, kind=kind, status="ok", seeds=[r["seed"] for r in ok],
                        rollouts=sum(r["rollouts"] for r in ok), violations=sum(r["violations"] for r in ok),
                        excepted=sum(r["excepted"] for r in ok), clearance=clear,
                        layout_moves=sorted({m for r in ok for m in r["layout_moves"]}),
                        distractor_travel_gap=min(gaps) if gaps else None, credited=max(r["credited"] for r in ok),
                        openness=sorted({o for r in ok for o in r["openness"]}), out_m=max(r["out_m"] for r in ok),
                        stages=stages))
    return out


def markdown(results) -> str:
    rows = _merge(results)
    ok = [r for r in rows if r["status"] == "ok"]
    lines = ["# Drawer reset audit (R1.1)", "",
             f"{len(ok)} ready (task, setting) pairs, {sum(r['rollouts'] for r in ok)} rollouts (seeds "
             f"{sorted({s for r in ok for s in r['seeds']})}); {sum(r['violations'] for r in ok)} pairs over 1 mm, "
             f"{sum(r['excepted'] for r in ok)} excepted; stages credited at reset in "
             f"{sum(r['credited'] > 0 for r in ok)} pairs.", "",
             "## Reset geometry and the robot's start pose", "",
             "Clearance (m, smallest over the rollouts) of the robot's start pose to each box, and the nearest link; "
             "`distractor - travel`: the smallest gap of a V-SC distractor to the drawer's swept travel box.", "",
             "`layout rules`: what re-applying the layout rules (both stages) to the plan would still move (none: the "
             "plan is their fixed point).", "",
             "| task | setting | rollouts | pairs > 1 mm | layout rules | cabinet | drawer at reset | drawer travel "
             "| cut table | distractor - travel |", "|---|---|---|---|---|---|---|---|---|---|"]

    def c(v):
        return f"{v['m']:.3f} ({v['link']})"

    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['task']} | {r['kind']} | {r['status']}: {r['reason']} | | | | | | | |")
            continue
        gap = "" if r["distractor_travel_gap"] is None else f"{r['distractor_travel_gap']:.3f}"
        cl = r["clearance"]
        moves = ", ".join(r["layout_moves"]) or "none"
        lines.append(f"| {r['task']} | {r['kind']} | {r['rollouts']} | {r['violations']} | {moves} | {c(cl['cabinet'])} "
                     f"| {c(cl['drawer'])} | {c(cl['travel'])} | {c(cl['table'])} | {gap} |")
    lines += ["", "## Stages at the end of the warm-up", "",
              "Smallest margin over every rollout and ready setting (> 0: not satisfied; metres for the touch terms, "
              "openness fractions for the joint terms), and in how many rollouts the stage held.", ""]
    for task in TASKS:
        mine = [r for r in ok if r["task"] == task]
        if not mine:
            continue
        stages = {}
        for r in mine:
            for s, v in r["stages"].items():
                cur = stages.get(s)
                stages[s] = (v | dict(kind=r["kind"], satisfied=v["satisfied"] + (cur["satisfied"] if cur else 0))
                             if cur is None or v["min_margin"] < cur["min_margin"]
                             else dict(cur, satisfied=cur["satisfied"] + v["satisfied"]))
        openness = sorted({o for r in mine for o in r["openness"]})
        lines += [f"### {task}", "", f"Planned openness at reset: {openness} (drawer out by at most "
                  f"{max(r['out_m'] for r in mine) * 1000:.0f} mm); rollouts: {sum(r['rollouts'] for r in mine)}.", "",
                  "| stage | threshold | decided | min margin | binding | setting | held at reset |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {s} | {v['threshold']} | {v['decided']} | {v['min_margin']:.3f} | {v['binding']} | {v['kind']} "
                  f"| {v['satisfied']} |" for s, v in stages.items()]
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output stem: <out>.json, <out>.md")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    results = run([(*c, args.repeats) for c in cells(args.seeds)], args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(dict(cells=results, merged=_merge(results)), indent=1,
                                                         default=float) + "\n")
    text = markdown(results)
    args.out.with_suffix(".md").write_text(text)
    print(text)
    ok = [r for r in results if r["status"] == "ok"]
    bad = sum(r["violations"] + len(r["layout_moves"]) for r in ok) + sum(r["credited"] > 0 for r in ok)
    bad += sum(min(r["clearance"][k]["m"] for k in ("cabinet", "drawer", "table")) <= 0 for r in ok)
    return 1 if bad or any(r["status"] == "error" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
