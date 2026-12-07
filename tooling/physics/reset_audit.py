"""P8.4.2 reset audit (host): does any plan already satisfy a stage predicate when the episode starts?

    uv run python -m tooling.physics.reset_audit --out tmp/p8/reset_audit [--jobs 6] [--robots DROID]

The episode starts after the warm-up (``realm.environments.env_logic._start_episode``): every ladder is
cleared there and the per-env reference (main pose, openness) is captured there. For every cell of the twin
matrix (``tooling.physics.twin_matrix.plan_cell``: robot x task x kind x seed, the plan goldens' universe) this
module rebuilds the reset state the plan decides -- planned AABBs and prim origins, the robot's reset posture
from the measured occupancy model (finger points, link surface cells), the planned openness -- and evaluates
each stage of the task's ladder against it, with the margin to its threshold.

Margin convention: metres (or the stage's own unit) the state must still move before the predicate holds;
``> 0``: not satisfied, ``<= 0``: satisfied at reset. A conjunction's margin is its largest shortfall (the
binding term is named), a disjunction's the smaller of its branches.

How each stage is decided (``DECIDED``):

* ``plan``: geometry the plan fixes (positions, extents, the reset posture). Exact up to the settle: objects
  are dropped ``SPAWN_DROP_M`` and settle for ``SETTLE_S``; a body that rolls, tips or slides during the settle
  is not modelled here.
* ``plan-conservative``: contact. The robot is its occupancy boxes' surface cells (``cell_m`` cubes), so a
  positive clearance proves no contact; a clearance at or below zero only says contact is possible.
* ``construction``: relative to the reference captured at the episode start (LIFT_*, ROTATED, PUSH,
  MOVE_JOINT_*): zero displacement by construction, the margin is the threshold itself.
* ``settle``: needs the simulator (a joint's settled position under its drive and gravity).

Writes ``<out>.json`` (one row per cell and stage) and ``<out>.md`` (per robot x task x stage: cells,
satisfied, minimum margin and its cell). Host only; numpy at module scope, realm imported in functions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

DECIDED = ("plan", "plan-conservative", "construction", "settle")


# ------------------------------------------------------------------------------------------------
# reset state
# ------------------------------------------------------------------------------------------------
def _box(obj):
    "(lower, upper, centre) of an ObjectSpec's planned env-frame AABB (the DROID runtime box)."
    from realm.environments.view_setup import planned_aabb

    lower, upper = planned_aabb(obj)
    return np.asarray(lower, float), np.asarray(upper, float), np.asarray(obj.position, float)


def _origin(obj):
    "Env-frame prim origin (the shared engine's object position)."
    from realm.sim.frames import prim_origin

    return np.asarray(prim_origin(obj), float)


def droid_robot(spec):
    "(finger points (2, 3), robot surface points (M, 3), cell size) of the DROID arm at reset, env frame."
    from scipy.spatial.transform import Rotation

    from realm.environments import view_setup

    poses, _, definition = view_setup.droid_link_poses(spec.robot)
    pos = np.array([poses[link][:3, 3] for link in definition.finger_links])
    quat = np.array([Rotation.from_matrix(poses[link][:3, :3]).as_quat() for link in definition.finger_links])
    fingers = definition.finger_points(pos, quat)
    boxes = view_setup.droid_robot_boxes(spec.robot)
    return fingers, boxes, definition


def shared_robot(spec):
    "(finger points (K, 3), robot boxes, finger link names) of a shared robot at its plan's start, DROID env frame."
    from realm.environments import view_setup
    from realm.robots import occupancy
    from realm.robots.registry import shared_profiles

    PROFILES = shared_profiles()

    transfer = spec.transfer
    robot = PROFILES[transfer.robot]()
    start = None if transfer.start is None else np.asarray(transfer.start, float)
    poses, _ = view_setup.shared_link_poses(robot, start)
    shift = -np.asarray(transfer.translation, float)
    links = [link for side in robot.hand_links.values() for link in side[:2]]
    fingers = np.array([poses[link][:3, 3] + shift for link in links])
    boxes = occupancy.translated(view_setup.shared_robot_boxes(robot, start), shift)
    return fingers, boxes, links


def box_clearance(points, cell, lower, upper):
    "Smallest distance (m) from robot surface ``points`` (cubes of side ``cell``) to the box; <= 0: overlap possible."
    if not len(points):
        return float("inf")
    gap = np.maximum(np.maximum(lower - points, points - upper), 0.0)
    return float(np.min(np.linalg.norm(gap, axis=1)) - cell * np.sqrt(3) / 2)


def robot_clearance(boxes, lower, upper, only=None):
    "(clearance, link): the robot link (or one of ``only``) nearest the box."
    from realm.environments.legalize import _robot_points

    best = (float("inf"), None)
    for box in boxes:
        if only is not None and box["name"] not in only:
            continue
        value = box_clearance(_robot_points(box), float(box.get("cell_m", 0.0)), lower, upper)
        best = min(best, (value, box["name"]), key=lambda pair: pair[0])
    return best


def reset_state(plan: dict) -> dict:
    """What the plan decides of the state at the episode start, in the DROID env frame (one env)."""
    from realm.config.shared import DRAWER_TASK_TYPES
    from realm.environments.spec import ScenePlan

    spec = ScenePlan.from_dict(plan).env_specs[0]
    main, target = spec.main_object(), spec.target_object()
    shared = spec.transfer is not None
    if shared:
        fingers, boxes, finger_links = shared_robot(spec)
        # the shared engine's hands: every tracked finger link (two per hand); a grasp is one hand's two
        hands = [finger_links[k:k + 2] for k in range(0, len(finger_links), 2)]
    else:
        fingers, boxes, definition = droid_robot(spec)
        hands = [list(definition.finger_links)]
    lower, upper, centre = _box(main)
    state = dict(task_type=spec.task_type, shared=shared, fingers=fingers, main=main.name,
                 main_lower=lower, main_upper=upper, main_centre=centre, main_origin=_origin(main),
                 main_quat=np.asarray(main.orientation, float))
    state["robot_clearance"], state["robot_link"] = robot_clearance(boxes, lower, upper)
    # a hand grasps with both fingers: its clearance is its farther finger's
    state["hand_clearance"] = [max(robot_clearance(boxes, lower, upper, only={link})[0] for link in hand)
                               for hand in hands]
    if target is not None:
        t_lower, t_upper, t_centre = _box(target)
        state.update(target=target.name, target_lower=t_lower, target_upper=t_upper, target_centre=t_centre,
                     target_origin=_origin(target))
    articulated = main if main.is_articulated else (target if target is not None and target.is_articulated else None)
    if articulated is not None:
        planned = articulated.articulation.get("init_openness")
        state["openness"] = float(planned if planned is not None else (spec.init_joint_openness or 0.0))
    if spec.task_type in DRAWER_TASK_TYPES and not shared:
        # a drawer planned open sticks out of the cabinet's (closed) box: touch is to either
        from tooling.physics.drawer_audit import drawer_boxes, robot_clearance as obb_robot_clearance

        drawer = obb_robot_clearance(boxes, drawer_boxes(main, state["openness"])["drawer"])
        if drawer[0] < state["robot_clearance"]:
            state["robot_clearance"], state["robot_link"] = drawer
    return state


# ------------------------------------------------------------------------------------------------
# stage margins
# ------------------------------------------------------------------------------------------------
def _row(stage, decided, margin, threshold, binding, note=""):
    return dict(stage=stage, decided=decided, margin=float(margin), satisfied=bool(margin <= 0),
                threshold=threshold, binding=binding, note=note)


def _conjunction(terms: dict) -> tuple:
    "(largest shortfall, its term) of a conjunction ``{term: shortfall}``."
    name = max(terms, key=terms.get)
    return terms[name], name


def on_top_terms(mo_lower, centre, t_lower, t_upper, z_tol, margin=0.0) -> dict:
    "predicates.on_top_aabb as shortfalls (m): footprint (shrunk by ``margin``) and level within ``z_tol``."
    footprint = max(np.max(t_lower[:2] + margin - centre[:2]), np.max(centre[:2] - (t_upper[:2] - margin)))
    return dict(on_footprint=float(footprint), on_level=float(abs(mo_lower[2] - t_upper[2]) - z_tol))


def inside_terms(mo_lower, centre, t_lower, t_upper, xy_shrink) -> dict:
    "predicates.inside_aabb as shortfalls (m): footprint shrunk by xy_shrink/2 of its size, bottom below the top, centre above the bottom."
    shrink = 0.5 * xy_shrink * (t_upper - t_lower)[:2]
    footprint = max(np.max(t_lower[:2] + shrink - centre[:2]), np.max(centre[:2] - (t_upper[:2] - shrink)))
    return dict(in_footprint=float(footprint), in_below_top=float(mo_lower[2] - t_upper[2]),
                in_above_bottom=float(t_lower[2] - centre[2]))


def _positions(state):
    "(main, target) positions as the engine's adapter reads them: AABB centres (DROID) or prim origins (shared)."
    key = "origin" if state["shared"] else "centre"
    return state[f"main_{key}"], state.get(f"target_{key}")


def stage_rows(stages, state) -> list:
    """One row per stage of the ladder: the predicate evaluated on the reset state, with its margin."""
    from realm.config.shared import (CONTAINER_WALL_MARGIN, DRAWER_TASK_TYPES, FINGER_CLOSURE_EPS,
                                     FINGER_CLOSURE_FACTOR, INSIDE_XY_SHRINK, JOINT_MOVE_THRESHOLD,
                                     JOINT_STAGE_THRESHOLDS, MOVE_CLOSE_DISTANCE, ON_TOP_Z_TOL,
                                     REACH_BY_TOUCH_TASK_TYPES, REACH_DISTANCE, ROTATED_THRESHOLD,
                                     SWITCH_TOGGLE_FRACTION)
    from realm.environments.ladder import LIFT_THRESHOLDS

    rows = []
    main_pos, target_pos = _positions(state)
    touch = state["robot_clearance"]
    for stage in stages:
        if stage == "REACH":
            reach = float(np.min(np.linalg.norm(state["fingers"] - main_pos, axis=1)) - REACH_DISTANCE)
            if state["task_type"] in REACH_BY_TOUCH_TASK_TYPES:
                rows.append(_row(stage, "plan-conservative", touch, "contact", "touch"))
            else:
                margin = min(reach, touch)
                rows.append(_row(stage, "plan", margin, f"finger within {REACH_DISTANCE} m, or contact",
                                 "finger_distance" if reach <= touch else "touch",
                                 f"finger distance shortfall {reach:.3f} m, robot clearance {touch:.3f} m "
                                 f"({state['robot_link']})"))
        elif stage == "TOUCH":
            rows.append(_row(stage, "plan-conservative", touch, "contact", state["robot_link"]))
        elif stage in ("GRASP", "GRASP_BOTH"):
            hands = state["hand_clearance"]
            if state["shared"]:
                margin = max(hands) if stage == "GRASP_BOTH" else min(hands)
                rows.append(_row(stage, "plan-conservative", margin, "both fingers of a hand in contact",
                                 "finger_contact"))
            else:
                # the warm-up ends on an open command: closure ~0 against FINGER_CLOSURE_FACTOR
                closure = FINGER_CLOSURE_FACTOR + FINGER_CLOSURE_EPS
                margin = max(hands[0], closure)
                rows.append(_row(stage, "construction", margin, f"both fingers + closure > {closure:g}",
                                 "closure (gripper open at the episode start)",
                                 f"finger clearance {hands[0]:.3f} m; closure in units of the stroke"))
        elif stage in LIFT_THRESHOLDS:
            distance, lift = LIFT_THRESHOLDS[stage]
            rows.append(_row(stage, "construction", lift, f"dz > {lift}, |d| > {distance}, grasped", "dz",
                             "reference captured at the episode start"))
        elif stage == "ROTATED":
            rows.append(_row(stage, "construction", ROTATED_THRESHOLD, f"|heading change| > {ROTATED_THRESHOLD} rad",
                             "heading", "reference captured at the episode start"))
        elif stage == "MOVE_CLOSE":
            margin = float(np.linalg.norm(main_pos - target_pos) - MOVE_CLOSE_DISTANCE)
            rows.append(_row(stage, "plan", margin, f"|main - target| < {MOVE_CLOSE_DISTANCE} m", "distance",
                             "prim origins" if state["shared"] else "AABB centres"))
        elif stage in ("PLACE_INTO", "PLACE_ONTO"):
            mo_lower, centre = state["main_lower"], state["main_centre"]
            t_lower, t_upper = state["target_lower"], state["target_upper"]
            if stage == "PLACE_ONTO":
                margin, binding = _conjunction(on_top_terms(mo_lower, centre, t_lower, t_upper, ON_TOP_Z_TOL))
            else:
                on = _conjunction(on_top_terms(mo_lower, centre, t_lower, t_upper, ON_TOP_Z_TOL))
                inside = _conjunction(inside_terms(mo_lower, centre, t_lower, t_upper, INSIDE_XY_SHRINK))
                margin, binding = min(on, inside)
            rows.append(_row(stage, "plan", margin, "on top of or inside the target box, released", binding,
                             f"wall margin {CONTAINER_WALL_MARGIN} m applies only under place_check: on"))
        elif stage == "TOUCH_AND_MOVE_JOINT" and state["task_type"] in DRAWER_TASK_TYPES:
            # the reference openness is the planned one (construction): the delta at the episode start is zero
            if state["task_type"] == "open_drawer":
                rows.append(_row(stage, "plan-conservative", touch, f"contact, closed by < {JOINT_MOVE_THRESHOLD}",
                                 "touch", "no motion needed: delta 0 < threshold (the 1.x rule)"))
            else:
                margin, binding = _conjunction(dict(touch=touch, closed_by=JOINT_MOVE_THRESHOLD))
                rows.append(_row(stage, "construction", margin, f"contact, closed by > {JOINT_MOVE_THRESHOLD}",
                                 binding, "reference openness captured at the episode start"))
        elif stage in JOINT_STAGE_THRESHOLDS:
            op, threshold = JOINT_STAGE_THRESHOLDS[stage]
            openness = state.get("openness", 0.0)
            rows.append(_row(stage, "settle", threshold - openness if op == ">" else openness - threshold,
                             f"openness {op} {threshold}", "openness",
                             f"planned openness {openness:g}; the settled joint needs the simulator"))
        elif stage == "TOGGLED_ON":
            openness = state.get("openness", 0.0)
            rows.append(_row(stage, "settle", SWITCH_TOGGLE_FRACTION - openness,
                             f"openness > {SWITCH_TOGGLE_FRACTION}", "openness",
                             f"planned openness {openness:g}; the settled joint needs the simulator"))
        else:
            rows.append(_row(stage, "settle", float("nan"), "", "", "no host rule for this stage"))
    return rows


def ladder_credit(rows) -> int:
    "Stages the ladder would credit on its first update from this state: the satisfied prefix."
    count = 0
    for row in rows:
        if not row["satisfied"]:
            break
        count += 1
    return count


# ------------------------------------------------------------------------------------------------
# the matrix
# ------------------------------------------------------------------------------------------------
def audit_plan(plan: dict) -> dict:
    "Every stage of the plan's ladder on its reset state; ``credited``: the ladder's satisfied prefix."
    from realm.environments.ladder import stage_lists

    state = reset_state(plan)
    stages = stage_lists()[state["task_type"]]
    rows = stage_rows(stages, state)
    return dict(task_type=state["task_type"], stages=rows, credited=ladder_credit(rows))


def audit_cell(cell) -> dict:
    from tooling.physics.twin_matrix import plan_cell

    robot, task, kind, seed = cell
    row = plan_cell(robot, task, kind, seed)
    out = dict(key=row["key"], robot=robot, task=task, kind=kind, seed=seed, status=row["status"])
    if row["status"] != "ready":
        return dict(out, reason=row.get("reason", ""))
    try:
        return dict(out, **audit_plan(row["plan"]))
    except Exception as exc:  # an audit failure is a result, not a crash of the run
        return dict(out, status="audit_error", reason=f"{type(exc).__name__}: {exc}")


def universe(robots=None, seeds=None):
    from tooling.gallery.cells import kinds, tasks
    from tooling.physics.twin_matrix import ROBOTS, SEEDS

    from tooling.common import twin_tasks

    return [(r, t, k, s) for r in (robots or ROBOTS) for t in twin_tasks(r, tasks(parked=())[0]) for k in kinds()
            for s in (seeds or SEEDS)]


def run(cells, jobs=1) -> list:
    if jobs <= 1:
        return [audit_cell(c) for c in cells]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(audit_cell, cells, chunksize=4))


def summarise(results) -> list:
    "Per robot x task x stage: cells, satisfied, decided, minimum margin and the cell that has it."
    groups = defaultdict(list)
    for res in results:
        for row in res.get("stages", ()):
            groups[res["robot"], res["task"], row["stage"]].append((row, res["key"]))
    out = []
    for (robot, task, stage), items in groups.items():
        row, key = min(items, key=lambda item: item[0]["margin"])
        out.append(dict(robot=robot, task=task, stage=stage, cells=len(items),
                        satisfied=sum(r["satisfied"] for r, _ in items), decided=row["decided"],
                        min_margin=row["margin"], binding=row["binding"], cell=key))
    return out


def markdown(summary, results) -> str:
    statuses = defaultdict(int)
    for res in results:
        statuses[res["status"]] += 1
    credited = [res for res in results if res.get("credited")]
    lines = [f"cells: {dict(statuses)}; cells with a stage credited at reset: {len(credited)}", "",
             "| robot | task | stage | decided | cells | satisfied | min margin | binding | cell |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['robot']} | {s['task']} | {s['stage']} | {s['decided']} | {s['cells']} | {s['satisfied']} "
                     f"| {s['min_margin']:.3f} | {s['binding']} | `{s['cell']}` |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output stem: <out>.json, <out>.md")
    parser.add_argument("--robots", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    results = run(universe(args.robots, args.seeds), args.jobs)
    summary = summarise(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(dict(results=results, summary=summary), indent=1,
                                                         default=float) + "\n")
    text = markdown(summary, results)
    args.out.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
