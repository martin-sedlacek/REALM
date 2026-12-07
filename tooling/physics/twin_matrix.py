"""Prepare and execute the twin matrix on an existing allocation, one cell at a time.

    uv run python -m tooling.physics.twin_matrix prepare --out tmp/newton_matrix
    uv run python -m tooling.physics.twin_matrix run --out tmp/newton_matrix --jobid JOB_ID
    uv run python -m tooling.physics.twin_matrix report --out tmp/newton_matrix

``--preset physx`` prepares the same cells for PhysX + Kit (default: newton). ``--plans DIR`` takes
every plan from an earlier matrix output instead of sampling it, so two engines (or two source
states) execute byte-identical plans; each cell records where its plan came from and whether the
current planner still reproduces it.

Each cell executes a saved plan. Source mismatches, incomplete evidence and declared refusals
never count as passes. This tests perturbation execution, physics and sensors, not policy success.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import inspect
import json
import math
import os
from pathlib import Path

from tooling.common import (ROOT, checkout_dirty, container_command, executes, run_logged, twin_background,
                            twin_config, twin_tasks)
from tooling.common import write_json as write
from tooling.physics import twin_checks

ROBOTS = ("DROID", "G1D", "YAM_crank_bimanual_aligned_pd_control", "YAM")
SEEDS = (0, 1234, 2026)
HOLD_STEPS = 60
CELL_TIMEOUT_S = 1200
STOP_GRACE_S = 20
MAX_PEAK_LEVEL_MPS = 1.5   # a body moving faster than this during the hold is not at rest
MIN_IMAGE_STD = 3          # below this pixel standard deviation a camera image counts as blank
#: Statuses a plan declares instead of being simulated; with "pass" they complete a matrix.
DECLARED = ("refused", "not_applicable")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_identity():
    from realm.version import git_revision, realm_version, source_sha256

    commit = git_revision()
    dirty = checkout_dirty() if commit else None
    verification = {name: hashlib.sha256((ROOT/"tooling/physics"/name).read_bytes()).hexdigest()
                    for name in ("twin_matrix.py", "twin_cell.py", "twin_checks.py", "twin_engines.py")}
    return dict(commit=commit, dirty=dirty, version=realm_version(), source_sha256=source_sha256(),
                verification_sha256=digest(verification),
                plan_builder_sha256=hashlib.sha256(inspect.getsource(plan_cell).encode()).hexdigest())


def plan_cell(robot, task, kind, seed, multi_view=False):
    """One cell's plan row. ``multi_view`` (DROID, ``prepare --multi-view``): the plan also carries ``external_1``
    (``realm.environments.planner.build_cameras``); the default (False) is the pinned plan."""
    import numpy as np

    from realm.config.shared import COMPATIBILITY_MATRIX, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.planner import build_plan, default_background, load_task_config

    cfg = twin_config(task)
    task_type = load_task_config(cfg)["task_type"]
    cell = dict(robot=robot, task=task, kind=kind, seed=int(seed),
                key=f"{robot}/{task}/{kind}/seed_{seed}")
    if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
        return dict(cell, status="refused", reason=f"declared {kind}/{task_type} incompatibility")
    if kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]:
        return dict(cell, status="not_applicable", reason=f"declared verb opt-out for {task_type}")
    try:
        rng = np.random.default_rng(seed)
        if robot == "DROID":
            sampled = build_plan(cfg, kind, 1, rng, seed=seed, run_ids=[0], **({"multi_view": True} if multi_view else {}))
            for spec in sampled.env_specs:
                spec.extras.setdefault("background", default_background(cfg))
            plan = sampled.to_dict()
        else:
            from realm.environments.shared_planner import build_plan as shared_plan
            from realm.robots.registry import shared_profiles

            PROFILES = shared_profiles()

            if multi_view:
                raise ValueError("--multi-view plans DROID's external_1; the shared robots have no such camera")
            plan = shared_plan(cfg, PROFILES[robot](), rng, [0], kind, twin_background(task), seed=seed)
        return dict(cell, status="ready", plan=plan, plan_sha256=digest(plan))
    except UnsupportedCell as exc:
        # A measured incompatibility of this plan with this embodiment: declared, never simulated.
        return dict(cell, status="refused", reason=str(exc))
    except Exception as exc:
        return dict(cell, status="error", reason=f"{type(exc).__name__}: {exc}")


def declare_no_effect(row, default):
    """``row`` declared ``not_applicable`` when its ready plan does not change the field its setting owns against
    ``default`` (the same robot, task and seed's Default row; twin_cell compares the same two plans). A draw that
    reproduces Default (drawer SB-NOUN drawing the task's own top drawer, 1.x's coin; close_drawer V-VIEW, whose
    pinned pair is its Default pair) would only run Default again: known on the host, so stated before any GPU
    time and never a pass (executed, twin_cell reports it ``no_effect``)."""
    if row["status"] != "ready" or row["kind"] == "Default" or default.get("status") != "ready":
        return row
    plan = row["plan"]["env_specs"][0]
    effect = twin_checks.plan_effect(row["kind"], default["plan"]["env_specs"][0], plan)
    if effect["applied"]:
        return row
    notes = "; ".join(plan.get("notes") or []) or "no notes"
    return dict({k: v for k, v in row.items() if k not in ("plan", "plan_origin")}, status="not_applicable",
                reason=f"the {row['kind']} draw reproduces Default's plan at seed {row['seed']} "
                       f"(changed: {effect['changed']}; {notes})")


def saved_plan(plans, row):
    """The cell's plan as an earlier matrix output saved it (``plans``: that output directory), with
    its origin. ``row`` is the current planner's cell: a plan it no longer reproduces is still the one
    executed, and says so."""
    path = Path(plans)/row["key"]/"input.json"
    if not path.exists():
        return dict(row, status="missing", reason=f"no saved plan at {path}")
    saved = json.loads(path.read_text())
    if digest(saved["plan"]) != saved["plan_sha256"]:
        return dict(row, status="error", reason=f"saved plan at {path} does not match its hash")
    origin = dict(input=str(path), source=saved["source"], reproduced=row.get("plan_sha256") == saved["plan_sha256"])
    return dict({key: row[key] for key in ("robot", "task", "kind", "seed", "key")}, status="ready",
                plan=saved["plan"], plan_sha256=saved["plan_sha256"], plan_origin=origin)


def prepare(out, robots, seeds, selected_tasks=None, selected_kinds=None, preset="newton", plans=None,
            spawn_drop_m=None, frames=False, multi_view=False):
    from tooling.gallery.cells import kinds, tasks
    from tooling.physics.twin_engines import ENGINES

    if (out/"manifest.json").exists():
        raise ValueError("manifest already exists; preserve it and choose a fresh output directory")
    source = source_identity()
    if source["dirty"] or not source["commit"]:
        raise ValueError("commit the source before preparing immutable GPU inputs")
    active = tasks(parked=())[0]
    if selected_tasks:
        if set(selected_tasks)-set(active):
            raise ValueError(f"unknown tasks: {selected_tasks}")
        active = [task for task in active if task in selected_tasks]
    # a twin a robot plans but does not execute (realm/config/robot_tasks.yaml): planned, declared, never simulated
    parked = [task for task in active if not all(executes(robot, task) for robot in robots)]
    selected_settings = kinds()
    if selected_kinds:
        if set(selected_kinds)-set(selected_settings):
            raise ValueError(f"unknown settings: {selected_kinds}")
        selected_settings = [kind for kind in selected_settings if kind in selected_kinds]
    rows = []
    # A diagnostic changes what the engine runs: its cells are evidence about a cause, never a pass.
    diagnostic = {} if spawn_drop_m is None else dict(diagnostic=dict(spawn_drop_m=float(spawn_drop_m)))
    # ``frames`` (R4.6): each cell also writes its first policy frame and builds every DROID view (external_1)
    options = dict(diagnostic, **(dict(frames=True) if frames else {}))
    # ``multi_view``: DROID plans built with external_1 (the multi-view set), their own plan hashes, so a multi-view
    # matrix gets its own --out (the default matrices and the pinned plans are untouched)
    if multi_view:
        options["multi_view"] = True
    defaults = {}

    def default(robot, task, seed):
        if (robot, task, seed) not in defaults:
            defaults[robot, task, seed] = plan_cell(robot, task, "Default", seed, multi_view=multi_view)
        return defaults[robot, task, seed]

    for robot in robots:
        for task in twin_tasks(robot, active):
            for kind in selected_settings:
                for seed in seeds:
                    row = plan_cell(robot, task, kind, seed, multi_view=multi_view)
                    if row["status"] == "ready" and not executes(robot, task):
                        row = dict({k: v for k, v in row.items() if k != "plan"}, status="refused",
                                   reason=f"parked for {robot}: realm/config/robot_tasks.yaml")
                    row = declare_no_effect(row, default(robot, task, seed))
                    if plans is not None and row["status"] not in DECLARED:
                        row = declare_no_effect(saved_plan(plans, row), default(robot, task, seed))
                    if row["status"] == "ready":
                        write(out/row["key"]/"input.json", dict(row, source=source, preset=preset, **options))
                        row = {key: value for key, value in row.items() if key != "plan"}
                    rows.append(row)
        print(robot, dict(Counter(row["status"] for row in rows if row["robot"] == robot)), flush=True)
    manifest = dict(source=source, preset=preset, renderer=ENGINES[preset].renderer,
                    plans=None if plans is None else str(plans), robots=list(robots), tasks=active, **options,
                    parked=parked, kinds=selected_settings, seeds=list(seeds), hold_steps=HOLD_STEPS, cells=rows,
                    scope="saved-plan reset/hold, every solver substep, policy-camera capture; no expert/policy success")
    manifest["identity"] = digest(manifest)
    write(out/"manifest.json", manifest)
    report(out)


def validate_result(cell, result, manifest):
    """Return an evidence verdict; a process exit or matching filename is never sufficient."""
    if result.get("key") != cell["key"] or result.get("plan_sha256") != cell["plan_sha256"]:
        return "invalid", "cell or saved-plan identity mismatch"
    if result.get("source") != manifest["source"]:
        return "invalid", "source identity mismatch"
    if not result.get("complete"):
        return "incomplete", "no completed verdict"
    executed = result.get("execution_source", {})
    if any(executed.get(key) != manifest["source"].get(key)
           for key in ("version", "source_sha256", "verification_sha256")):
        return "invalid", "executed source fingerprint mismatch"
    if result.get("status") != "pass":
        return result.get("status", "invalid"), result.get("reason", "")
    physics = result.get("physics", {})
    if result.get("steps") != manifest["hold_steps"] or physics.get("ticks", 0) <= 0:
        return "invalid", "missing physics/hold evidence"
    if (physics.get("failures") or not physics.get("bodies") or not result.get("images")
            or not math.isfinite(physics.get("peak_level_mps", float("nan")))
            or physics["peak_level_mps"] > MAX_PEAK_LEVEL_MPS
            or any(body.get("nonfinite", True) for body in physics["bodies"])):
        return "invalid", "passing verdict contains physics failures or missing camera evidence"
    checks = result.get("checks", {})
    kind = cell.get("kind") or result.get("kind")
    missing = [name for name in twin_checks.required_checks(kind) if not checks.get(name)]
    if missing:
        return "invalid", f"missing perturbation application check: {missing}"
    # A passing verdict must carry the evidence its checks summarize, and that evidence must agree.
    scene = result.get("scene") or []
    if not scene or any(not twin_checks.object_verdict(row)[0] for row in scene):
        return "invalid", "missing or failing spawned-scene read-back"
    if any(twin_checks.displaced(row) for row in scene):
        return "invalid", "passing verdict contains a displaced task object"
    if not (result.get("plan_effect") or {}).get("applied"):
        return "invalid", "saved plan does not change the field its setting owns"
    visibility = result.get("visibility") or {}
    if not visibility.get("rows") or not visibility.get("main_visible"):
        return "invalid", "main task object is not inside any policy camera frustum"
    if result.get("findings"):
        return "invalid", "passing verdict carries findings"
    if not result.get("support") or any(row.get("off_support", True) or row.get("sunk", True)
                                        for row in result["support"]):
        return "invalid", "missing or failing collision-support evidence"
    for record in result["images"]:
        if not math.isfinite(record.get("std", 0)) or record.get("std", 0) < MIN_IMAGE_STD or not record.get("path"):
            return "invalid", "blank or unspecified camera image"
    return "pass", ""


def light_effect(result, reference):
    """Cross-cell render evidence for a light draw: the policy images must brighten or darken with it.

    The dome read-back in the cell proves the USD authoring; only a comparison with the same task and
    seed's Default images shows the renderer honoured it. Returns (status, reason, evidence).
    """
    if not reference or not reference.get("complete") or not reference.get("images"):
        return "incomplete", "no completed Default images to compare the light draw against", None
    means = {image["camera"]: image.get("rgb_mean") for image in reference["images"]}
    pairs = [(means.get(image["camera"]), image.get("rgb_mean")) for image in result["images"]]
    if not pairs or any(a is None or b is None for a, b in pairs):
        return "incomplete", "Default or perturbed images lack per-channel means", None
    base = [sum(a[i] for a, _ in pairs)/len(pairs) for i in range(3)]
    seen = [sum(b[i] for _, b in pairs)/len(pairs) for i in range(3)]
    evidence = twin_checks.light_image_effect(result["light_draw"], base, seen)
    if evidence["agrees"] is False:
        return "fail", "policy images do not follow the light draw", evidence
    return "pass", "", evidence


def report(out):
    manifest = json.loads((out/"manifest.json").read_text())
    rows = []
    for cell in manifest["cells"]:
        row = dict(cell)
        if cell["status"] == "ready":
            path = out/cell["key"]/"result.json"
            if path.exists():
                try:
                    result = json.loads(path.read_text())
                    row["status"], row["reason"] = validate_result(cell, result, manifest)
                    if row["status"] == "pass":
                        missing = [im["path"] for im in result["images"] if not (path.parent/im["path"]).is_file()]
                        if missing:
                            row.update(status="invalid", reason=f"missing image files: {missing}")
                    if row["status"] == "pass" and cell["kind"] == "V-LIGHT":
                        sibling = out/cell["robot"]/cell["task"]/"Default"/f"seed_{cell['seed']}"/"result.json"
                        reference = json.loads(sibling.read_text()) if sibling.exists() else None
                        status, reason, evidence = light_effect(result, reference)
                        row["light_effect"] = evidence
                        if status != "pass":
                            row.update(status=status, reason=reason)
                    row["result"] = result
                except (ValueError, KeyError, TypeError) as exc:
                    row.update(status="invalid", reason=str(exc))
            else:
                row.update(status="pending", reason="no completed evidence")
        rows.append(row)
    counts = dict(Counter(row["status"] for row in rows))
    summary = dict(source=manifest["source"], manifest=manifest["identity"], counts=counts, cells=rows,
                   complete=all(r["status"] in ("pass", *DECLARED) for r in rows),
                   visual_review="pending")
    write(out/"summary.json", summary)
    body = ['<!doctype html><meta charset="utf-8"><title>Twin verification</title>',
            '<style>body{font:15px sans-serif;background:#191c20;color:#eee;margin:24px}td,th{padding:8px;border:1px solid #555}table{border-collapse:collapse}a{color:#9cf}img{max-width:280px}</style>',
            f'<h1>Twin verification ({html.escape(str(manifest.get("preset", "newton")))})</h1>',
            '<p>Reset/hold, physics integrity and policy sensors. Trained policies, scripted experts and drawers remain parked. Refusals are not passes. Visual review is pending.</p>',
            '<p>'+html.escape(str(counts))+'</p><table><tr><th>Cell</th><th>Status</th><th>Evidence</th></tr>']
    for row in rows:
        result = row.get("result", {})
        pictures = ''.join(f'<a href="{html.escape(row["key"]+"/"+im["path"])}"><img loading="lazy" src="{html.escape(row["key"]+"/"+im["path"])}"></a>' for im in result.get("images", [])[:1])
        body.append(f'<tr><td>{html.escape(row["key"])}</td><td>{html.escape(row["status"])}<br>{html.escape(row.get("reason", ""))}</td><td><a href="{html.escape(row["key"])}/run.log">log</a>{pictures}</td></tr>')
    (out/"index.html").write_text(''.join(body)+'</table>')
    print(json.dumps(dict(counts=counts, complete=summary["complete"], visual_review="pending")), flush=True)
    return summary


def run(out, jobid, selected=None, limit=None, kinds=None, tasks=None, seeds=None, shard=None):
    manifest = json.loads((out/"manifest.json").read_text())
    if source_identity() != manifest["source"]:
        raise ValueError("checkout differs from the prepared source")
    count = 0
    ready = [cell for cell in manifest["cells"] if cell["status"] == "ready"]
    if shard is not None:   # K/N: several workers on one output, each its own cells
        index, total = (int(value) for value in shard.split("/"))
        ready = ready[index::total]
    for cell in ready:
        if ((selected and cell["robot"] not in selected) or (kinds and cell["kind"] not in kinds)
                or (tasks and cell["task"] not in tasks) or (seeds and cell["seed"] not in seeds)):
            continue
        destination = out/cell["key"]
        if (destination/"result.json").exists():
            continue  # Preserve failed attempts too; a retry needs a fresh manifest/output.
        if limit is not None and count >= limit:
            break
        command = container_command("tooling.physics.twin_cell", "--input", "/logs/input.json",
                                    "--steps", manifest["hold_steps"], "--viz", "none", jobid=jobid)
        environment = dict(os.environ, REALM_LOG_DIR=str(destination), REALM_COLLIDER_RULES="auto")
        write(destination/"command.json", command)
        print("START "+cell["key"], flush=True)
        _, timed_out = run_logged(command, destination/"run.log", environment, CELL_TIMEOUT_S, STOP_GRACE_S)
        if timed_out and not (destination/"result.json").exists():
            write(destination/"result.json", dict(key=cell["key"], plan_sha256=cell["plan_sha256"],
                  source=manifest["source"], complete=True, status="timeout",
                  reason=f"cell exceeded {CELL_TIMEOUT_S} seconds"))
        count += 1
        report(out)
    return report(out)


def main():
    from realm.robots import registry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robots", nargs="+", choices=ROBOTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--jobid", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--kinds", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--preset", choices=("newton", "physx", *registry.solver_presets()), default="newton")
    parser.add_argument("--plans", type=Path, help="prepare: take the plans saved under this matrix output")
    parser.add_argument("--shard", help="run: K/N, this worker's share of the ready cells")
    parser.add_argument("--spawn-drop-m", type=float,
                        help="prepare, diagnostic: reset drop (m) in place of the engine's own (config/shared.py); "
                             "such cells report partial, never pass")
    parser.add_argument("--frames", action="store_true",
                        help="prepare: each cell also saves its first policy frame (images/first_<camera>.jpg) of "
                             "every view its plan carries: the two default policy views (external_0, wrist); "
                             "external_1 under --multi-view")
    parser.add_argument("--multi-view", dest="multi_view", action="store_true",
                        help="prepare: DROID plans with the second external camera (external_1), as --multi-view "
                             "evaluations plan them; their own plan hashes, so use an --out of their own")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "prepare":
        prepare(out, args.robots or ROBOTS, args.seeds, args.tasks, args.kinds, args.preset,
                None if args.plans is None else args.plans.resolve(), args.spawn_drop_m, args.frames, args.multi_view)
    elif args.command == "run":
        run(out, args.jobid, args.robots, args.limit, args.kinds, args.tasks, args.seeds, args.shard)
    else:
        report(out)


if __name__ == "__main__":
    main()
