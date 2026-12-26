"""Evaluation-stream census (host): which cells cannot plan all the rollouts of one evaluation?

    uv run python -m tooling.physics.stream_census --out tmp/p8/stream_census [--jobs 16] [--repeats 25]
    uv run python -m tooling.physics.stream_census --tasks put_banana_into_box --kinds VB-POSE

An evaluation plans every rollout from one ``DEFAULT_SEED`` generator, so one unplannable rollout stops the cell. Plans
that stream for every twin-matrix robot x twin task x kind through the drivers' preflight and reports each cell as
``ok``, ``refused`` (declared), ``unplannable`` or ``fails`` (a defect). Nothing here changes a plan.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPEATS = 25
#: Failure classes by message pattern, first match wins; the class names what the planner could not do.
FAILURE_CLASSES = (
    ("no free spot", r"no free spot for"),
    ("visibility", r"no policy camera shows"),
    ("reach", r"\breach"),
    ("overlap", r"overlap|inside another"),
)


def failure_class(exc_type: str, message: str) -> str:
    "``<exception type>: <class>`` of a planning failure (:data:`FAILURE_CLASSES`, else ``other``)."
    for name, pattern in FAILURE_CLASSES:
        if re.search(pattern, message or "", re.IGNORECASE):
            return f"{exc_type}: {name}"
    return f"{exc_type}: other"


def is_declared_refusal(exc) -> bool:
    "A refusal the planner declares on purpose: ``UnsupportedCell`` or a ``NotImplementedError`` saying so."
    from realm.environments.stream_preflight import UnsupportedCell

    return isinstance(exc, UnsupportedCell) or (
        isinstance(exc, NotImplementedError) and "deliberate refusal" in str(exc))


def stream(plan_one, repeats=REPEATS, cell="cell", seed=0) -> dict:
    """Plan rollouts ``0..repeats-1`` with ``plan_one`` through the drivers' preflight; the cell's census row."""
    from realm.environments.stream_preflight import UnplannableCell, plan_stream

    planned = []

    def one(ids):
        out = plan_one(ids[0])
        planned.append(ids[0])
        return out

    try:
        plan_stream(one, [[r] for r in range(repeats)], cell=cell, seed=seed, repeats=repeats)
    except UnplannableCell as exc:   # the drivers' third outcome: counted like a refusal, reported apart
        return dict(status="unplannable", planned=len(planned), rollout=exc.run_ids[0], error="PlacementError",
                    failure_class=failure_class("PlacementError", exc.error), reason=str(exc)[:400])
    except Exception as exc:
        message, run_id = str(exc), len(planned)
        if run_id == 0 and is_declared_refusal(exc):
            return dict(status="refused", planned=0, reason=f"{type(exc).__name__}: {message}"[:300])
        return dict(status="fails", planned=run_id, rollout=run_id, error=type(exc).__name__,
                    failure_class=failure_class(type(exc).__name__, message), reason=message[:400])
    return dict(status="ok", planned=repeats)


def twin_cell(robot, task, kind, repeats=REPEATS, seed=None) -> dict:
    "Census row of one twin cell (``layout_diversity.plan_env`` per rollout on one generator)."
    import numpy as np

    from realm.config.shared import COMPATIBILITY_MATRIX, DEFAULT_SEED, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.planner import load_task_config
    from tooling.common import twin_config
    from tooling.physics.layout_diversity import plan_env

    seed = DEFAULT_SEED if seed is None else seed
    cell = dict(suite="twin", robot=robot, task=task, kind=kind, seed=seed, repeats=repeats)
    task_type = load_task_config(twin_config(task))["task_type"]
    if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
        return dict(cell, status="refused", planned=0, reason=f"declared {kind}/{task_type} incompatibility")
    if kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]:
        return dict(cell, status="refused", planned=0, reason=f"declared verb opt-out for {task_type}")
    rng = np.random.default_rng(seed)
    return dict(cell, **stream(lambda r: plan_env(robot, task, kind, rng, r, seed), repeats,
                               f"{robot}/{task}/{kind}", seed))


def _cell(args) -> dict:
    _suite, robot, task, kind, repeats, seed = args
    return twin_cell(robot, task, kind, repeats, seed)


def cells(suites=("twin",), robots=None, tasks=None, kinds=None) -> list:
    "(suite, robot, task, kind) of every census cell."
    from tooling.common import twin_tasks
    from tooling.gallery import cells as gallery
    from tooling.physics.twin_matrix import ROBOTS

    if "twin" not in suites:
        return []
    return [("twin", r, t, k) for r in robots or ROBOTS for t in twin_tasks(r, tasks or gallery.tasks(parked=())[0])
            for k in kinds or gallery.kinds()]


def run(suites=("twin",), robots=None, tasks=None, kinds=None, repeats=REPEATS, seed=None, jobs=1) -> list:
    "Census rows of every cell, in :func:`cells` order."
    groups = [(*c, repeats, seed) for c in cells(suites, robots, tasks, kinds)]
    if jobs <= 1:
        return [_cell(g) for g in groups]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_cell, groups, chunksize=1))


def summary(rows) -> dict:
    "Counts per suite and status, failing cells per failure class, and the failing cells."
    status = Counter(f"{r['suite']}: {r['status']}" for r in rows)
    classes = Counter(r["failure_class"] for r in rows if r["status"] in ("fails", "unplannable"))
    fails = [dict(key=f"{r['robot']}/{r['task']}/{r['kind']}", status=r["status"], rollout=r["rollout"],
                  failure_class=r["failure_class"], reason=r["reason"][:200])
             for r in rows if r["status"] in ("fails", "unplannable")]
    return dict(cells=len(rows), status=dict(sorted(status.items())), failure_classes=dict(classes), fails=fails)


def markdown(rows) -> str:
    s = summary(rows)
    lines = [f"Cells: {s['cells']}; " + ", ".join(f"{k} {v}" for k, v in s["status"].items()), "",
             "| suite | robot | task | kind | status | first failing rollout | failure class | message |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] in ("fails", "unplannable"):
            lines.append(f"| {r['suite']} | {r['robot']} | {r['task']} | {r['kind']} | {r['status']} | {r['rollout']} "
                         f"| {r['failure_class']} | {r['reason'][:160]} |")
    refused = defaultdict(int)
    for r in rows:
        if r["status"] == "refused":
            refused[(r["suite"], re.sub(r"\(.*", "", r["reason"])[:90])] += 1
    lines += ["", "Declared refusals by reason:", "", "| suite | reason | cells |", "|---|---|---|"]
    lines += [f"| {suite} | {reason} | {n} |" for (suite, reason), n in sorted(refused.items())]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path)
    p.add_argument("--suite", nargs="+", default=["twin"], choices=["twin"])
    p.add_argument("--robots", nargs="+")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--kinds", nargs="+")
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--seed", type=int, default=None, help="evaluation seed (default DEFAULT_SEED)")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args(argv)
    rows = run(tuple(args.suite), args.robots, args.tasks, args.kinds, args.repeats, args.seed, args.jobs)
    text = markdown(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(dict(rows=rows, summary=summary(rows)), indent=1) + "\n")
        args.out.with_suffix(".md").write_text(text)
    print(text)
    return 1 if any(r["status"] == "fails" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
