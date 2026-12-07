"""Plan golden: every twin-matrix cell's plan hash (or its declared refusal) against tests/golden/plan_hashes.json.

The safety net for pure restructurings: a refactor that changes no plan leaves every cell's hash alone.
Cells are exactly the twin matrix's (``tooling.physics.twin_matrix.prepare``): every robot (``twin_matrix.ROBOTS``) x
the DROID twins it plans (``tooling.common.twin_tasks``: DROID all ten, the shared robots the twins they execute) x
every perturbation kind (``cells.kinds``) x seed, planned by ``twin_matrix.plan_cell`` -- the function ``prepare`` calls, without its
clean-tree / manifest guards -- and hashed the same way (``twin_matrix.digest`` of the plan dict).

    uv run python -m pytest -q tests/test_plan_golden.py                     # seed 0, every robot (make check)
    REALM_PLAN_GOLDEN_SEEDS=all uv run python -m pytest -q tests/test_plan_golden.py   # seeds 0, 1234, 2026
    uv run python tests/test_plan_golden.py --check                          # every seed; print the diff
    uv run python tests/test_plan_golden.py --update                         # rewrite the golden; print the diff

A deliberate plan change is reviewed as the ``--update`` diff: which cells changed hash or status, per
robot / task / kind. Host only, no GPU; cells are planned on a process pool (``--jobs``,
``REALM_PLAN_GOLDEN_JOBS``).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GOLDEN = PROJECT_ROOT / "tests" / "golden" / "plan_hashes.json"
SEEDS_ENV = "REALM_PLAN_GOLDEN_SEEDS"
JOBS_ENV = "REALM_PLAN_GOLDEN_JOBS"


def universe():
    "(robots, {robot: tasks}, kinds, seeds) of the twin matrix, as ``prepare`` takes them by default."
    from tooling.common import twin_tasks
    from tooling.gallery.cells import kinds, tasks
    from realm.robots.registry import is_shared_robot
    from tooling.physics.twin_matrix import ROBOTS, SEEDS

    robots = [r for r in ROBOTS if r == "DROID" or is_shared_robot(r)]   # a DROID-only tree has no shared profile
    return robots, {r: twin_tasks(r, tasks(parked=())[0]) for r in robots}, list(kinds()), list(SEEDS)


def _entry(row: dict) -> dict:
    "What the golden keeps of one ``plan_cell`` row: status and plan hash, or status and reason."
    if row["status"] == "ready":
        return dict(status="ready", plan_sha256=row["plan_sha256"])
    return dict(status=row["status"], reason=row.get("reason", ""))


def _plan(cell):
    from tooling.physics.twin_matrix import plan_cell

    robot, task, kind, seed = cell
    row = plan_cell(robot, task, kind, seed)
    return row["key"], _entry(row)


def jobs_default() -> int:
    raw = os.environ.get(JOBS_ENV, "").strip()
    return int(raw) if raw else max(1, min(32, os.cpu_count() or 1))


def compute(robots, tasks, kinds, seeds, jobs=None) -> dict:
    """{cell key: entry} for every (robot, task of ``tasks[robot]``, kind, seed), in ``prepare``'s loop order."""
    cells = [(r, t, k, s) for r in robots for t in tasks[r] for k in kinds for s in seeds]
    jobs = jobs_default() if jobs is None else jobs
    if jobs <= 1:
        return dict(map(_plan, cells))
    # spawn, not fork: the parent may hold BLAS / OpenMP threads. Workers re-import this module by name.
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(pool.map(_plan, cells, chunksize=4))


def load_golden() -> dict:
    return json.loads(GOLDEN.read_text())


def diff(old: dict, new: dict) -> list:
    """Human-readable lines for every cell whose entry differs, appeared or disappeared."""
    lines = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        if a is None:
            lines.append(f"  + {key}: {b['status']} {b.get('plan_sha256', b.get('reason', ''))[:80]}")
        elif b is None:
            lines.append(f"  - {key}: {a['status']} (cell no longer in the matrix)")
        elif a["status"] != b["status"]:
            lines.append(f"  ~ {key}: {a['status']} -> {b['status']} {b.get('reason', '')[:120]}")
        elif a["status"] == "ready":
            lines.append(f"  ~ {key}: plan {a['plan_sha256'][:12]} -> {b['plan_sha256'][:12]}")
        else:
            lines.append(f"  ~ {key}: {a['status']} reason {a.get('reason')!r} -> {b.get('reason')!r}")
    return lines


def summary(lines: list) -> str:
    "Changed cells per robot and per kind, for a quick read of a large diff."
    keys = [line.split()[1].rstrip(":") for line in lines]
    by_robot = Counter(k.split("/")[0] for k in keys)
    by_kind = Counter(k.split("/")[2] for k in keys)
    return f"{len(keys)} cell(s) changed; by robot {dict(by_robot)}; by kind {dict(by_kind)}"


def _restrict(golden_cells: dict, robots, tasks, kinds, seeds) -> dict:
    wanted = {f"{r}/{t}/{k}/seed_{s}" for r in robots for t in tasks[r] for k in kinds for s in seeds}
    return {k: v for k, v in golden_cells.items() if k in wanted}


# ------------------------------------------------------------------------------------------------
# pytest
# ------------------------------------------------------------------------------------------------
def test_golden_covers_the_current_matrix():
    "The golden was written for this matrix: same robots, tasks, kinds and seeds (a new kind needs --update)."
    robots, tasks, kinds, seeds = universe()
    golden = load_golden()
    assert golden["robots"] == robots
    assert golden["tasks"] == tasks
    assert golden["kinds"] == kinds
    assert golden["seeds"] == seeds
    assert len(golden["cells"]) == sum(len(tasks[r]) for r in robots) * len(kinds) * len(seeds)


def test_diff_names_every_kind_of_change():
    old = {"R/t/K/seed_0": dict(status="ready", plan_sha256="a" * 64),
           "R/t/K/seed_1": dict(status="refused", reason="x"), "R/t/L/seed_0": dict(status="ready", plan_sha256="b" * 64)}
    new = {"R/t/K/seed_0": dict(status="ready", plan_sha256="c" * 64),
           "R/t/K/seed_1": dict(status="ready", plan_sha256="d" * 64), "R/t/M/seed_0": dict(status="refused", reason="y")}
    lines = diff(old, new)
    assert [line.split()[:2] for line in lines] == [["~", "R/t/K/seed_0:"], ["~", "R/t/K/seed_1:"],
                                                    ["-", "R/t/L/seed_0:"], ["+", "R/t/M/seed_0:"]]
    assert summary(lines).startswith("4 cell(s) changed") and diff(old, old) == []


@pytest.mark.slow
def test_plans_match_golden():
    """Seed 0 for every robot by default (``REALM_PLAN_GOLDEN_SEEDS=all``: every golden seed). A failure lists
    the changed cells; regenerate with ``python tests/test_plan_golden.py --update`` only for a deliberate,
    reviewed plan change."""
    robots, tasks, kinds, seeds = universe()
    if os.environ.get(SEEDS_ENV, "").strip().lower() != "all":
        seeds = [int(s) for s in os.environ.get(SEEDS_ENV, "0").split(",")] \
            if os.environ.get(SEEDS_ENV, "").strip() else [0]
    golden = _restrict(load_golden()["cells"], robots, tasks, kinds, seeds)
    current = compute(robots, tasks, kinds, seeds)
    lines = diff(golden, current)
    assert not lines, "plans differ from tests/golden/plan_hashes.json -- " + summary(lines) + "\n" + \
        "\n".join(lines[:200])


# ------------------------------------------------------------------------------------------------
# regeneration
# ------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--update", action="store_true", help="recompute every cell and rewrite the golden")
    mode.add_argument("--check", action="store_true", help="recompute and print the diff; write nothing")
    parser.add_argument("--seeds", nargs="+", type=int, help="--check only: these seeds (default every golden seed)")
    parser.add_argument("--robots", nargs="+", help="--check only: these robots")
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()

    robots, tasks, kinds, seeds = universe()
    if args.check:
        robots, seeds = args.robots or robots, args.seeds or seeds
    started = time.time()
    current = compute(robots, tasks, kinds, seeds, args.jobs)
    old = load_golden()["cells"] if GOLDEN.exists() else {}
    lines = diff(_restrict(old, robots, tasks, kinds, seeds), current)
    print("\n".join(lines) if lines else "no cell changed")
    if lines:
        print(summary(lines))
    print(f"{len(current)} cells, {dict(Counter(e['status'] for e in current.values()))}, "
          f"{time.time() - started:.0f} s")
    if args.update:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(dict(
            note="Generated by tests/test_plan_golden.py --update: twin-matrix plan hashes "
                 "(tooling.physics.twin_matrix.plan_cell / digest). Review the printed diff before committing.",
            robots=robots, tasks={r: tasks[r] for r in robots}, kinds=kinds, seeds=seeds, cells=current),
            indent=1) + "\n")
        print(f"wrote {GOLDEN.relative_to(PROJECT_ROOT)}")
    elif lines:
        sys.exit(1)


if __name__ == "__main__":
    main()
