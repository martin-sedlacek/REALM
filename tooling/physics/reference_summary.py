"""R5.3 table (host) from ``tooling/physics/reference_rollouts.py`` records.

    uv run python -m tooling.physics.reference_summary <root> [--kind Default]

Reads every ``reference__<task>__<kind>__<preset>__s<seed>__n<envs>.json`` under ``root`` and prints one row per
twin task (``tooling.common.TWIN_TASKS`` order) with, per preset: the ladder's stages seen true at least once over
every env and seed (and which are missing), the envs that succeeded inside the episode horizon without a fault, the
envs whose final stage held its required steps, and the faulted envs. The last column applies the plan's rule
(R5.3): a task whose reference does not complete on PhysX (a stage never seen, or no env succeeding) is a release
blocker; on Newton it is a listed limitation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tooling.common import TWIN_TASKS

#: The release gate's preset and the reported one (wiki/REALM-1.5-Release-Plan.md, A1).
GATE, SECOND = "physx", "newton"


def load(root) -> list:
    out = []
    for path in sorted(Path(root).rglob("reference__*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("mode") == "reference":
            record["path"] = str(path)
            out.append(record)
    return out


def cell(records) -> dict:
    """One (task, preset): the stage names, the stages seen over every env and seed, and the env counts; ``errors``:
    the runs that produced no result."""
    names, seen, errors = [], set(), []
    n = success = held = faulted = 0
    for r in records:
        run = r.get("runs", {}).get("reference", {})
        if "error" in run or "envs" not in run:
            errors.append(f"s{r.get('seed')}: {run.get('error', 'no result')}"[:100])
            continue
        names = names or list(run.get("stage_names", []))
        for e in run["envs"]:
            n += 1
            seen.update(e["credited"])
            ok = e["within_horizon"] and not e["faulted"]
            success += ok
            held += bool(ok and e["final_hold_longest"] >= e["final_hold_required"])
            faulted += e["faulted"]
    return dict(names=names, seen=[s for s in names if s in seen], missing=[s for s in names if s not in seen],
                envs=n, success=success, held=held, faulted=faulted, errors=errors,
                seeds=sorted({r.get("seed") for r in records}))


def verdict(task, cells) -> str:
    "The R5.3 rule on one task's cells (preset -> :func:`cell`)."
    def problem(c):
        if c is None:
            return "not run"
        if c["errors"] and not c["envs"]:
            return "error: " + "; ".join(c["errors"])
        what = []
        if c["missing"]:
            what.append("never seen: " + ", ".join(c["missing"]))
        if not c["success"]:
            what.append("no success inside the horizon")
        if c["faulted"]:
            what.append(f"{c['faulted']} faulted envs")
        return "; ".join(what)

    out = []
    gate = problem(cells.get(GATE))
    if gate:
        out.append(f"BLOCKER on PhysX: {gate}" if gate != "not run" else "PhysX not run")
    second = problem(cells.get(SECOND))
    if second:
        out.append(f"limitation on Newton: {second}" if second != "not run" else "Newton not run")
    return "; ".join(out) or "-"


def presets_of(records) -> list:
    "The gate's and the second preset's columns, then any other preset found."
    return [GATE, SECOND] + sorted({r["preset"] for r in records} - {GATE, SECOND})


def rows(records, kind="Default") -> tuple:
    "(header, rows) of the R5.3 table: task x preset."
    presets = presets_of(records)
    head = ["task"]
    for p in presets:
        head += [f"{p} stages seen", f"{p} success (no fault, in horizon)", f"{p} final hold met", f"{p} faults"]
    head.append("blocker on PhysX / limitation on Newton")
    out = []
    for task in TWIN_TASKS:
        cells = {}
        line = [task]
        for p in presets:
            mine = [r for r in records if r["task"] == task and r["preset"] == p and r.get("kind", "Default") == kind]
            c = cell(mine) if mine else None
            cells[p] = c
            if c is None:
                line += ["-", "-", "-", "-"]
                continue
            k = len(c["names"])
            line += [f"{len(c['seen'])}/{k}" + (f" (missing {', '.join(c['missing'])})" if c["missing"] else ""),
                     f"{c['success']}/{c['envs']}", f"{c['held']}/{c['envs']}", c["faulted"]]
        line.append(verdict(task, cells))
        out.append(line)
    return head, out


def table(head, body) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--kind", default="Default")
    args = parser.parse_args(argv)
    records = load(args.root)
    head, body = rows(records, args.kind)
    print(f"### R5.3 reference rollouts ({args.kind}; {len(records)} records)\n\n{table(head, body)}\n")


if __name__ == "__main__":
    main()
