"""Evaluate a shared-robot policy: the evaluation CLI's ``campaign`` entry (``realm.evaluation_cli``, defaults in
``realm.run_config.ENTRY_DEFAULTS``) plus a campaign summary.

The summary goes to ``<out>/<tag>/<task>__<robot>[__<perturbation>].json`` (read by curves.py) and the ``EVAL`` line.
"""

from __future__ import annotations

import json
from pathlib import Path

from realm.evaluation_cli import run_evaluation_cli
from tooling.common import write_json


def write_summary(args, rows):
    "The campaign summary of ``rows``: its JSON file and the ``EVAL`` line."
    episodes = [
        dict(success=bool(float(row["binary_SR"])), progress=float(row["task_progression"]),
             placed_fraction=float(row["placed_fraction"]), prompt=row["instruction"], steps=int(row["steps"]),
             stage=row["stage"])
        for row in rows
    ]
    summary = dict(
        task=rows[0]["task"], robot=args.robot, tag=args.experiment_name, perturbation=args.perturbation,
        background=args.background, episodes=len(rows), complete=True,
        success_rate=sum(e["success"] for e in episodes) / len(episodes),
        progress=sum(e["progress"] for e in episodes) / len(episodes),
        physics_nan=sum(e["stage"] == "PHYSICS_NAN" for e in episodes),
    )
    stem = f"{summary['task']}__{args.robot}" + ("" if args.perturbation == "Default" else f"__{args.perturbation}")
    write_json(Path(args.log_dir) / args.experiment_name / f"{stem}.json", dict(summary=summary, episodes=episodes),
               newline=False)
    print("EVAL " + json.dumps(summary), flush=True)


def main():
    run_evaluation_cli(entry="campaign", report=write_summary)


if __name__ == "__main__":
    main()
