"""Throughput and phase table from evaluation runs made with --perf profile or --perf sync_profile.

    uv run python tooling/profile_summary.py RUN_DIR [RUN_DIR ...]      # dirs holding performance.json
    uv run python tooling/profile_summary.py --root /logs/prof          # every */debug/performance.json below

Whole-run env-steps/s = reported steps / elapsed; reset-excluded divides by elapsed minus the
build, reset and artifact phases. Nested phases (control_*, snapshot_*, score_*) are shown indented
under their parent and are not added twice."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PARENT = ("control_", "snapshot_", "score_")


def summarize(run_dir):
    run_dir = Path(run_dir)
    d = json.loads((run_dir / "performance.json").read_text())
    steps = rows = 0
    for rep in (run_dir / "reports").glob("*.csv"):
        with rep.open() as f:
            for r in csv.DictReader(f):
                steps += int(r["steps"])
                rows += 1
    ph, el = d["phases"], d["elapsed_s"]
    overhead = sum(ph.get(k, {}).get("seconds", 0.0) for k in ("build", "reset", "artifacts"))
    return dict(name=run_dir.parent.name if run_dir.name == "debug" else run_dir.name, rows=rows, steps=steps,
                elapsed=el, synchronized=d.get("synchronized", False), whole=steps / el if el else 0.0,
                reset_excluded=steps / (el - overhead) if el > overhead else 0.0, phases=ph)


def render(cells):
    out = ["| run | synchronized | episodes | env-steps | elapsed s | whole env-steps/s | reset-excluded env-steps/s |",
           "|---|---|---|---|---|---|---|"]
    for c in cells:
        out.append(f"| {c['name']} | {'yes' if c['synchronized'] else 'no'} | {c['rows']} | {c['steps']} | "
                   f"{c['elapsed']:.1f} | {c['whole']:.1f} | {c['reset_excluded']:.1f} |")
    for c in cells:
        out += ["", f"### {c['name']}", "", "| phase | seconds | % elapsed | calls | ms/call |", "|---|---|---|---|---|"]
        for k, v in sorted(c["phases"].items(), key=lambda kv: -kv[1]["seconds"]):
            nested = k.startswith(PARENT)
            out.append(f"| {'&nbsp;&nbsp;' if nested else ''}{k} | {v['seconds']:.2f} | {100 * v['seconds'] / c['elapsed']:.1f} "
                       f"| {v['calls']} | {1000 * v['seconds'] / max(v['calls'], 1):.2f} |")
        top = sum(v["seconds"] for k, v in c["phases"].items() if not k.startswith(PARENT))
        out.append(f"\nTop-level phases cover {100 * top / c['elapsed']:.1f}% of elapsed; the rest is untimed loop time.")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--root")
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = list(a.runs)
    if a.root:
        runs += sorted(str(p.parent) for p in Path(a.root).glob("*/*/performance.json"))
    cells = [summarize(r) for r in runs]
    if a.json:
        Path(a.json).write_text(json.dumps(cells, indent=1))
    print(render(cells))


if __name__ == "__main__":
    main()
