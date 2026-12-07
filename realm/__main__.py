"""Host tools: python -m realm validate [--assets]."""

from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog="realm")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check configs, catalogue and plans on the host")
    validate.add_argument("--assets", action="store_true", help="also check installed asset paths")
    validate.add_argument("--matrix", action="store_true", help="compile all task/perturbation/profile cells and rubrics")
    validate.add_argument("--out", help="write the full validation JSON to a file")
    audit = commands.add_parser("audit", help="inspect original-benchmark capacity and language grounding gaps")
    audit.add_argument("--out")
    check = commands.add_parser("check-run", help="verify one cell's reports, trajectories and plan journal")
    check.add_argument("path")
    check.add_argument("--repeats", type=int, required=True)
    check.add_argument("--task")
    check.add_argument("--perturbation")
    check.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.command == "check-run":
        from realm.artifacts import check_run

        check_run(args.path, args.repeats, task=args.task, perturbation=args.perturbation, video=args.video)
        print("PASSED -- complete cell artifacts")
        return 0
    if args.command == "audit":
        from realm.benchmark_audit import audit

        report = audit()
    else:
        from realm.validate import validate

        report = validate(assets=args.assets, matrix=args.matrix)
    if args.out:
        from pathlib import Path

        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report.get("valid", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
