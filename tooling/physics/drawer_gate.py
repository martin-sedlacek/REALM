"""R1 probes (GPU): run a tooling script with the drawers executable for DROID in this process only.

    ./scripts/run_apptainer.sh python -u -m tooling.physics.drawer_gate --allow-gated tooling/physics/delivery_census.py ARGS...

The shipped gate is untouched: ``realm/config/robot_tasks.yaml`` keeps the drawers parked for every robot, and every
entry point refuses them. This module replaces, in the running process only, the robot data that
``realm.environments.availability`` reads, adding the two drawer task types to DROID's list, so a probe or a census
can build a drawer twin through the shipped build path. It is a probe override (the R1 acceptance runs), not an
unpark; R1.7 does that in the data file after the maintainer's go.

The override is explicit: a tooling entry point that can run a parked task takes ``--allow-gated``
(:func:`add_allow_gated`) and calls :func:`allow_gated` with it, which refuses a parked task without the flag. Only
tooling takes it: ``python -m realm``, ``examples/`` and ``realm.evaluation_cli`` never do (pinned by
``tests/test_drawer_probe.py``), and no environment variable or library default turns it on.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ALLOW_GATED = "--allow-gated"
HELP = ("run a task type the robot does not execute yet (the drawers before R1.7) in this process only: a probe "
        "override for the R1 acceptance runs, never an unpark")


def add_allow_gated(parser) -> None:
    "The explicit probe override on a tooling entry point's parser (``args.allow_gated``)."
    parser.add_argument(ALLOW_GATED, dest="allow_gated", action="store_true", help=HELP)


def parked_types(robot: str = "DROID") -> tuple:
    "The DROID-suite task types ``robot`` does not execute (its robot data, ``realm/config/robot_tasks.yaml``)."
    from realm.config.shared import TASK_TYPES
    from realm.environments import availability

    accepted = availability.accepted_task_types(robot)
    return tuple(t for t in TASK_TYPES if t not in accepted)


def unpark_drawers(robot: str = "DROID") -> tuple:
    """Make ``robot`` execute the drawer task types in this process; returns its list as it is now. Entry points go
    through :func:`allow_gated`, which takes the explicit flag."""
    from realm.config.shared import DRAWER_TASK_TYPES
    from realm.environments import availability

    default, robots = availability._robot_tasks()
    accepted = tuple(robots.get(robot, default))
    robots = dict(robots, **{robot: accepted + tuple(t for t in DRAWER_TASK_TYPES if t not in accepted)})
    availability._robot_tasks = lambda: (default, robots)
    return availability.accepted_task_types(robot)


def allow_gated(allowed: bool, task_type: str | None = None, robot: str = "DROID", who: str = "this probe"):
    """With ``allowed`` (the ``--allow-gated`` flag): unpark the drawers for ``robot`` in this process and return its
    list. Without it: a parked ``task_type`` (``None``: any drawer run) is refused with how to ask for it; an
    executable one returns None and changes nothing."""
    from realm.config.shared import DRAWER_TASK_TYPES

    if allowed:
        accepted = unpark_drawers(robot)
        print(f"drawer_gate: {robot} executes {accepted} in this process (probe override, {ALLOW_GATED})", flush=True)
        return accepted
    wanted = DRAWER_TASK_TYPES if task_type is None else (task_type,)
    parked = [t for t in wanted if t in parked_types(robot)]
    if parked:
        raise SystemExit(f"{who}: {robot} {', '.join(parked)} is parked (realm/config/robot_tasks.yaml); a probe runs "
                         f"it before the unpark only with {ALLOW_GATED}")
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    allowed = bool(argv) and argv[0] == ALLOW_GATED
    if allowed:
        argv = argv[1:]
    if not argv:
        raise SystemExit(__doc__)
    if not allowed:
        raise SystemExit(f"drawer_gate: the override is explicit: python -m tooling.physics.drawer_gate {ALLOW_GATED} "
                         "SCRIPT ARGS...")
    allow_gated(True)
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
