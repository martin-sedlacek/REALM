"""Helpers shared by the tooling scripts.

The repository root and the current DROID twin tasks, JSON evidence files, the committed-source check
and one container process per cell. Host-only: nothing here imports Isaac Lab, torch, warp or pxr.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUN_APPTAINER = ROOT / "scripts/run_apptainer.sh"
TWIN_SUITE = "REALM_DROID10_TWIN"
# The ten DROID twins, in report order (the drawers last). Which of them a robot's audits plan: twin_tasks.
TWIN_TASKS = ("put_green_block_into_bowl", "pick_spoon", "pick_water_bottle", "put_banana_into_box",
              "rotate_marker", "rotate_mug", "stack_cubes", "push_switch", "open_drawer", "close_drawer")


def twin_config(task: str) -> str:
    return f"{TWIN_SUITE}/{task}/default.yaml"


def twin_task_type(task: str) -> str:
    from realm.config.io import load_yaml

    return load_yaml((ROOT / "realm/config/tasks" / twin_config(task)).read_text())["task_type"]


def executes(robot: str, task: str) -> bool:
    """Whether ``robot`` (a twin-matrix robot: ``DROID`` or a shared profile key) executes twin ``task``: its task
    type is in the robot's list (``realm/config/robot_tasks.yaml``, ``realm.environments.availability``)."""
    from realm.environments.availability import accepted_task_types

    return twin_task_type(task) in accepted_task_types(robot)


def twin_tasks(robot: str, tasks=TWIN_TASKS) -> list:
    """The twins of ``tasks`` (in their order) that ``robot``'s audits plan. DROID's planner plans every twin, a
    parked one included (execution refuses it, the plan is still pinned and audited); a shared-engine robot plans
    through ``twin_transfer``, which refuses a twin the robot does not execute, so it gets only those."""
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    return [task for task in tasks if robot not in ROBOTS or executes(robot, task)]


def twin_background(task: str) -> str:
    return f"hdri:twin__{task}"


def write_json(path, value, indent=2, newline=True, **dump_options) -> None:
    """Write ``value`` atomically (several workers may share one output), creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=indent, **dump_options) + ("\n" if newline else ""))
    temporary.replace(path)


def checkout_dirty() -> bool:
    """Whether tracked files differ from HEAD: GPU evidence needs an immutable source identity."""
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    return bool(status.strip())


def head_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def container_command(module: str, *args, jobid=None, cpus: int = 8) -> list:
    """``python -u -m module args`` inside the REALM container, as a step of Slurm job ``jobid`` if given."""
    command = [str(RUN_APPTAINER), "python", "-u", "-m", module, *(str(arg) for arg in args)]
    if jobid:
        command = ["srun", f"--jobid={jobid}", "--overlap", "--ntasks=1", f"--cpus-per-task={cpus}", *command]
    return command


def run_logged(command, log_path, env, timeout: float, grace: float):
    """Run ``command`` from the repository root with stdout and stderr in ``log_path``.

    On timeout the whole process group gets SIGTERM, then SIGKILL after ``grace`` seconds: Kit starts
    children that outlive a killed parent. Returns ``(returncode, timed_out)``.
    """
    with Path(log_path).open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            return process.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return process.returncode, True


def add_preset_args(parser, default=None) -> None:
    """``--sim_preset`` (default: the benchmark default), ``--physics`` and ``--renderer``, as read by
    ``realm.sim.presets.resolve_preset_from_args``."""
    from realm.sim.presets import DEFAULT_PRESET, PRESET_NAMES

    parser.add_argument("--sim_preset", default=default or DEFAULT_PRESET, choices=PRESET_NAMES)
    parser.add_argument("--physics", default=None)
    parser.add_argument("--renderer", default=None)


def add_launcher_args(parser, shared: bool) -> None:
    """The simulator launcher's arguments: the shared (bimanual) engine's or DROID's."""
    if shared:
        from realm.sim.launcher import add_args

        add_args(parser)
    else:
        from realm.sim.launcher import add_realm_launcher_args

        add_realm_launcher_args(parser)
