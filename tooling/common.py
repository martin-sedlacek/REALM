"""Helpers shared by the tooling scripts: repo root, DROID twin tasks, JSON evidence, container launch.

Host-only: nothing here imports Isaac Lab, torch, warp or pxr.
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
# The ten DROID twins, in report order (the drawers last).
TWIN_TASKS = ("put_green_block_into_bowl", "pick_spoon", "pick_water_bottle", "put_banana_into_box",
              "rotate_marker", "rotate_mug", "stack_cubes", "push_switch", "open_drawer", "close_drawer")


def twin_config(task: str) -> str:
    return f"{TWIN_SUITE}/{task}/default.yaml"


def twin_task_type(task: str) -> str:
    from realm.config.io import load_yaml

    return load_yaml((ROOT / "realm/config/tasks" / twin_config(task)).read_text())["task_type"]


def executes(robot: str, task: str) -> bool:
    """Whether ``robot`` executes twin ``task``: its task type is in ``realm/config/robot_tasks.yaml``."""
    from realm.environments.availability import accepted_task_types

    return twin_task_type(task) in accepted_task_types(robot)


def write_json(path, value, indent=2, newline=True, **dump_options) -> None:
    """Write ``value`` atomically (several workers may share one output), creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=indent, **dump_options) + ("\n" if newline else ""))
    temporary.replace(path)


def write_report(out, payload, text: str, **dump_options) -> None:
    """A host audit's ``<out>.json`` (``payload``) and ``<out>.md`` (``text``)."""
    out = Path(out)
    write_json(out.with_suffix(".json"), payload, indent=1, **dump_options)
    out.with_suffix(".md").write_text(text)


def checkout_dirty() -> bool:
    """Whether tracked files differ from HEAD: GPU evidence needs an immutable source identity."""
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    return bool(status.strip())


def container_command(module: str, *args, jobid=None, cpus: int = 8) -> list:
    """``python -u -m module args`` inside the REALM container, as a step of Slurm job ``jobid`` if given."""
    command = [str(RUN_APPTAINER), "python", "-u", "-m", module, *(str(arg) for arg in args)]
    if jobid:
        command = ["srun", f"--jobid={jobid}", "--overlap", "--ntasks=1", f"--cpus-per-task={cpus}", *command]
    return command


def run_logged(command, log_path, env, timeout: float, grace: float):
    """Run ``command`` from the repo root, output to ``log_path``; returns ``(returncode, timed_out)``.

    On timeout the process group gets SIGTERM, then SIGKILL after ``grace`` s: Kit children outlive a killed parent.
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


def spawn_map(function, items, jobs: int = 1, chunksize: int = 1) -> list:
    """``[function(item) for item in items]``, over ``jobs`` spawned processes when ``jobs > 1``."""
    if jobs <= 1:
        return [function(item) for item in items]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, items, chunksize=chunksize))


def add_preset_args(parser, default=None) -> None:
    """``--sim_preset``, ``--physics`` and ``--renderer``, as ``realm.sim.presets.resolve_preset_from_args`` reads them."""
    from realm.sim.presets import DEFAULT_PRESET, PRESET_NAMES

    parser.add_argument("--sim_preset", default=default or DEFAULT_PRESET, choices=PRESET_NAMES)
    parser.add_argument("--physics", default=None)
    parser.add_argument("--renderer", default=None)


def add_launcher_args(parser) -> None:
    """The simulator launcher's arguments (Isaac Lab's)."""
    from realm.sim.launcher import add_realm_launcher_args

    add_realm_launcher_args(parser)
