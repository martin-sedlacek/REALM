"""Host tests for tooling/common.py: JSON evidence files, container commands and timed cell runs."""
from __future__ import annotations

import argparse
import json
import os
import sys

from tooling import common


def test_write_json_is_atomic_and_creates_parents(tmp_path):
    path = tmp_path / "a" / "b" / "result.json"
    common.write_json(path, {"x": 1}, indent=1)
    assert path.read_text() == '{\n "x": 1\n}\n'
    common.write_json(path, [2], indent=None, newline=False)
    assert path.read_text() == "[2]"
    assert sorted(p.name for p in path.parent.iterdir()) == ["result.json"]


def test_container_command_wraps_srun_only_with_a_job():
    plain = common.container_command("tooling.physics.twin_cell", "--steps", 60)
    assert plain == [str(common.RUN_APPTAINER), "python", "-u", "-m", "tooling.physics.twin_cell", "--steps", "60"]
    stepped = common.container_command("m", jobid=42)
    assert stepped[:5] == ["srun", "--jobid=42", "--overlap", "--ntasks=1", "--cpus-per-task=8"]
    assert stepped[5:] == [str(common.RUN_APPTAINER), "python", "-u", "-m", "m"]


def test_run_logged_captures_output_and_kills_on_timeout(tmp_path):
    log = tmp_path / "run.log"
    code, timed_out = common.run_logged([sys.executable, "-c", "print('hello')"], log, dict(os.environ), 30, 1)
    assert (code, timed_out) == (0, False) and log.read_text() == "hello\n"
    code, timed_out = common.run_logged([sys.executable, "-c", "import time; time.sleep(30)"], log,
                                        dict(os.environ), 0.5, 1)
    assert timed_out and code != 0


def test_twin_names():
    assert len(common.TWIN_TASKS) == len(set(common.TWIN_TASKS)) == 10
    assert common.twin_config("pick_spoon") == "REALM_DROID10_TWIN/pick_spoon/default.yaml"
    assert common.twin_background("pick_spoon") == "hdri:twin__pick_spoon"
    for task in common.TWIN_TASKS:
        assert (common.ROOT / "realm/config/tasks" / common.twin_config(task)).is_file()


def test_add_preset_args_defaults():
    from realm.sim.presets import DEFAULT_PRESET

    parser = argparse.ArgumentParser()
    common.add_preset_args(parser)
    args = parser.parse_args([])
    assert (args.sim_preset, args.physics, args.renderer) == (DEFAULT_PRESET, None, None)
    parser = argparse.ArgumentParser()
    common.add_preset_args(parser, "physx")
    assert parser.parse_args([]).sim_preset == "physx"


def test_checkout_identity_is_readable():
    assert len(common.head_commit()) == 40
    assert isinstance(common.checkout_dirty(), bool)
    json.dumps(common.TWIN_TASKS)


def test_twin_tasks_per_robot():
    "DROID's audits plan all ten twins; a shared robot plans the twins it executes (not the drawers: DROID only)."
    drawers = ("open_drawer", "close_drawer")
    assert common.twin_tasks("DROID") == list(common.TWIN_TASKS)
    for robot in ("G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control"):
        assert common.twin_tasks(robot) == [t for t in common.TWIN_TASKS if t not in drawers]
    assert [t for t in common.TWIN_TASKS if not common.executes("DROID", t)] == []
    assert [t for t in common.TWIN_TASKS if not common.executes("G1D", t)] == list(drawers)
    assert {common.twin_task_type(t) for t in drawers} == set(drawers)
