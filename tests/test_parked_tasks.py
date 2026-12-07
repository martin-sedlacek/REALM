"""Every DROID task that ``realm.environments.availability`` refuses to run is skipped by name by the simulator
suites (``tests._paths.droid_task_available`` / ``droid_scene_cells``); every other twin runs. Host only."""
from __future__ import annotations

import pytest

from realm.config.shared import DRAWER_TASK_TYPES
from realm.environments.availability import require_droid_task_execution
from realm.environments.planner import load_task_config
from tests._paths import droid_scene_cells, droid_task_available, droid_task_built, droid_task_cfg, eval_const_list
from tests._registered import needs_shared, profiles, registered

TASKS = eval_const_list("SUPPORTED_TASKS")


def _refused(task):
    "Whether availability refuses ``task`` by its config path or by its declared task type."
    try:
        require_droid_task_execution(droid_task_cfg(task), load_task_config(droid_task_cfg(task))["task_type"],
                                     robot="DROID")
    except NotImplementedError:
        return True
    return False


@pytest.mark.parametrize("task", TASKS)
def test_a_task_runs_in_a_simulator_suite_exactly_when_availability_allows_it(task):
    assert droid_task_built(task)
    assert droid_task_available(task) is not _refused(task)


def test_the_scene_suite_skips_every_refused_task_by_name_and_runs_the_rest():
    cells, skipped = droid_scene_cells(TASKS)
    refused = [task for task in TASKS if _refused(task)]
    from realm.environments.availability import accepted_task_types

    assert {load_task_config(droid_task_cfg(task))["task_type"] for task in refused} == \
        set(DRAWER_TASK_TYPES) - set(accepted_task_types("DROID"))
    assert [label for label, _ in skipped] == [f"[{TASKS.index(t)}] task {TASKS.index(t)} {t}" for t in refused]
    assert all(reason.startswith("parked: ") for _, reason in skipped)
    assert cells == [(f"task {i} {t}", droid_task_cfg(t)) for i, t in enumerate(TASKS) if t not in refused]


def test_robot_task_lists_are_data_and_park_the_drawers_for_every_robot_but_droid():
    "The gate reads robot data (realm/config/robot_tasks.yaml); DROID executes the drawers (R1.7), no other robot."
    from realm.config.shared import TASK_TYPES
    from realm.environments.availability import accepted_task_types, droid_robot
    from tooling.physics.twin_matrix import ROBOTS as MATRIX_ROBOTS

    for robot in registered(*MATRIX_ROBOTS, *profiles()):
        accepted = accepted_task_types(robot)
        if robot == "DROID":
            assert set(accepted) == set(TASK_TYPES), robot
            continue
        assert set(accepted) <= set(TASK_TYPES) and not set(accepted) & set(DRAWER_TASK_TYPES), robot
        for task_type in DRAWER_TASK_TYPES:
            with pytest.raises(NotImplementedError, match=f"DROID {task_type} is parked"):
                require_droid_task_execution(task_type=task_type, robot=robot)
        for task_type in accepted:
            require_droid_task_execution(task_type=task_type, robot=robot)
    # a --robot settings name resolves to its definition's name, the key of the robot data
    assert {droid_robot(s) for s in ("DROID", "DROID_ee_control", "DROID_ee_delta_control")} == {"DROID"}


@needs_shared
def test_a_shared_robot_is_refused_a_parked_twin_at_plan_time():
    import numpy as np

    from realm.environments.shared_planner import build_plan

    with pytest.raises(NotImplementedError, match="DROID open_drawer is parked"):
        build_plan(droid_task_cfg("open_drawer"), profiles()["G1D"](), np.random.default_rng(0), [0], "Default",
                   "hdri:twin__open_drawer", seed=0)
