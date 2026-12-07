"""Shared-engine plans as types (realm.environments.shared_plan): ``to_dict`` of ``from_dict`` of every plan the
shared planner builds serialises to the same JSON bytes as the plan itself, for every task under
config/tasks/<SUITE>/ and every perturbation, and for the wave dicts the shared engine reads from the DROID twins'
ScenePlans (``twin_transfer.shared_view``)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from realm.environments.capabilities import UnsupportedCell
from realm.environments.shared_planner import KINDS, build_plan
from realm.environments.task_specs import list_tasks
from realm.environments.shared_plan import EpisodePlan, SharedObject, SharedPlan, TaskSpec
from realm.environments.twin_transfer import shared_view
from realm.robots.manipulators import ROBOTS

ROBOT_NAMES = ("G1D", "YAM")
TWIN = "REALM_DROID10_TWIN/pick_spoon/default.yaml"
TWIN_KINDS = ("Default", "V-AUG", "B-HOBJ", "V-VIEW", "V-LIGHT", "V-BG")


def _bytes(plan: dict) -> bytes:
    return json.dumps(plan, sort_keys=True).encode()


def _round_trip(plan: dict) -> SharedPlan:
    typed = SharedPlan.from_dict(plan)
    assert _bytes(typed.to_dict()) == _bytes(plan)
    assert typed.to_dict() == plan
    assert SharedPlan.from_dict(typed.to_dict()) == typed
    return typed


@pytest.mark.parametrize("robot_name", ROBOT_NAMES)
@pytest.mark.sweep(dict(robot_name="YAM"))
def test_every_bimanual_task_and_perturbation_round_trips_byte_identically(robot_name):
    robot = ROBOTS[robot_name]()
    built = 0
    for task in list_tasks():
        for kind in KINDS:
            try:
                plan = build_plan(task, robot, np.random.default_rng(0), [0], kind)
            except UnsupportedCell:
                continue
            _round_trip(plan)
            built += 1
    assert built > len(list_tasks()) * len(KINDS) // 2


@pytest.mark.parametrize("kind", TWIN_KINDS)
def test_twin_wave_dicts_round_trip_with_their_extra_keys(kind):
    robot = ROBOTS["G1D"]()
    plan = shared_view(build_plan(TWIN, robot, np.random.default_rng(0), [3], kind, "studio"), robot)
    typed = _round_trip(plan)
    assert typed.twin and "robot_provenance" in typed.extra and typed.run_ids == [3]


def test_attributes_and_the_item_shim_read_the_same_values():
    plan = build_plan("G1/put_fruit_on_plate", ROBOTS["G1D"](), np.random.default_rng(3), [0, 1], "V-SC")
    typed = SharedPlan.from_dict(plan)
    assert isinstance(typed.task, TaskSpec) and isinstance(typed.episodes[0], EpisodePlan)
    assert all(isinstance(o, SharedObject) for o in (*typed.task.objects, *typed.pool))
    assert typed["episodes"][1]["run_id"] == typed.episodes[1].run_id == plan["episodes"][1]["run_id"]
    assert typed["task"]["name"] == typed.task.name == plan["task"]["name"]
    assert typed.task["nouns"] == plan["task"]["nouns"]
    assert typed.get("robot_provenance") == plan.get("robot_provenance")
    assert typed.get("absent", "default") == "default" and "absent" not in typed and "episodes" in typed
    with pytest.raises(KeyError):
        typed["absent"]


def test_the_types_own_their_containers():
    plan = build_plan("G1/put_fruit_on_plate", ROBOTS["G1D"](), np.random.default_rng(3), [0], "Default")
    typed = SharedPlan.from_dict(plan)
    plan["task"]["objects"][0]["bounding_box"][0] = -1.0
    out = typed.to_dict()
    assert out["task"]["objects"][0]["bounding_box"][0] != -1.0
    out["episodes"][0]["poses"]["x"] = 1
    assert "x" not in typed.episodes[0].poses


def test_a_missing_named_key_is_refused():
    with pytest.raises(KeyError, match="EpisodePlan: missing \\['room'\\]"):
        EpisodePlan.from_dict(dict(run_id=0, prompt="p", poses={}, camera=None, light=None))
