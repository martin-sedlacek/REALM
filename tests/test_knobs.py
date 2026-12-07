"""Knob groups, the plan knobs' task edits, the stand-in shapes and the registry's import boundary (host only)."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from pathlib import Path
import subprocess
import sys

import pytest

from realm.assets.registry import stand_in_categories, stand_in_shape
from realm.config.knobs import BimanualKnobs, DebugKnobs, PlanKnobs, RenderKnobs, RobotKnobs
from realm.environments import task_specs

GROUPS = (PlanKnobs, RobotKnobs, RenderKnobs, DebugKnobs)


def test_groups_partition_the_flat_knobs():
    names = [f.name for group in GROUPS for f in fields(group)]
    assert len(names) == len(set(names)) == 41
    assert set(names) == {f.name for f in fields(BimanualKnobs)}
    assert {f.name for f in fields(PlanKnobs)} == {"asset_swap", "artic_scale", "object_scale", "block_size"}


def test_group_views_and_isinstance():
    knobs = BimanualKnobs(block_size=0.04, look="real", rubric_trace=5, torso_pitch=0.1)
    assert all(isinstance(knobs, group) for group in GROUPS)
    assert knobs.plan == PlanKnobs(block_size=0.04)
    assert knobs.render == RenderKnobs(look="real")
    assert knobs.debug == DebugKnobs(rubric_trace=5)
    assert knobs.robot == RobotKnobs(torso_pitch=0.1)
    merged = {**knobs.plan.as_dict(), **knobs.robot.as_dict(), **knobs.render.as_dict(), **knobs.debug.as_dict()}
    assert merged == knobs.as_dict()
    with pytest.raises(FrozenInstanceError):
        knobs.plan.block_size = 1.0


def test_group_from_env_reads_only_its_fields():
    environ = {"BIMAN_BLOCK_SIZE": "0.03", "BIMAN_LOOK_GAIN_HEAD": "1,2,3", "BIMAN_RUBRIC_TRACE": "5",
               "BIMAN_PHYS_AUDIT": "1", "BIMAN_GRASP_TRACE": "3",   # retired: not read
               "BIMAN_EXPERT_SPEED": "2", "BIMAN_ASSET_SWAP": ""}
    assert PlanKnobs.from_env(environ) == PlanKnobs(block_size=0.03)
    assert RenderKnobs.from_env(environ).look_gain_head == (1.0, 2.0, 3.0)
    assert DebugKnobs.from_env(environ) == DebugKnobs(rubric_trace=5)
    assert RobotKnobs.from_env(environ) == RobotKnobs(expert_speed=2.0)
    flat = BimanualKnobs.from_env(environ)
    assert flat.plan == PlanKnobs.from_env(environ) and flat.robot == RobotKnobs.from_env(environ)
    assert RenderKnobs(head_k=[1, 2, 3, 4]).head_k == (1, 2, 3, 4)


def test_scale_factor_first_matching_prefix():
    factors = {"cup": "2", " bowl": "0.5", "cu": "3"}
    assert task_specs.scale_factor("cup_red", factors) == 2.0
    assert task_specs.scale_factor("bowl", factors) == 0.5
    assert task_specs.scale_factor("plate", factors) == 1.0


def test_resizable_block_is_a_named_primitive_cube():
    cube = dict(name="green_block", asset=dict(source="primitive", primitive_type="Cube"))
    assert task_specs.resizable_block(cube)
    assert not task_specs.resizable_block(dict(cube, name="green_cube"))
    assert not task_specs.resizable_block(dict(cube, asset=dict(source="primitive", primitive_type="Cylinder")))
    assert not task_specs.resizable_block(dict(cube, asset=dict(source="primitive")))


def _spec(*objects):
    return dict(name="t", objects=[dict(orientation_torso_xyzw=[0, 0, 0, 1], **o) for o in objects])


def test_prepare_spec_applies_plan_knobs():
    block = dict(name="red_block", bounding_box=[0.05] * 3, centre_z_above_table=0.025, scale=[0.05] * 3,
                 asset=dict(source="primitive", primitive_type="Cube"))
    cup = dict(name="cup", bounding_box=[0.1, 0.1, 0.2], centre_z_above_table=0.1,
               asset=dict(source="primitive", primitive_type="Cylinder"))
    spec = _spec(block, cup)
    assert task_specs.prepare_spec(spec, PlanKnobs()) == task_specs.load_spec(spec)
    out = task_specs.prepare_spec(spec, PlanKnobs(block_size=0.04, object_scale="cup=2"))
    assert out["objects"][0]["bounding_box"] == [0.04] * 3 and out["objects"][0]["scale"] == [0.04] * 3
    assert out["objects"][0]["centre_z_above_table"] == 0.02
    assert out["objects"][1]["bounding_box"] == [0.2, 0.2, 0.4] and out["objects"][1]["centre_z_above_table"] == 0.2
    # a BimanualKnobs (what a robot carries) is a PlanKnobs
    assert task_specs.prepare_spec(spec, BimanualKnobs(block_size=0.04, object_scale="cup=2")) == out
    with pytest.raises(ValueError):
        task_specs.prepare_spec(spec, PlanKnobs(object_scale="cup"))   # malformed entries still raise


def test_resolve_object_asset_swap():
    obj = dict(name="x", asset=dict(source="registry", key="food_produce_apple_b01", category="apple"))
    out = task_specs.resolve_object(obj, PlanKnobs(asset_swap="food_produce_apple_b01=palatial_d00407_apricot,junk"))
    assert out["asset"] == dict(source="registry", key="palatial_d00407_apricot", category="plum")
    assert out["swapped_from"] == "food_produce_apple_b01" and obj["asset"]["category"] == "apple"


def test_stand_in_shape_table():
    cats = dict(containers={"bowl"}, flat={"plate"}, round={"apple"})
    shape = lambda source, category, bbox=(0.1, 0.1, 0.1), **a: stand_in_shape(dict(source=source, **a), category,
                                                                             list(bbox), cats)
    assert shape("generated", "apple") == "OpenBox"
    assert shape("primitive", None) == "Cube"
    assert shape("primitive", None, primitive_type="Sphere") == "Sphere"
    assert shape("registry", "bowl") == "OpenBox"
    assert shape("registry", "plate") == "Cylinder"
    assert shape("registry", "apple", (0.1, 0.08, 0.1)) == "Cylinder"
    assert shape("registry", "apple", (0.1, 0.06, 0.1)) == "Cube"    # |dx - dy| 0.04 >= 0.3 x 0.1: not round
    assert shape("registry", "mug") == "Cube"


def test_stand_in_categories_file():
    cats = stand_in_categories()
    assert [len(cats[k]) for k in ("containers", "flat", "round")] == [26, 1, 21]
    assert {"klt", "mug", "realm_usd_bottle"} <= cats["containers"] and cats["flat"] == {"plate"}
    assert {"apple", "pen", "dahlia_flower"} <= cats["round"]
    assert not (cats["containers"] & cats["round"])


def test_registry_lives_in_assets_and_assets_do_not_import_environments():
    from realm.assets import registry as bimanual_registry

    assert task_specs.registry is bimanual_registry.registry
    code = "import sys, realm.assets.registry_fetch; print(any(m.startswith('realm.environments') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "False", out.stderr

