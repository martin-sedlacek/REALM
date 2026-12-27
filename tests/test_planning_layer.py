"""The planning layer's modules on plain inputs: the split of the plan-time helpers (footprints, legalize,
object_specs, nouns, geometry), with no catalogue and no sim."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from realm.assets import nouns
from realm.config.shared import DEFAULT_BBOX_EXTENT, PLACEMENT_FALLBACK_SEPARATION
from realm.environments import footprints, object_specs
from realm.environments.perturbations._context import refuse_if_unsupported
from realm.environments.spec import EnvSpec, ObjectSpec, RobotSpec
from realm.common import geometry

ROOT = Path(__file__).resolve().parents[1]
PERTURBATIONS = ROOT / "realm" / "environments" / "perturbations"


def block(name, xy, ext, role="distractor", yaw_quat=(0.0, 0.0, 0.0, 1.0)):
    return ObjectSpec(name=name, role=role, kind="primitive", primitive={"shape": "cube", "label": "red_block"},
                      position=[xy[0], xy[1], 0.8 + ext[2] / 2], orientation=list(yaw_quat), bounding_box=list(ext))


def stage(*objects):
    table = ObjectSpec(name="table", role="surface", kind="primitive", primitive={"shape": "cube"},
                       position=[0.6, 0.0, 0.4], bounding_box=[0.8, 1.2, 0.8])
    main = block("tile", (0.9, 0.5), (0.02, 0.02, 0.02), role="main")
    return EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, *objects, main], cameras=[], lights=[],
                   spawn_bbox={"x_min": 0.3, "x_max": 0.9, "y_min": -0.4, "y_max": 0.4, "z": 0.8})


def test_no_planning_module_imports_the_former_helpers_path():
    for path in [*PERTURBATIONS.glob("*.py"), *(ROOT / "realm" / "environments").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "realm.environments.perturbations._helpers", path


def test_refuse_if_unsupported_names_the_cell_and_passes_the_rest():
    refuse_if_unsupported("VB-MOBJ", "pick", {"VB-MOBJ": ("open_drawer",)}, "why.")
    with pytest.raises(NotImplementedError, match="VB-MOBJ does not support task_type 'open_drawer': why."):
        refuse_if_unsupported("VB-MOBJ", "open_drawer", {"VB-MOBJ": ("open_drawer",)}, "why.")


def test_object_cfgs_carry_the_env_frame_extent_and_positions_come_back_with_notes():
    turned = block("a", (0.5, 0.1), (0.1, 0.2, 0.04), yaw_quat=geometry.yaw_quat(np.pi / 2))
    unknown = ObjectSpec(name="u", role="distractor", kind="usd", usd_path="u.usd", position=[0.6, 0.0, 0.85])
    spec = stage(turned, unknown)
    cfgs = object_specs.object_cfgs([turned, unknown])
    assert cfgs[0]["bounding_box"] == pytest.approx([0.2, 0.1, 0.04])
    assert cfgs[1]["bounding_box"] == list(DEFAULT_BBOX_EXTENT)
    cfgs[0].update(position=[0.7, -0.2, 0.82], tight=True)
    cfgs[1].update(overflow=True)
    object_specs.apply_cfg_positions(spec, cfgs)
    assert spec.object("a").position == [0.7, -0.2, 0.82]
    assert spec.notes == [
        f"placement: a placed with a {PLACEMENT_FALLBACK_SEPARATION * 100:.0f} cm gap (no room at the normal separation)",
        "placement: u did not fit in the spawn bbox; placed elsewhere on the support",
    ]


def test_spec_from_entry_shrinks_only_an_oversize_draw():
    entry = SimpleNamespace(extent=[0.4, 0.2, 0.1], package="pkg", origin_offset=None, noun="mug", label="cup",
                            mass_kg=0.3)
    small = object_specs.spec_from_entry("d", "distractor", entry, [0, 0, 0], [0, 0, 0, 1], maximum_dim=0.5)
    big = object_specs.spec_from_entry("d", "distractor", entry, [0, 0, 0], [0, 0, 0, 1], maximum_dim=0.2)
    assert small.bounding_box is None and small.semantic_class == "mug"
    assert big.bounding_box == pytest.approx([0.2, 0.1, 0.05])
    assert object_specs.fit_extent([0.1, 0.1, 0.1], 0.0) == ([0.0, 0.0, 0.0], True)


def test_nouns_of_scene_objects_and_catalogue_entries():
    spec = stage(block("a", (0.5, 0.1), (0.05, 0.05, 0.05)))
    assert nouns.object_noun(spec.object("a")) == "red block"
    assert nouns.entry_noun(SimpleNamespace(noun=None, label="coffee_mug")) == "coffee mug"
    taken = nouns.scene_nouns(spec, besides=("table", "tile"))
    assert nouns.unambiguous([SimpleNamespace(noun="red block", label="x"), SimpleNamespace(noun="mug", label="x")],
                             taken)[0].noun == "mug"


def test_footprints_of_a_turned_object_and_its_crossings():
    a = block("a", (0.5, 0.0), (0.2, 0.1, 0.04), yaw_quat=geometry.yaw_quat(np.pi / 2))
    b = block("b", (0.5, 0.1), (0.05, 0.05, 0.04))
    spec = stage(a, b)
    assert footprints.env_extent(a) == pytest.approx([0.1, 0.2, 0.04])
    assert footprints.crossing(spec, a) == {"b"}
    assert not footprints.leaves_support(spec, a)
    assert footprints.spawn_centre(spec) == [0.6, 0.0, 0.8]


# ------------------------------------------------------------------------------------------------
# rotations: one home (realm.common.geometry), the folded duplicates bit-identical to the bodies they replaced
# ------------------------------------------------------------------------------------------------
def _quats(n=200, seed=7):
    q = np.random.default_rng(seed).normal(size=(n, 4))
    return [list(map(float, row)) for row in q] + [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]


def _old_resting_rotation(quat_xyzw):
    x, y, z, w = (float(v) for v in quat_xyzw)
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_resting_rotation_is_the_rows_of_geometry_bit_for_bit():
    from realm.environments.resting import _rotation

    for q in _quats():
        assert np.array_equal(_rotation(q), _old_resting_rotation(q))
        assert np.array_equal(_rotation(np.asarray(q, np.float32)), _old_resting_rotation(np.asarray(q, np.float32)))


def test_the_spec_extent_rows_and_the_camera_matrix_keep_their_expressions():
    from realm.environments import view_rules

    assert view_rules.camera_rotation is geometry.quat_to_matrix_xyzw_unnormalized
    for q in _quats():
        assert np.array_equal(np.array(geometry.quat_rows_xyzw(q)), _old_resting_rotation(q))
        if any(q):
            unit = np.asarray(q) / np.linalg.norm(q)
            assert np.allclose(view_rules.camera_rotation(unit), geometry.quat_to_matrix_xyzw(unit))


def test_xyzw_helpers_round_trip_through_scipy():
    euler = [0.1, -0.2, 0.3]
    assert geometry.quat_to_euler_xyz(geometry.euler_xyz_to_quat(euler)) == pytest.approx(euler)
    assert geometry.yaw_quat(np.pi / 2) == pytest.approx([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    assert geometry.rotate_extent([0.2, 0.1, 0.05], geometry.yaw_quat(np.pi / 2)) == pytest.approx([0.1, 0.2, 0.05])
    pos, quat = geometry.compose_pose([1, 0, 0], geometry.yaw_quat(np.pi / 2), [1, 0, 0], [0, 0, 0, 1])
    assert pos == pytest.approx([1, 1, 0]) and quat == pytest.approx(geometry.yaw_quat(np.pi / 2))
    robot = SimpleNamespace(position=[0.0, 0.0, 0.0], base_height=0.5, orientation=[0, 0, 0, 1])
    assert geometry.camera_pose_in_env([0, 0, 0.1], [0, 0, 0, 1], robot)[0] == pytest.approx([0, 0, 0.6])
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    noisy = geometry.add_rotation_noise(rng_a, [0, 0, 0, 1], [0.1, 0.1, 0.1], [-0.05] * 3, [0.05] * 3)
    assert np.all(np.abs(geometry.quat_to_euler_xyz(noisy)) <= 0.05 + 1e-9)
    rng_b.normal(size=3)
    assert rng_a.random() == rng_b.random()


# ------------------------------------------------------------------------------------------------
# PlanRequest: one record for a build_plan call; the keyword call still works and plans the same
# ------------------------------------------------------------------------------------------------
def test_a_plan_request_plans_what_the_keyword_call_plans():
    import dataclasses

    from realm.environments.planner import PlanRequest, build_plan

    task = "REALM_DROID10_TWIN/pick_spoon/default.yaml"
    request = PlanRequest(task, "V-SC", 2, np.random.default_rng(5), run_ids=[4, 5], seed=5)
    by_request = build_plan(request)
    by_keywords = build_plan(task, "V-SC", 2, np.random.default_rng(5), run_ids=[4, 5], seed=5)
    assert by_request.to_json(sort_keys=True) == by_keywords.to_json(sort_keys=True)
    assert by_request.run_ids == [4, 5]
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.num_envs = 3
    with pytest.raises(TypeError):
        build_plan(task, "Default", 1, np.random.default_rng(0), colour="red")
    with pytest.raises(ValueError, match="pose_workspace only applies to VB-POSE"):
        build_plan(dataclasses.replace(request, pose_workspace={}))


def test_the_default_catalogue_is_parsed_once_per_version_of_its_file(tmp_path, monkeypatch):
    import os
    import shutil

    from realm.assets import catalog as catalog_module
    from realm.environments.planner import default_catalog

    copy = tmp_path / "catalog.yaml"
    shutil.copy(catalog_module.DEFAULT_CATALOG_PATH, copy)
    monkeypatch.setattr(catalog_module, "DEFAULT_CATALOG_PATH", str(copy))
    first = default_catalog()
    assert default_catalog() is first and first.meta["path"] == str(copy)
    assert [e.package for e in first] == [e.package for e in catalog_module.Catalog.load(str(copy))]
    stat = os.stat(copy)
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert default_catalog() is not first
