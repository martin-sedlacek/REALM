"""Host decisions of the two builders (workstream C): DROID object frames (realm.sim.frames), the object cfg's
pure parts (realm.sim.object_rules), the scene builder's instance map / world strategy / root poses, the spawn
normaliser's predicates and the shared engine's step and reset rules (realm.sim.step_rules, importable
without torch or isaaclab). Dummy inputs in, expected outputs out; the simulator adapters are owed in the container."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments.spec import ObjectSpec
from realm.sim import frames
from realm.sim import step_rules as d


def _spec(position=(0.5, 0.1, 0.8), yaw=30.0, offset=(0.01, 0.0, 0.04), scale=1.0):
    extent = [0.1, 0.08, 0.12]
    return ObjectSpec(name="mug", role="main", kind="simready", asset="dishware_mug_a01", position=list(position),
                      orientation=list(Rotation.from_euler("z", yaw, degrees=True).as_quat()), native_extent=extent,
                      bounding_box=[scale * e for e in extent], native_origin_offset=list(offset))


# ---- frames -----------------------------------------------------------------------------------------------------

def test_prim_origin_and_aabb_centre_are_inverse():
    spec = _spec(scale=1.5)
    prim = frames.prim_origin(spec)
    np.testing.assert_allclose(prim, [0.5, 0.1, 0.8] - Rotation.from_quat(spec.orientation).apply([0.015, 0, 0.06]))
    np.testing.assert_allclose(frames.aabb_centre(spec, prim, spec.orientation), spec.position)
    other = [0.0, 0.02, 0.0]
    np.testing.assert_allclose(frames.aabb_centre(spec, frames.prim_origin(spec, other), spec.orientation, other),
                               spec.position)
    no_offset = _spec(offset=(0, 0, 0))
    no_offset.native_origin_offset = None
    np.testing.assert_array_equal(frames.prim_origin(no_offset), no_offset.position)


def test_view_root_pose_and_articulation_prim_pose_are_inverse():
    spec = _spec(scale=1.3)
    body = ((0.0, 0.0, 0.037), tuple(Rotation.from_euler("x", 90, degrees=True).as_quat()))
    pos, quat = frames.view_root_pose(spec, None, body)
    prim, prim_quat = frames.articulation_prim_pose(spec, pos, quat, body)
    np.testing.assert_allclose(prim, frames.prim_origin(spec), atol=1e-12)
    assert abs(abs(np.dot(prim_quat, spec.orientation)) - 1) < 1e-12
    pos, quat = frames.view_root_pose(spec, None, None)      # the body is the prim
    np.testing.assert_allclose(pos, frames.prim_origin(spec))
    assert quat == spec.orientation


def test_aabb_bounds_of_a_turned_box():
    lo, hi = frames.aabb_bounds([1, 2, 3], [0.2, 0.4, 0.6], Rotation.from_euler("z", 90, degrees=True).as_quat())
    np.testing.assert_allclose(lo, [0.8, 1.9, 2.7], atol=1e-12)
    np.testing.assert_allclose(hi, [1.2, 2.1, 3.3], atol=1e-12)


# ---- objects ----------------------------------------------------------------------------------------------------

def test_init_joint_q_prefers_the_planned_position():
    from realm.sim.object_rules import init_joint_q

    assert init_joint_q({"init_pos": 0.3, "init_openness": 1.0}, (0.0, 1.0)) == 0.3
    assert init_joint_q({"init_pos": None, "init_openness": 0.25}, (-0.2, 1.8)) == pytest.approx(0.3)
    assert init_joint_q({}, (5.0, 90.0)) == 5.0                     # degrees in, degrees out (twin USD limits)


def test_cylinder_dims_take_the_long_axis():
    from realm.sim.object_rules import cylinder_dims

    assert cylinder_dims([0.17, 0.02, 0.02]) == ("X", 0.01, 0.17)
    assert cylinder_dims([0.03, 0.05, 0.2]) == ("Z", 0.02, 0.2)


# ---- scene builder ----------------------------------------------------------------------------------------------

def test_nearest_env_ids_does_not_assume_instance_order():
    from realm.sim.scene_plan import nearest_env_ids

    origins = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], np.float32)
    instances = origins[[2, 0, 1]] + np.float32([0.3, -0.2, 0.7])
    assert nearest_env_ids(instances, origins, range(3), "obj") == [2, 0, 1]
    assert nearest_env_ids(instances[:2], origins, [0, 2], "obj") == [2, 0]   # an entity in some envs only
    with pytest.raises(RuntimeError, match=r"asset obj: instances resolve to envs \[0, 0\], expected \[0, 1\]"):
        nearest_env_ids(origins[[0, 0]], origins, [0, 1], "obj")


def test_world_strategy_per_engine(monkeypatch):
    from realm.sim import scene_plan as sb

    merged = SimpleNamespace(slots={"slot_0": []}, heterogeneous=True)
    hetero, uniform = SimpleNamespace(heterogeneous=True, slots={}), SimpleNamespace(heterogeneous=False, slots={})
    built = {}

    def build(plan, split_varying=False):
        built[plan] = split_varying
        return {"hetero": hetero, "uniform": uniform}[plan]

    monkeypatch.setattr(sb, "build_layout", build)
    monkeypatch.setattr(sb, "merge_view_variants", lambda layout: merged)
    monkeypatch.setattr(sb, "multi_env_variants", lambda layout: [])
    assert sb.world_strategy("hetero", "newton") == (merged, ("realm.sim.newton_worlds", "newton_uniform_worlds"))
    assert built["hetero"] is False                       # Newton merges variants into slots, no B1 split
    merged.slots = {}
    assert sb.world_strategy("hetero", "newton") == (merged, None)
    assert sb.world_strategy("hetero", "physx") == (hetero, ("realm.sim.physx_worlds", "physx_single_env_sources"))
    assert built["hetero"] is True                        # PhysX: B1's one prototype per env for a varying object
    assert sb.world_strategy("uniform", "physx") == (uniform, None)
    monkeypatch.setattr(sb, "multi_env_variants", lambda layout: ["bowl__v0"])
    with pytest.raises(ValueError, match="B1"):
        sb.world_strategy("hetero", "physx")
    import importlib.util
    from pathlib import Path

    for module, name in sb.WORLD_PATCHES.values():          # the adapter's lookups resolve
        assert f"def {name}(" in Path(importlib.util.find_spec(module).origin).read_text()


def test_target_root_poses_lift_and_offset_each_instance():
    from realm.sim.scene_plan import target_root_poses

    spec = _spec()
    body = ((0.0, 0.0, 0.03), (0.0, 0.0, 0.0, 1.0))
    origins = np.array([[0, 0, 0], [10, 0, 0]], np.float32)
    poses = target_root_poses([(1, spec, None, body, 0.02), (0, spec, [0, 0, 0], None, 0.0)], origins)
    assert poses.dtype == np.float32 and poses.shape == (2, 7)
    pos, quat = frames.view_root_pose(spec, None, body)
    np.testing.assert_allclose(poses[0, :3], pos + [10, 0, 0.02], atol=1e-6)
    np.testing.assert_allclose(poses[0, 3:], quat, atol=1e-7)
    np.testing.assert_allclose(poses[1, :3], spec.position, atol=1e-6)    # zero offset, no body, no lift
    # float32 sums in the order the torch writer used: origin (float32) + float32(position)
    assert poses[0, 0] == np.float32(10) + np.float32(pos[0])


# ---- spawn normaliser -------------------------------------------------------------------------------------------

def test_zero_range_joint_rule():
    from realm.sim.spawn_rules import zero_range

    assert zero_range(0.0, 0.0) and zero_range(12.5, 12.5)
    assert not zero_range(0.0, 90.0) and not zero_range(None, 0.0) and not zero_range(0.0, None)
    assert not zero_range(float("inf"), float("inf")) and not zero_range(float("nan"), float("nan"))


def test_simready_variant_sets_match_per_engine():
    from realm.sim.spawn_rules import carries_simready_variants

    sets = ["PhysX", "Newton", "MuJoCo", "Look"]
    assert carries_simready_variants(sets, "newton") and carries_simready_variants(sets, "physx")
    assert not carries_simready_variants(["PhysX", "Newton"], "newton") and not carries_simready_variants([], "physx")


# ---- shared engine ----------------------------------------------------------------------------------------------

def test_shared_decisions_import_without_the_simulator():
    import subprocess
    import sys

    code = ("import sys, realm.sim.step_rules, realm.sim.newton_setup, realm.sim.frames, realm.sim.object_rules,"
            " realm.sim.scene_handles, realm.sim.scene_plan;"
            "bad = [m for m in ('torch', 'isaaclab', 'warp', 'pxr') if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_pad_links_and_materials():
    assert d.hand_pad_links({"left": ["l_a", "l_b", "l_palm"], "right": ["r_a", "r_b"]}) == ["l_a", "l_b", "r_a", "r_b"]
    assert d.is_pad_material("LeftPadMaterial") and d.is_pad_material("pad_rubber")
    assert not d.is_pad_material("Steel")
    assert d.pad_mu(3.0) == 2.0 and d.pad_mu("1") == 1.0


def test_slew_rate_is_the_velocity_limit_per_substep():
    limits = np.array([[1.2, 0.0, -1.0, np.nan]], np.float32)
    rate = d.slew_rate(limits, 120)
    np.testing.assert_array_equal(rate, np.float32([[1.2 / np.float32(120), np.inf, np.inf, np.inf]]))
    assert rate.dtype == np.float32 and limits[0, 1] == 0.0     # the limits are not written


def test_start_rows():
    np.testing.assert_array_equal(d.start_rows(None, [1.0, 2.0], 3), [[1, 2]] * 3)
    np.testing.assert_array_equal(d.start_rows([[1, 2, 3, 4]], [0.0, 0.0], 2), [[1, 2], [3, 4]])


def test_initial_root_poses_compose_in_the_default_dtype():
    default = np.arange(14, dtype=np.float32).reshape(2, 7)
    origins = np.array([[10, 0, 0], [0, 10, 0]], np.float32)
    kept = d.initial_root_poses(default, None, 0.5, origins)
    np.testing.assert_array_equal(kept[:, :3], default[:, :3] + origins)                 # no lift without a pose
    assert kept.dtype == np.float32 and default[0, 0] == 0                              # the input is not written
    planned = d.initial_root_poses(default, [1, 2, 3, 0, 0, 0, 1], 0.02, origins)
    np.testing.assert_array_equal(planned[:, 2], np.float32(3) + np.float32(0.02))
    np.testing.assert_array_equal(planned[1, :3], np.float32([1, 12, 3.02]))
    np.testing.assert_array_equal(planned[:, 3:], [[0, 0, 0, 1]] * 2)


def test_a_placed_row_replaces_its_env_s_reset_pose():
    default = np.arange(14, dtype=np.float32).reshape(2, 7)
    origins = np.array([[10, 0, 0], [0, 10, 0]], np.float32)
    pose = d.initial_root_poses(default, None, 0.0, origins, [None, [1, 2, 3, 0, 0, 0, 1]])
    np.testing.assert_array_equal(pose[0], default[0] + np.r_[origins[0], [0] * 4])
    np.testing.assert_array_equal(pose[1], np.float32([1, 12, 3, 0, 0, 0, 1]))
    assert pose.dtype == np.float32


def test_a_planned_pose_is_a_spawn_pose():
    """``placed_root_pose`` is the spawn's frame chain (``SharedScene.parts`` / ``_articulated_cfg``): the box centre
    from the torso frame, the box orientation, then the root link back by its centre offset."""
    T = np.eye(4)
    T[:3, 3] = [0.1, -0.2, 0.9]
    record = dict(xy_torso=[0.3, 0.05], centre_z_above_table=0.04, orientation_torso_xyzw=[0, 0, 0, 1])
    pose = d.placed_root_pose(record, T, -0.1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(pose, [0.4, -0.15, 0.84, 0, 0, 0, 1])
    half = np.sqrt(0.5)
    turned = dict(record, orientation_torso_xyzw=[0, 0, half, half])          # 90 deg about z
    pose = d.placed_root_pose(turned, T, -0.1, (0.02, 0.0, 0.01), (1.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(pose[:3], [0.4, -0.15 - 0.02, 0.84 - 0.01], atol=1e-12)
    np.testing.assert_allclose(pose[3:], [0, 0, half, half], atol=1e-12)


def test_v_light_authors_the_wave_s_draw_and_turns_the_key_light():
    light = dict(scale=0.7, color=[1, 0.9, 0.8], tilt=30.0, azimuth=0.5)
    assert d.wave_light(dict(perturbation="V-LIGHT", episodes=[dict(light=light)])) is light
    assert d.wave_light(dict(perturbation="Default", episodes=[dict(light=None)])) is None
    w, x, y, z = d.key_light_quat_wxyz(30.0, 0.5)
    from scipy.spatial.transform import Rotation

    expected = Rotation.from_rotvec(np.radians(30.0) * np.array([-np.sin(0.5), np.cos(0.5), 0.0])).as_quat()
    np.testing.assert_allclose([x, y, z, w], expected, atol=1e-15)


def test_substep_plan():
    assert d.substep_plan(4, 1 / 240, True) == [(False, 1 / 240)] * 3 + [(True, 1 / 240)]
    assert d.substep_plan(2, 1 / 120, False) == [(False, 1 / 120)] * 2
