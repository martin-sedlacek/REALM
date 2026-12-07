"""Engine-independent parts of the twin cell's two physics read-backs (tooling/physics/twin_engines.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tooling.physics import twin_engines
from tooling.physics.twin_matrix import digest, saved_plan


def _sampled(shape, count=200000, seed=0):
    "Dense own-frame surface samples of an analytic collider."
    rng = np.random.default_rng(seed)
    unit = rng.normal(size=(count, 3))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    radius, half, axis = shape["radius"], shape.get("height", 0.0)/2, shape.get("axis", 2)
    others = [i for i in range(3) if i != axis]
    if shape["type"] == "sphere":
        return radius*unit
    angle = rng.uniform(0, 2*np.pi, count)
    points = np.zeros((count, 3))
    points[:, others[0]], points[:, others[1]] = radius*np.cos(angle), radius*np.sin(angle)
    if shape["type"] == "cylinder":
        points[:, axis] = rng.choice([-half, half], count)
    elif shape["type"] == "cone":
        points[:, axis] = -half
        points[0] = 0.0
        points[0, axis] = half
    else:   # capsule: a sphere swept along the axis
        points = radius*unit
        points[:, axis] += rng.choice([-half, half], count)
    return points


@pytest.mark.parametrize("shape", [
    dict(type="sphere", radius=0.07),
    dict(type="cylinder", radius=0.03, height=0.2, axis=0),
    dict(type="capsule", radius=0.02, height=0.1, axis=1),
    dict(type="cone", radius=0.05, height=0.12, axis=2),
])
def test_analytic_collider_bounds_match_dense_samples_under_a_rigid_pose(shape):
    rotation = Rotation.from_euler("xyz", [0.4, -0.9, 1.7]).as_matrix()
    translation = np.array([0.3, -0.2, 0.8])
    local = Rotation.from_euler("xyz", [0.2, 0.5, -0.3]).as_matrix()*1.5   # uniform scale in the collider's frame
    offset = np.array([0.01, 0.02, -0.03])
    lower, upper = twin_engines.primitive_bounds(dict(shape, linear=local, offset=offset), rotation, translation)
    world = (_sampled(shape) @ local.T + offset) @ rotation.T + translation
    np.testing.assert_allclose(lower, world.min(0), atol=2e-3)
    np.testing.assert_allclose(upper, world.max(0), atol=2e-3)
    assert (lower <= world.min(0)+1e-9).all() and (upper >= world.max(0)-1e-9).all()


def test_mesh_collider_bounds_are_its_posed_scaled_vertices():
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], float)
    scale = np.diag([1.0, 0.5, 2.0])
    rotation = Rotation.from_euler("y", 0.7).as_matrix()
    translation = np.array([-0.3, 0.2, 1.0])
    lower, upper = twin_engines.primitive_bounds(
        dict(type="points", points=points, linear=scale, offset=np.zeros(3)), rotation, translation)
    world = (points @ scale.T) @ rotation.T + translation
    np.testing.assert_allclose(lower, world.min(0), atol=1e-12)
    np.testing.assert_allclose(upper, world.max(0), atol=1e-12)


def test_tilt_ignores_a_turn_about_the_vertical_and_reads_a_fallen_object():
    authored = Rotation.from_euler("z", 0.6)
    turned = Rotation.from_euler("z", 2.1)*authored
    fallen = Rotation.from_euler("x", np.pi/2)*authored
    assert twin_engines.tilt_deg(authored.as_quat(), turned.as_quat()) < 1e-5
    assert twin_engines.tilt_deg(authored.as_quat(), fallen.as_quat()) == pytest.approx(90.0, abs=1e-5)


def test_host_monitor_applies_the_near_spawn_rule_and_flags_nonfinite_bodies():
    labels = ["/World/envs/env_0/Robot/link", "/World/envs/env_0/a", "/World/envs/env_0/b", "/World/envs/env_0/c"]
    objects = np.array(["/Robot" not in label for label in labels])
    poses = np.tile([0, 0, 1.0, 0, 0, 0, 1.0], (4, 1))
    initial_z = poses[:, 2].copy()
    velocities = np.zeros((4, 6))
    velocities[:, 0] = [9.0, 2.0, 2.0, 0.5]
    poses[2, 2] = 0.85          # more than 0.10 m below its spawn height: falling, not ejected
    peaks, invalid = np.zeros(4), np.zeros(4, bool)
    twin_engines.near_spawn_peaks(peaks, invalid, poses, velocities, objects, initial_z)
    np.testing.assert_allclose(peaks, [0.0, 2.0, 0.0, 0.5])
    poses[3, 4] = np.nan
    twin_engines.near_spawn_peaks(peaks, invalid, poses, velocities, objects, initial_z)
    record = twin_engines.monitor_result(labels, peaks, invalid, 2)
    assert invalid.tolist() == [False, False, False, True] and record["ticks"] == 2
    assert [row["body"] for row in record["failures"]] == [labels[1], labels[3]]
    assert "spawn_contacts" not in record and record["peak_level_mps"] == 2.0


def test_saved_plan_is_taken_unchanged_and_records_whether_the_planner_reproduces_it(tmp_path):
    plan = dict(env_specs=[dict(instruction="pick")], seed=0)
    cell = dict(robot="DROID", task="t", kind="Default", seed=0, key="DROID/t/Default/seed_0")
    path = tmp_path/cell["key"]/"input.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(cell, plan=plan, plan_sha256=digest(plan), source=dict(commit="abc"))))
    same = saved_plan(tmp_path, dict(cell, status="ready", plan=plan, plan_sha256=digest(plan)))
    assert same["plan"] == plan and same["plan_origin"]["reproduced"] and same["plan_origin"]["source"] == dict(commit="abc")
    drifted = saved_plan(tmp_path, dict(cell, status="ready", plan={}, plan_sha256=digest({})))
    assert drifted["plan"] == plan and drifted["plan_sha256"] == digest(plan) and not drifted["plan_origin"]["reproduced"]
    assert saved_plan(tmp_path, dict(cell, key="DROID/t/Default/seed_1", status="ready"))["status"] == "missing"
    path.write_text(json.dumps(dict(cell, plan=dict(plan, seed=1), plan_sha256=digest(plan), source={})))
    assert saved_plan(tmp_path, dict(cell, status="ready"))["status"] == "error"
