"""ObjectStateReader's arrays feed the DROID Snapshot directly and equal the per-env ObjectStates."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments.object_snapshot import ObjectStateReader
from realm.environments.scoring import Snapshot
from realm.environments.spec import EnvState, ObjectSpec
from realm.environments.env_logic import task_progressions
from tests.fakes.droid_progression import TaskProgression, body_from_objects
from tests.test_scoring_equivalence import droid_wave


def _plan(count, rng):
    "``count`` envs, each with a rigid main, an articulated target and a fixed distractor, shuffled clones."
    handles, poses, joints = [{} for _ in range(count)], {}, {}
    for key in ("main", "target", "fixed"):
        poses[key] = rng.normal(size=(count, 3)), Rotation.random(count, random_state=rng).as_quat()
        joints[key] = rng.normal(size=(count, 2)).astype(np.float32)
        perm = rng.permutation(count)
        for i in range(count):
            spec = ObjectSpec(name=key, role="distractor", kind="primitive", position=rng.normal(size=3).tolist(),
                              orientation=Rotation.random(random_state=rng).as_quat().tolist(),
                              bounding_box=[.1, .2, .3], primitive={"shape": "cube"},
                              native_origin_offset=[.01, -.02, .04] if key == "main" else None,
                              fixed_base=key == "fixed")
            handles[i][key] = SimpleNamespace(
                spec=spec, key=key, inst=int(perm[i]), has_view=True, articulated=key == "target", joint_id=1,
                joint_limits=(-1., 1.) if key == "target" else None, origin_offset=None, root_link_offset=None)
    return handles, poses, joints


@pytest.mark.parametrize("count", [1, 5])
def test_read_is_the_array_rows_per_env(count):
    rng = np.random.default_rng(count)
    handles, poses, joints = _plan(count, rng)
    origins = rng.normal(size=(count, 3))
    reader = ObjectStateReader(handles)
    rows = reader.read_arrays(poses, joints, origins)
    states = ObjectStateReader(handles).read(poses, joints, origins)
    for (env_i, name, _), centre, quat, low, high in zip(reader.records, rows.centres, rows.quats, rows.low, rows.high):
        state = states[env_i][name]
        for value, wanted in ((centre, state.position), (quat, state.orientation), (low, state.aabb_min),
                              (high, state.aabb_max)):
            np.testing.assert_array_equal(value, wanted)
        assert state.joint_pos == (float(joints[name][handles[env_i][name].inst, 1]) if name == "target" else None)
    for name in ("main", "target"):
        body = reader.body(rows, [name] * count)
        reference = body_from_objects(name, [env[name] for env in states])
        for field in ("position", "orientation", "aabb_min", "aabb_max", "joint_pos", "joint_limits"):
            np.testing.assert_array_equal(getattr(body, field), getattr(reference, field), err_msg=field)


def test_a_snapshot_built_from_reader_arrays_scores_as_the_per_env_ladders():
    count, rng = 6, np.random.default_rng(9)
    handles, poses, joints = _plan(count, rng)
    origins = np.zeros((count, 3))
    reader = ObjectStateReader(handles)
    stages = list(task_progressions()["put"])
    scorer = droid_wave("put", stages, count)
    ladders = [TaskProgression("put", "main", "target") for _ in range(count)]
    for _ in range(30):
        poses["main"][0][:] = poses["target"][0] + rng.normal(0, .08, (count, 3))
        rows = reader.read_arrays(poses, joints, origins)
        states = reader.read(poses, joints, origins)
        main, target = reader.body(rows, ["main"] * count), reader.body(rows, ["target"] * count)
        fingers = main.position[:, None] + rng.normal(0, .05, (count, 2, 3))
        finger_force = np.where(rng.random((count, 2)) < .7, 1.0, 0.0)
        main_force = np.where(rng.random(count) < .7, 1.0, 0.0)
        gripper = rng.uniform(0, .8, count)
        snapshot = Snapshot(main=main, target=target, finger_points=fingers, finger_force=finger_force,
                            main_force=main_force, target_force=None, gripper_q=gripper,
                            ee_position=np.zeros((count, 3)), ee_orientation=np.tile([0., 0, 0, 1], (count, 1)),
                            joint_pos=np.zeros((count, 7)), env_contact=np.zeros(count, bool),
                            self_contact=np.zeros(count, bool))
        expected = [ladder.update(EnvState(
            objects=states[i], finger_positions=fingers[i], gripper_joint_pos=float(gripper[i]),
            ee_position=np.zeros(3), ee_orientation=np.array([0., 0, 0, 1]), joint_pos=np.zeros(7),
            finger_contact_force={"main": finger_force[i]}, robot_contact_force={"main": float(main_force[i])},
            robot_env_contact=False, robot_self_contact=False)) for i, ladder in enumerate(ladders)]
        np.testing.assert_array_equal(scorer.update(snapshot), expected)
    assert scorer.one.ladder.done.any()
