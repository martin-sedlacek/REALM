"""The shared host fakes behave like the simulator objects they stand in for."""
from __future__ import annotations

import numpy as np
import pytest

from realm.sim.arrays import N, T
from tests.fakes.sim_data import FakeArticulation, FakeCamera, FakeSensor
from tests.fakes.wave_env import FakeWaveEnv, StepResult


def test_articulation_data_reads_through_the_isaac_lab_boundary_helpers():
    robot = FakeArticulation(joint_names=["a", "b"], body_names=["hand"], joint_pos=[[0.1, 0.2], [0.3, 0.4]])
    assert robot.num_instances == 2
    assert np.array_equal(T(robot.data.joint_pos)[..., 1], [0.2, 0.4])
    snapshot = N(robot.data.joint_pos)
    snapshot[0, 0] = 9.0
    assert robot.data.joint_pos.torch[0, 0] == 0.1
    assert robot.find_joints(["b"]) == ([1], ["b"])
    assert robot.find_bodies(["hand"]) == ([0], ["hand"])


def test_writes_are_recorded_in_order_and_unknown_members_fail():
    robot = FakeArticulation(joint_names=["a"], joint_pos=[[0.0]])
    robot.write_joint_position_to_sim_index(np.zeros((1, 1)), env_ids=[0])
    robot.set_joint_position_target_index(np.ones((1, 1)))
    assert [name for name, *_ in robot.calls] == ["write_joint_position_to_sim_index",
                                                   "set_joint_position_target_index"]
    with pytest.raises(AttributeError):
        robot.not_a_member


def test_sensor_and_camera_expose_their_outputs():
    sensor = FakeSensor(net_normal_forces_w=np.zeros((2, 3, 3)))
    assert sensor.data.net_normal_forces_w.torch.shape == (2, 3, 3)
    camera = FakeCamera(rgb=np.full((1, 2, 2, 4), 7, np.uint8), info={"semantic_segmentation": {"idToLabels": {}}})
    rgb = camera.data.output["rgb"].torch[..., :3].cpu().numpy()
    assert rgb.shape == (1, 2, 2, 3) and rgb.dtype == np.uint8
    assert camera.data.info["semantic_segmentation"] == {"idToLabels": {}}


def test_wave_env_replays_its_script_and_refuses_to_overrun():
    steps = [StepResult(None, np.zeros((2, 1), bool), np.zeros(2, bool)),
             StepResult({"rgb": 1}, np.ones((2, 1), bool), np.ones(2, bool))]
    env = FakeWaveEnv(steps, reset_obs={"rgb": 0})
    assert env.num_envs == 2 and env.reset() == {"rgb": 0}
    assert env.step(np.zeros((2, 3)), render=False, passes=1) is steps[0]
    assert env.step(np.ones((2, 3)), render=True, passes=2).success.all()
    with pytest.raises(AssertionError):
        env.step(np.zeros((2, 3)), render=False, passes=1)
    env.close()
    assert env.calls == [("reset",), ("step", False, 1), ("step", True, 2), ("close",)]
