"""Host-safe tests for the Gymnasium-compatible RealmGymEnv wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from realm.environments.spec import Observation
from realm.gym_env import RealmGymEnv, observation_to_dict
from realm.run.wave import StepResult


class _FakeEnv:
    def __init__(self, num_envs: int = 2, succeed_at: int = 2):
        self.num_envs = num_envs
        self.stage_names = ("REACH", "GRASP")
        self.succeed_at = succeed_at
        self.steps = 0
        self.closed = False
        self.last_actions = None
        self.last_ended = None

    def _obs(self) -> Observation:
        n = self.num_envs
        return Observation(
            base_im=np.zeros((n, 4, 4, 3), dtype=np.uint8),
            base_im_second=None,
            wrist_im=np.zeros((n, 4, 4, 3), dtype=np.uint8),
            joint_pos=np.zeros((n, 7), dtype=np.float32),
            gripper=np.zeros((n,), dtype=np.float32),
            ee_pos=np.zeros((n, 3), dtype=np.float32),
            ee_quat=np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
            images_fresh=True,
        )

    def reset(self):
        self.steps = 0
        return self._obs()

    def step(self, actions, render=False, passes=1, ended=None):
        self.steps += 1
        self.last_actions = actions
        self.last_ended = None if ended is None else ended.copy()
        success = np.full(self.num_envs, self.steps >= self.succeed_at, dtype=bool)
        stages = np.column_stack([np.ones(self.num_envs, dtype=bool), success])
        return StepResult(self._obs(), stages, success)

    def close(self):
        self.closed = True


def test_gym_env_reset_step_terminate_and_close():
    fake = _FakeEnv(num_envs=2, succeed_at=2)
    with RealmGymEnv(fake, max_steps=5, control_mode="joint") as env:
        obs, info = env.reset()
        assert set(obs) == {"base_im", "wrist_im", "joint_pos", "gripper", "ee_pos", "ee_quat"}
        assert info["stage_names"] == ("REACH", "GRASP")
        assert info["step"] == 0

        obs, reward, terminated, truncated, info = env.step(np.zeros((2, 8)))
        assert reward.tolist() == [0.0, 0.0]
        assert terminated.tolist() == [False, False]
        assert truncated.tolist() == [False, False]

        obs, reward, terminated, truncated, info = env.step(np.zeros((2, 8)))
        assert reward.tolist() == [1.0, 1.0]
        assert terminated.tolist() == [True, True]
        assert truncated.tolist() == [False, False]
    assert fake.closed


def test_gym_env_single_env_1d_action_and_truncation():
    fake = _FakeEnv(num_envs=1, succeed_at=99)
    env = RealmGymEnv(fake, max_steps=2, control_mode="ee_delta")
    env.reset()
    _, _, term1, trunc1, _ = env.step(np.zeros(7))
    assert not term1[0] and not trunc1[0]
    _, _, term2, trunc2, _ = env.step(np.zeros(7))
    assert not term2[0] and trunc2[0]
    assert fake.last_actions.shape == (1, 7)


def test_gym_env_rejects_bad_action_shape_and_control_mode():
    fake = _FakeEnv(num_envs=2)
    with pytest.raises(ValueError, match="control_mode"):
        RealmGymEnv(fake, control_mode="bogus")
    env = RealmGymEnv(fake, control_mode="joint")
    env.reset()
    with pytest.raises(ValueError, match="expected action shape"):
        env.step(np.zeros((2, 7)))


def test_observation_to_dict_includes_optional_channels():
    obs = Observation(
        base_im=np.zeros((1, 2, 2, 3), dtype=np.uint8),
        base_im_second=np.ones((1, 2, 2, 3), dtype=np.uint8),
        wrist_im=np.zeros((1, 2, 2, 3), dtype=np.uint8),
        joint_pos=np.zeros((1, 7), dtype=np.float32),
        gripper=np.zeros((1,), dtype=np.float32),
        ee_pos=np.zeros((1, 3), dtype=np.float32),
        ee_quat=np.zeros((1, 4), dtype=np.float32),
        images_fresh=True,
        depth={"external_0": np.zeros((1, 2, 2))},
        masks={"external_0": np.zeros((1, 2, 2), dtype=np.int32)},
        mask_labels={"external_0": {1: "cube"}},
    )
    d = observation_to_dict(obs)
    assert {"base_im_second", "depth", "masks", "mask_labels"} <= set(d)
