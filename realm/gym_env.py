"""Thin Gymnasium-compatible wrapper around :class:`realm.environments.env.Env`.

Host-importable: ``gymnasium`` is optional at import time (subclassed when present, e.g. inside
the Isaac Lab container). Exposes standard ``reset() -> (obs, info)`` and
``step(action) -> (obs, reward, terminated, truncated, info)`` over a wave of ``N`` parallel envs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import gymnasium as _gym
    _BASE_ENV: type = _gym.Env
except ImportError:
    _gym = None
    _BASE_ENV = object


ACTION_DIMS = {"joint": 8, "ee_absolute": 7, "ee_delta": 7}


def observation_to_dict(obs) -> dict[str, Any]:
    """Convert a REALM :class:`Observation` to a plain dict suitable for Gymnasium / RL harnesses."""
    out: dict[str, Any] = {
        "base_im": obs.base_im,
        "wrist_im": obs.wrist_im,
        "joint_pos": np.asarray(obs.joint_pos, dtype=np.float32),
        "gripper": np.asarray(obs.gripper, dtype=np.float32),
        "ee_pos": np.asarray(obs.ee_pos, dtype=np.float32),
        "ee_quat": np.asarray(obs.ee_quat, dtype=np.float32),
    }
    if obs.base_im_second is not None:
        out["base_im_second"] = obs.base_im_second
    if obs.depth is not None:
        out["depth"] = obs.depth
    if obs.masks is not None:
        out["masks"] = obs.masks
    if obs.mask_labels is not None:
        out["mask_labels"] = obs.mask_labels
    return out


class RealmGymEnv(_BASE_ENV):
    """Gymnasium-style interface over a built REALM ``Env``.

    Actions have shape ``(N, action_dim)`` (or ``(action_dim,)`` when ``N == 1``) in the active
    control mode's layout (:doc:`wiki/Evaluating-Policies`). Rewards are sparse binary success
    (``1.0`` when all ladder stages hold, else ``0.0``).
    """

    def __init__(self, env, *, max_steps: int = 500, render: bool = True, render_passes: int = 1,
                 control_mode: str = "joint"):
        if control_mode not in ACTION_DIMS:
            raise ValueError(f"unknown control_mode {control_mode!r}; choose from {tuple(ACTION_DIMS)}")
        self.env = env
        self.num_envs: int = env.num_envs
        self.max_steps = int(max_steps)
        self.render_enabled = bool(render)
        self.render_passes = int(render_passes)
        self.control_mode = control_mode
        self.action_dim = ACTION_DIMS[control_mode]
        self._step_count = 0
        self._ended = np.zeros(self.num_envs, dtype=bool)
        if _gym is not None:
            self.action_space = _gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.num_envs, self.action_dim), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None and _gym is not None and hasattr(super(), "reset"):
            super().reset(seed=seed)
        self._step_count = 0
        self._ended = np.zeros(self.num_envs, dtype=bool)
        obs = self.env.reset()
        info = {
            "stage_names": tuple(self.env.stage_names),
            "step": 0,
        }
        return observation_to_dict(obs), info

    def step(self, action) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        arr = np.asarray(action, dtype=np.float32)
        if self.num_envs == 1 and arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"expected action shape {(self.num_envs, self.action_dim)}, got {arr.shape}")
        result = self.env.step(arr, render=self.render_enabled, passes=self.render_passes, ended=self._ended)
        self._step_count += 1
        success = np.asarray(result.success, dtype=bool)
        terminated = success.copy()
        truncated = np.full(self.num_envs, self._step_count >= self.max_steps, dtype=bool) & ~terminated
        self._ended = self._ended | terminated | truncated
        reward = success.astype(np.float32)
        info = {
            "stages": result.stages,
            "stage_names": tuple(self.env.stage_names),
            "success": success,
            "step": self._step_count,
        }
        return observation_to_dict(result.obs), reward, terminated, truncated, info

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> RealmGymEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
