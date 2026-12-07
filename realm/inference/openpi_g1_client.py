"Openpi G1 observations and optional batched inference."

from __future__ import annotations

import numpy as np

from realm.inference import openpi_g1
from realm.inference.chunks import ChunkClient
from realm.inference.utils import split_bimanual_state


class OpenPIG1Client(ChunkClient):
    parallel_observations = True

    def __init__(self, host="localhost", port=8000, horizon=15, jpeg=True, num_envs=1, batched=False,
                 action_dim=openpi_g1.ACTION_DIM):
        from openpi_client import image_tools

        if horizon < 1:
            raise ValueError("horizon must be positive")
        self.resize = image_tools.resize_with_pad
        self.action_dim = action_dim
        self.horizon, self.jpeg = horizon, jpeg
        self._connect(host, port, num_envs, batched)

    def request(self, i, obs, prompt):
        state = np.asarray(obs["state"][i], dtype=np.float32)
        arms, openings = split_bimanual_state(state, openpi_g1.ARM_DOF)
        images = obs["images"]
        request = openpi_g1.policy_observation(
            prompt, images["head_left"][i], images["left_wrist"][i], images["right_wrist"][i], arms, 1 - openings,
            resize=self.resize, jpeg=self.jpeg)
        request["observation/state"] = state
        return request

    def chunk(self, result):
        return openpi_g1.policy_actions_to_realm(result["actions"], self.action_dim)[: self.horizon]
