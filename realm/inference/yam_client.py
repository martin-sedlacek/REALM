"""YAM policy transports using the shared websocket action-chunk queue."""

from __future__ import annotations

from realm.inference import openpi_yam, yamlab
from realm.inference.chunks import ChunkClient
from realm.inference.utils import split_bimanual_state


class YamClient(ChunkClient):
    def __init__(self, robot, model_type="openpi_yam", host="localhost", port=8000, horizon=16, num_envs=1,
                 batched=False):
        if robot.action_dim != openpi_yam.STATE_DIM:
            raise ValueError("YAMLab and yam_pi05 policies require a bimanual YAM profile")
        if horizon < 1:
            raise ValueError("horizon must be positive")
        from openpi_client import image_tools

        self.yamlab = model_type == "yamlab"
        self.parallel_observations = not self.yamlab
        self.open_qpos = robot.finger_open_positions["left"][0]
        self.horizon = horizon
        self.resize = image_tools.resize_with_pad
        self._connect(host, port, num_envs, batched)

    def request(self, i, obs, prompt):
        arms, openings = split_bimanual_state(obs["state"][i], openpi_yam.ARM_DOF)
        images = (obs["images"][key][i] for key in ("head_left", "left_wrist", "right_wrist"))
        args = (prompt, *images, arms, 1 - openings)
        if self.yamlab:
            return yamlab.yamlab_observation(*args, open_qpos=self.open_qpos)
        return openpi_yam.policy_observation(*args, resize=self.resize)

    def chunk(self, result):
        actions = result["actions"]
        if self.yamlab:
            return yamlab.yamlab_actions_to_realm(actions, self.open_qpos)[: self.horizon]
        return openpi_yam.policy_actions_to_realm(actions)[: self.horizon]
