"""Active DROID policy adapters: debug, openpi and DreamZero."""

from __future__ import annotations

import logging
from collections import deque

import numpy as np
from PIL import Image

from realm.inference.chunks import ChunkClient, close_connection, hold_chunk
from realm.common.policy_conventions import OPENPI_IMAGE_SIZE

log = logging.getLogger("realm")

#: (width, height) DreamZero's views are resized to.
DREAMZERO_IMAGE_WH = (320, 180)


class _DebugAdapter:
    "Holds the observed pose, gripper open, as a chunk, so ``--horizon`` sets how often it is queried and renders."
    client = None
    #: Rows per answer: more than any ``--horizon`` a run uses, so the horizon alone sets the chunk.
    CHUNK = 1024

    def __init__(self, host, port):
        pass

    def infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
              use_base_im_second=False, ee_control=False, cartesian_position=None):
        pose = cartesian_position if ee_control else robot_state
        return hold_chunk(np.r_[np.asarray(pose, float), 1.], self.CHUNK)


class _OpenPIAdapter:
    def __init__(self, host, port):
        from openpi_client import image_tools, websocket_client_policy

        self.resize = image_tools.resize_with_pad
        log.info("Connecting to server...")
        self.client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)

    def infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
              use_base_im_second=False, ee_control=False, cartesian_position=None):
        return self.client.infer(self.request(instruction, base_im, base_im_second, wrist_im,
                                             robot_state, gripper_state, use_base_im_second))["actions"]

    def request(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
                use_base_im_second=False, **_):
        exterior = base_im_second if use_base_im_second else base_im
        size = OPENPI_IMAGE_SIZE
        return {
            "prompt": instruction,
            "observation/joint_position": robot_state,
            "observation/gripper_position": np.atleast_1d(np.array(gripper_state)),
            "observation/exterior_image_1_left": self.resize(exterior, size, size),
            "observation/wrist_image_left": self.resize(wrist_im, size, size),
        }


class _DreamZeroAdapter:
    def __init__(self, host, port):
        from realm_policy_clients.dreamzero import DreamZeroClient

        self.client = DreamZeroClient(host=host, port=port)

    def infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
              use_base_im_second=False, ee_control=False, cartesian_position=None):
        assert base_im_second is not None, "DreamZero requires --multi-view (second external camera)"
        assert cartesian_position is not None, "DreamZero requires cartesian_position (robot-relative EE pose)"

        def resized(image):
            return np.array(Image.fromarray(image).resize(DREAMZERO_IMAGE_WH), dtype=np.uint8)

        return self.client.infer({
            "observation/exterior_image_0_left": resized(base_im),
            "observation/exterior_image_1_left": resized(base_im_second),
            "observation/wrist_image_left": resized(wrist_im),
            "observation/joint_position": np.array(robot_state, dtype=np.float32),
            "observation/cartesian_position": np.array(cartesian_position, dtype=np.float32),
            "observation/gripper_position": np.array(np.atleast_1d(gripper_state), dtype=np.float32),
            "prompt": instruction,
        })


# Keep these keys aligned with the gripper conventions in realm.common.policy_conventions.
ADAPTERS = {
    "debug": _DebugAdapter,
    "openpi": _OpenPIAdapter,
    "dreamzero": _DreamZeroAdapter,
}


class InferenceClient:
    def __init__(self, model_type, port, host="127.0.0.1"):
        adapter_cls = ADAPTERS.get(model_type)
        if adapter_cls is None:
            raise NotImplementedError(
                f"model_type {model_type!r} has no registered adapter. Registered: "
                f"{sorted(ADAPTERS)}."
            )
        self.model_type = model_type
        self.host = host
        self.port = port
        self._adapter = adapter_cls(host, port)
        self.client = self._adapter.client

    def infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
              use_base_im_second=False, ee_control=False, cartesian_position=None, control_mode=None):
        if self.model_type == "debug" and control_mode == "ee_delta":   # hold = a zero delta
            cartesian_position = np.zeros(6)
        return self._adapter.infer(
            instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
            use_base_im_second=use_base_im_second, ee_control=ee_control,
            cartesian_position=cartesian_position,
        )

    def reset(self):
        if hasattr(self.client, "reset"):
            self.client.reset()

    def close(self):
        close_connection(self.client)


class PolicyChunks(ChunkClient):
    "DROID's chunk queues: one ``InferenceClient`` per env; first ``horizon`` rows, 1-D is one action."
    single_action = True

    def __init__(self, clients, num_envs, horizon, *, parallel=False):
        if horizon < 1:
            raise ValueError(f"horizon must be positive, not {horizon}")
        self.clients, self.parallel, self.keep_rows = clients, parallel, horizon
        self.queues = [deque() for _ in range(num_envs)]

    def infer_one(self, i, request):
        return self.clients[i].infer(**request)

