"LBM (TRI's large behavior model) on the G1: the four camera views and the canonical 16-dim state over websocket."

from __future__ import annotations

import functools

import numpy as np

from realm.inference.openpi_g1 import GRIPPER_IDX
from realm.inference.chunks import ChunkClient
from realm.inference.utils import clip_grippers

#: Server image key -> rendered camera.
VIEWS = {
    "observation/cam_left_high": "head_left",
    "observation/cam_right_high": "head_right",
    "observation/cam_left_wrist": "left_wrist",
    "observation/cam_right_wrist": "right_wrist",
}
#: Chunk length a server that does not name its ``action_horizon`` answers with.
DEFAULT_ACTION_HORIZON = 30


class LBMClient(ChunkClient):
    # The wave's views are letterboxed on worker threads (ObservationBatcher).
    parallel_observations = True

    def __init__(self, host="localhost", port=8000, horizon=DEFAULT_ACTION_HORIZON, num_envs=1, batched=True,
                 action_dim=16):
        self.action_dim = action_dim
        self._connect(host, port, num_envs, batched)
        self.meta = self.clients[0].get_server_metadata()
        # The views the server names (all four when it names none).
        cams = self.meta.get("cameras") or list(VIEWS)
        unknown = sorted(set(cams) - set(VIEWS))
        if unknown:
            raise ValueError(f"LBM server expects cameras {unknown}; this client sends {sorted(VIEWS)}")
        self.views = {k: VIEWS[k] for k in cams}
        # letterboxed here as the server would (openpi resize_with_pad): 224 px on the wire, not 640 x 480
        self.resize = None
        if self.meta.get("image_size"):
            from openpi_client import image_tools

            size = int(self.meta["image_size"])
            self.resize = functools.partial(image_tools.resize_with_pad, height=size, width=size)
        chunk = int(self.meta.get("action_horizon", DEFAULT_ACTION_HORIZON))
        if horizon > chunk:
            raise ValueError(f"horizon {horizon} > the server's action_horizon {chunk}")
        self.horizon = horizon

    def request(self, i, obs, prompt):
        missing = [v for v in self.views.values() if v not in obs["images"]]
        if missing:
            raise KeyError(f"views {missing} not rendered: build the env with head_stereo=True")
        req = {}
        for k, v in self.views.items():
            image = np.ascontiguousarray(obs["images"][v][i][..., :3], dtype=np.uint8)
            req[k] = self.resize(image) if self.resize else image
        req["observation/state"] = np.asarray(obs["state"][i], dtype=np.float32)
        req["prompt"] = prompt
        return req

    def chunk(self, result):
        a = np.asarray(result["actions"], dtype=np.float64)
        assert a.ndim == 2 and a.shape[1] >= self.action_dim, a.shape
        return clip_grippers(a[: self.horizon, : self.action_dim].copy(), GRIPPER_IDX)
