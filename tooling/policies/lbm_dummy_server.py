"""A stand-in LBM policy server that checks the transport contract of realm/inference/lbm_client.py.

Every observation is validated (four 480x640 uint8 cameras, a float32 16-d state with gripper openings in
[0, 1], a non-empty prompt) and answered by holding the current state for one action chunk. A violation is
sent back as the traceback and closes the connection.
"""

from __future__ import annotations

import argparse
import traceback

import numpy as np
import websockets.sync.server
from openpi_client import msgpack_numpy

CAMERAS = [
    "observation/cam_left_high",
    "observation/cam_right_high",
    "observation/cam_left_wrist",
    "observation/cam_right_wrist",
]
IMAGE_SHAPE = (480, 640, 3)
STATE_DIM = 16
GRIPPER_INDICES = [7, 15]
GRIPPER_TOLERANCE = 0.01
HORIZON = 30


def check(obs):
    """Assert one observation matches the contract and return a chunk that holds its state."""
    for key in CAMERAS:
        image = obs[key]
        assert image.dtype == np.uint8 and image.shape == IMAGE_SHAPE, f"{key}: {image.dtype} {image.shape}"
    state = obs["observation/state"]
    assert state.dtype == np.float32 and state.shape == (STATE_DIM,), f"state: {state.dtype} {state.shape}"
    assert isinstance(obs["prompt"], str) and obs["prompt"], "prompt"
    grippers = state[GRIPPER_INDICES]
    assert np.all((grippers >= -GRIPPER_TOLERANCE) & (grippers <= 1 + GRIPPER_TOLERANCE)), f"gripper openings {grippers}"
    return {"actions": np.tile(state, (HORIZON, 1)).astype(np.float32)}


def handler(ws):
    packer = msgpack_numpy.Packer()
    ws.send(packer.pack({"config": "dummy", "checkpoint": None, "action_horizon": HORIZON, "cameras": CAMERAS}))
    served = 0
    while True:
        try:
            request = msgpack_numpy.unpackb(ws.recv())
            if "batch" in request:
                reply = {"batch": [check(obs) for obs in request["batch"]]}
                served += len(request["batch"])
            else:
                reply = check(request)
                served += 1
            ws.send(packer.pack(reply))
        except websockets.ConnectionClosed:
            print(f"LBM_DUMMY served {served} observations", flush=True)
            return
        except Exception:
            ws.send(traceback.format_exc())
            ws.close()
            return


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
with websockets.sync.server.serve(handler, "0.0.0.0", args.port, compression=None, max_size=None) as server:
    print(f"LBM_DUMMY listening on {args.port}", flush=True)
    server.serve_forever()
