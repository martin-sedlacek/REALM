"""AIRoA-0's policy server protocol.

The server is ``policy/airoa0_inference/serve_policy.py`` of airoa-org/openarm-pipeline (Apache-2.0); its
protocol (``doc/policy.md``): ``GET /metadata``; ``POST /infer`` with a ``numpy.savez`` body (both wrist
frames, uint8 480 x 640 RGB; ``state`` float32 [11]; ``timestamp``; ``session``; ``reset``) answered in JSON
by ``actions`` [n][20] at ``action_hz``. Requests are serial: the server answers one at a time.
"""

from __future__ import annotations

import io
import json
import urllib.request

import numpy as np

#: The server's wire shapes: state [11], action rows [20].
STATE_DIM, ACTION_DIM = 11, 20


def encode_request(left_wrist, right_wrist, state, timestamp, session, reset) -> bytes:
    "The ``/infer`` body: the two wrist frames (uint8), the float32 state, the observation time, the session."
    body = io.BytesIO()
    np.savez(body, left_wrist_0_rgb=np.asarray(left_wrist, np.uint8),
             right_wrist_0_rgb=np.asarray(right_wrist, np.uint8),
             state=np.asarray(state).astype(np.float32),
             timestamp=np.float64(timestamp),
             session=np.str_(session), reset=np.bool_(reset))
    return body.getvalue()


class AIRoA0Transport:
    "One server at ``http://host:port``."

    def __init__(self, host="localhost", port=8000, timeout=60.0):
        self.url = f"http://{host}:{port}"
        self.timeout = timeout

    def metadata(self) -> dict:
        "The server's ``/metadata``; ValueError unless it names AIRoA-0's state and action widths."
        meta = json.loads(urllib.request.urlopen(f"{self.url}/metadata", timeout=self.timeout).read())
        if (meta.get("state_dim"), meta.get("action_dim")) != (STATE_DIM, ACTION_DIM):
            raise ValueError(f"not an AIRoA-0 server: {meta}")
        return meta

    def infer(self, body: bytes) -> dict:
        "The server's JSON reply to one :func:`encode_request` body; RuntimeError when it reports an error."
        call = urllib.request.Request(f"{self.url}/infer", data=body, method="POST",
                                      headers={"Content-Type": "application/octet-stream"})
        reply = json.loads(urllib.request.urlopen(call, timeout=self.timeout).read())
        if "error" in reply:
            raise RuntimeError(f"AIRoA-0 server: {reply['error']}")
        return reply
