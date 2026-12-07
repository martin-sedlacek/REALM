"""UnifoLM-WMA's policy server protocol: ``POST /act`` with json_numpy-encoded observations.

The body is ``{"encoded": <json of {"observations": [...]}>}`` with every array in json_numpy's form
(``__numpy__`` base64 bytes, ``dtype``, ``shape``); the reply is the action chunk, as a JSON list or as a
json_numpy-encoded string, or the string ``"error"``.
"""

from __future__ import annotations

import base64
import json
import urllib.request

import numpy as np


def encode(obj):
    "json_numpy's wire format (what the server's patched json decodes)."
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        return {
            "__numpy__": base64.b64encode(a.tobytes()).decode(),
            "dtype": a.dtype.str,
            "shape": list(a.shape),
        }
    if isinstance(obj, dict):
        return {k: encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode(v) for v in obj]
    return obj


def decode(d):
    "The json ``object_hook`` inverse of :func:`encode` for one array."
    if isinstance(d, dict) and "__numpy__" in d:
        a = np.frombuffer(base64.b64decode(d["__numpy__"]), np.dtype(d["dtype"]))
        return a.reshape(d["shape"]) if d["shape"] else a[0]
    return d


def request_body(observations) -> bytes:
    "The ``/act`` body for a list of observation dicts."
    return json.dumps({"encoded": json.dumps(encode({"observations": observations}))}).encode()


class UnifoLMTransport:
    "One server's ``/act`` at ``http://host:port``."

    def __init__(self, host="localhost", port=8777, timeout=120):
        self.url = f"http://{host}:{port}/act"
        self.timeout = timeout

    def act(self, observations) -> np.ndarray:
        "The server's action chunk (float64) for ``observations``; RuntimeError when it answers ``error``."
        req = urllib.request.Request(self.url, data=request_body(observations),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        if isinstance(out, str):
            if out == "error":
                raise RuntimeError("UnifoLM server returned an error (see its log)")
            out = json.loads(out, object_hook=decode)
        return np.asarray(out, np.float64)
