"""The AIRoA-0 and UnifoLM wire clients (packages/realm-policy-clients, the shared robots' policies) against dummy
servers, moved out of tests/test_policy_clients.py: the DROID release cut leaves this file behind."""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from realm_policy_clients import airoa0, unifolm


@pytest.fixture
def http_server():
    "Start a local server whose ``handle(method, path, body) -> (status, bytes)`` is set by the test."
    servers = []

    def start(handle):
        class Handler(BaseHTTPRequestHandler):
            def _answer(self, method):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                self.server.seen.append((method, self.path, dict(self.headers), body))
                status, payload = handle(method, self.path, body)
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                self._answer("GET")

            def do_POST(self):
                self._answer("POST")

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.seen = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _json(value) -> bytes:
    return json.dumps(value).encode()


# --- AIRoA-0 ----------------------------------------------------------------------------------------------------

def test_airoa0_request_body_carries_every_field_in_its_wire_type():
    left = np.full((4, 6, 3), 7, np.float64)
    right = np.arange(72).reshape(4, 6, 3)
    body = airoa0.encode_request(left, right, np.arange(11) / 10, 0.5, "env1-ep2", True)
    fields = np.load(io.BytesIO(body))
    assert list(fields.files) == ["left_wrist_0_rgb", "right_wrist_0_rgb", "state", "timestamp", "session", "reset"]
    assert fields["left_wrist_0_rgb"].dtype == np.uint8 and fields["right_wrist_0_rgb"].dtype == np.uint8
    np.testing.assert_array_equal(fields["right_wrist_0_rgb"], right)
    assert fields["state"].dtype == np.float32
    np.testing.assert_array_equal(fields["state"], (np.arange(11) / 10).astype(np.float32))
    assert fields["timestamp"].dtype == np.float64 and float(fields["timestamp"]) == 0.5
    assert str(fields["session"]) == "env1-ep2" and bool(fields["reset"]) is True


def test_airoa0_transport_reads_metadata_posts_the_body_and_raises_server_errors(http_server):
    replies = {"/metadata": dict(state_dim=11, action_dim=20, action_hz=20.0)}

    def handle(method, path, body):
        if path == "/infer":
            return 200, _json(dict(error="busy") if body == b"bad" else dict(actions=[[0.0] * 20] * 3))
        return 200, _json(replies[path])

    server = http_server(handle)
    transport = airoa0.AIRoA0Transport("127.0.0.1", server.server_address[1], timeout=5)
    assert transport.metadata()["action_hz"] == 20.0
    body = airoa0.encode_request(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), np.zeros(11), 0.0, "env0-ep0", False)
    assert np.asarray(transport.infer(body)["actions"]).shape == (3, 20)
    method, path, headers, sent = server.seen[-1]
    assert (method, path, headers["Content-Type"], sent) == ("POST", "/infer", "application/octet-stream", body)
    with pytest.raises(RuntimeError, match="AIRoA-0 server: busy"):
        transport.infer(b"bad")
    replies["/metadata"] = dict(state_dim=8, action_dim=7)
    with pytest.raises(ValueError, match="not an AIRoA-0 server"):
        transport.metadata()


# --- UnifoLM ----------------------------------------------------------------------------------------------------

def test_unifolm_codec_round_trips_arrays_scalars_and_nesting():
    value = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": [3, "x", (np.ones(2, np.uint8),)],
             "c": np.array(2.5)}
    decoded = json.loads(json.dumps(unifolm.encode(value)), object_hook=unifolm.decode)
    np.testing.assert_array_equal(decoded["a"], value["a"])
    assert decoded["a"].dtype == np.float32
    np.testing.assert_array_equal(decoded["b"][2][0], np.ones(2, np.uint8))
    assert decoded["c"] == 2.5 and decoded["b"][:2] == [3, "x"]


@pytest.mark.parametrize("reply", ["list", "encoded"])
def test_unifolm_transport_posts_encoded_observations_and_reads_both_reply_forms(http_server, reply):
    chunk = np.arange(25 * 20, dtype=np.float64).reshape(25, 20) / 7

    def handle(method, path, body):
        if json.loads(json.loads(body)["encoded"], object_hook=unifolm.decode)["observations"][0]["instruction"] == "fail":
            return 200, _json("error")
        if reply == "list":
            return 200, _json(chunk.tolist())
        return 200, _json(json.dumps(unifolm.encode(chunk)))

    server = http_server(handle)
    transport = unifolm.UnifoLMTransport("127.0.0.1", server.server_address[1], timeout=5)
    ob = dict(full_image=np.zeros((4, 4, 3), np.uint8), instruction="pick", state=np.arange(23, dtype=np.float32))
    actions = transport.act([ob])
    assert actions.dtype == np.float64
    np.testing.assert_array_equal(actions, chunk)
    method, path, headers, sent = server.seen[-1]
    assert (method, path, headers["Content-Type"]) == ("POST", "/act", "application/json")
    assert sent == unifolm.request_body([ob])
    observations = json.loads(json.loads(sent)["encoded"], object_hook=unifolm.decode)["observations"]
    np.testing.assert_array_equal(observations[0]["state"], ob["state"])
    with pytest.raises(RuntimeError, match="UnifoLM server returned an error"):
        transport.act([dict(ob, instruction="fail")])
