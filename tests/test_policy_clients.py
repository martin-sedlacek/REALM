"""The wire clients of packages/realm-policy-clients against dummy servers. Host only, no policy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from realm_policy_clients.dreamzero import DreamZeroClient

ROOT = Path(__file__).resolve().parents[1]


# --- DreamZero ---------------------------------------------------------------------------------------------------

def _websocket_package(monkeypatch, server_cls):
    package = ModuleType("openpi_client")
    transport = ModuleType("openpi_client.websocket_client_policy")
    transport.WebsocketClientPolicy = server_cls
    package.websocket_client_policy = transport
    monkeypatch.setitem(sys.modules, "eval_utils", None)   # DreamZero's own client absent: openpi's is used
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", transport)


@pytest.mark.parametrize("reset_kind", ["with_session", "plain", "none"])
def test_dreamzero_tags_requests_with_a_session_renewed_on_reset(monkeypatch, reset_kind):
    calls = []

    class Server:
        def __init__(self, host, port):
            self.address, self._ws = (host, port), SimpleNamespace(close=lambda: calls.append(("close",)))

        def get_server_metadata(self):
            return {}

        def infer(self, obs):
            calls.append(("infer", dict(obs)))
            return dict(actions=np.zeros((2, 8)))

    if reset_kind == "with_session":
        Server.reset = lambda self, obs: calls.append(("reset", dict(obs)))
    elif reset_kind == "plain":
        Server.reset = lambda self: calls.append(("reset", None))
    _websocket_package(monkeypatch, Server)

    client = DreamZeroClient("policy", 5000)
    assert client.client.address == ("policy", 5000)
    first = client.session_id
    client.infer({"prompt": "pick"})
    assert calls[-1] == ("infer", dict(prompt="pick", session_id=first, endpoint="infer"))
    client.reset()
    expected = {"with_session": ("reset", dict(session_id=first)), "plain": ("reset", None),
                "none": ("infer", dict(session_id=first, endpoint="reset"))}[reset_kind]
    assert calls[-1] == expected
    assert client.session_id != first
    client.close()
    assert calls[-1] == ("close",)


# --- vendored openpi client codec ---------------------------------------------------------------------------------

def _vendored(name):
    path = Path(__file__).resolve().parents[1] / "packages/openpi-client/src/openpi_client" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"realm_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_identical(left, right):
    if isinstance(left, dict):
        assert list(left) == list(right)
        for key in left:
            assert_identical(left[key], right[key])
    elif isinstance(left, np.ndarray):
        assert (left.shape, left.dtype, left.tobytes()) == (right.shape, right.dtype, right.tobytes())
    else:
        assert left == right


def test_numpy_codec_preserves_exact_messages_and_decoded_ownership():
    msgpack = pytest.importorskip("msgpack")
    codec = _vendored("msgpack_numpy")

    def reference(obj):
        result = codec.pack_array(obj)
        if isinstance(obj, np.ndarray):
            result[b"data"] = obj.tobytes()
        return result

    arrays = [np.arange(120, dtype=dtype).reshape(4, 5, 6)
              for dtype in (np.uint8, np.float32, ">f8", np.int64)]
    arrays += [arrays[0][:, ::-1, ::2], np.asfortranarray(arrays[1]), np.zeros((0, 3)),
               np.array(2.), np.array(["2020-01-01"], dtype="datetime64[D]"),
               np.array(["one", "two"]), np.array([b"a", b"b"]), np.array([True, False])]
    arrays[1].flags.writeable = False
    payload = dict(batch=arrays, scalar=np.float32(.1))
    expected = msgpack.packb(payload, default=reference)
    assert codec.packb(payload) == expected
    assert codec.Packer().pack(payload) == expected
    decoded = codec.unpackb(expected)
    for original, value in zip(arrays, decoded["batch"]):
        assert_identical(original, value)
        assert not value.flags.writeable and not np.shares_memory(original, value)
    arrays[0][:] = 99
    assert decoded["batch"][0].flat[0] == 0
    for dtype in (complex, object, [("field", int)]):
        with pytest.raises(ValueError, match="Unsupported dtype"):
            codec.packb(np.zeros(3, dtype=dtype))
