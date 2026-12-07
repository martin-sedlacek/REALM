"""DROID's policy wire contracts without a server (the debug and openpi adapters, observation extraction)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from realm.inference.client import ADAPTERS, InferenceClient, PolicyChunks, _DebugAdapter


@pytest.fixture
def connections(monkeypatch):
    created = []

    class Server:
        def __init__(self, host, port):
            self.host, self.port, self.closed = host, port, False
            self.requests = []
            created.append(self)

        def get_server_metadata(self):
            return dict(realm_batch_size=3, action_horizon=30)

        def infer(self, request):
            self.requests.append(request)
            return dict(actions=np.zeros((2, 8)))

        def close(self):
            self.closed = True

    package = ModuleType("openpi_client")
    package.image_tools = SimpleNamespace(resize_with_pad=lambda image, w, h: image)
    transport = ModuleType("openpi_client.websocket_client_policy")
    transport.WebsocketClientPolicy = Server
    package.websocket_client_policy = transport
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", transport)
    return created


def test_droid_debug_and_unsupported_policies_need_no_transport(monkeypatch):
    monkeypatch.setitem(sys.modules, "openpi_client", None)
    client = InferenceClient("debug", 0)
    request = dict(instruction="hold", base_im=None, base_im_second=None, wrist_im=None,
                   robot_state=np.arange(7), gripper_state=0., cartesian_position=np.arange(6))
    # a chunk of held poses, longer than any --horizon (PolicyChunks keeps `horizon` rows)
    chunk = client.infer(**request)
    assert chunk.shape == (_DebugAdapter.CHUNK, 8)
    np.testing.assert_array_equal(chunk, np.tile(np.r_[np.arange(7), 1.], (_DebugAdapter.CHUNK, 1)))
    np.testing.assert_array_equal(client.infer(**request, ee_control=True, control_mode="ee_delta")[-1], np.r_[np.zeros(6), 1.])
    chunks = PolicyChunks([client], 1, 8)
    chunks.push(0, chunk)
    assert len(chunks.queues[0]) == 8
    assert set(ADAPTERS) == {"debug", "openpi", "dreamzero"}
    with pytest.raises(NotImplementedError, match="no registered adapter"):
        InferenceClient("GR00T", 0)


def test_openpi_droid_request_keeps_selected_images_and_state(connections):
    client = InferenceClient("openpi", 8123)
    base, second, wrist = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(3)]
    q = np.arange(7, dtype=np.float64)
    client.infer("pick", base, second, wrist, q, .25, use_base_im_second=True)
    request = connections[0].requests[0]
    assert request["prompt"] == "pick"
    np.testing.assert_array_equal(request["observation/joint_position"], q)
    np.testing.assert_array_equal(request["observation/gripper_position"], [.25])
    np.testing.assert_array_equal(request["observation/exterior_image_1_left"], second)
    np.testing.assert_array_equal(request["observation/wrist_image_left"], wrist)


@pytest.mark.parametrize("kind", ["missing", "rgb", "rgba", "strided", "cpu"])
@pytest.mark.parametrize("closure", [-.5, .25, 1.5])
def test_observation_extraction_keeps_legacy_tuple_pixels_and_units(kind, closure):
    from realm.inference.utils import extract_from_obs

    rgba = np.arange(96, dtype=np.uint8).reshape(4, 6, 4)

    class CPUImage:
        def cpu(self):
            return self

        def numpy(self):
            return rgba

    images = dict(missing=None, rgb=rgba[..., :3].copy(), rgba=rgba,
                  strided=rgba[::2, ::2], cpu=CPUImage())
    obs = SimpleNamespace(base_im=images[kind], base_im_second=None, wrist_im=None,
                          joint_pos=np.arange(10, dtype=np.float32), gripper=np.array([[closure]]))
    result = extract_from_obs(obs, robot_name="DROID", enable_depth=True)
    assert len(result) == 7 and result[1:4] == (None, None, None)
    expected = np.zeros((128, 128, 3), np.uint8) if kind == "missing" else (
        rgba[::2, ::2, :3] if kind == "strided" else rgba[..., :3])
    np.testing.assert_array_equal(result[0], expected)
    np.testing.assert_array_equal(result[4], np.zeros_like(expected))
    np.testing.assert_array_equal(result[5], np.arange(7, dtype=np.float64))
    assert result[0].flags.c_contiguous and result[5].dtype == np.float64
    assert result[6] == np.clip(closure, 0., 1.)
