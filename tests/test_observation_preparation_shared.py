"""The shared robots' policy clients (G1 openpi, YAM): ordered CPU observations and caller-owned transport, moved out
of tests/test_observation_preparation.py: shared robots' modules, so the DROID release cut leaves this file behind."""

from __future__ import annotations

import subprocess
import sys
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from realm.inference.openpi_g1_client import OpenPIG1Client
from realm.inference.yam_client import YamClient
from realm.inference.client import InferenceClient
from realm.inference.observations import ObservationBatcher
from tests.test_observation_preparation import assert_identical, vendored


@pytest.mark.parametrize("kind", ["g1", "yam", "yamlab"])
def test_parallel_preparation_retains_pixels_state_dtype_and_key_order(kind):
    resize = vendored("image_tools").resize_with_pad
    rng = np.random.default_rng(13)
    # Include RGB views into RGBA storage and a differently sized wrist crop.
    images = {view: rng.integers(0, 256, (4, 72, 128, 4), np.uint8)[..., :3]
              for view in ("head_left", "head_right", "left_wrist", "right_wrist")}
    images["right_wrist"] = images["right_wrist"][:, 7:64]
    obs = dict(state=rng.random((4, 16 if kind in ("droid", "g1") else 14)), images=images)
    cls = OpenPIG1Client if kind == "g1" else YamClient
    client = cls.__new__(cls)
    client.resize, client.jpeg = resize, True
    client.yamlab, client.open_qpos = kind == "yamlab", .04

    def request(i):
        return client.request(i, obs, str(i))

    batcher = ObservationBatcher()
    try:
        reference = [request(i) for i in range(4)]
        actual = batcher.map(request, list(range(4)))
        for left, right in zip(reference, actual):
            assert_identical(left, right)
    finally:
        batcher.close()


def test_batch_clients_keep_transport_on_caller_and_close_owned_workers(monkeypatch):
    caller, connections = get_ident(), []

    class Server:
        def __init__(self, **kwargs):
            self.requests, self.closed = [], False
            connections.append(self)

        def get_server_metadata(self):
            return dict(realm_batch_size=4)

        def infer(self, request):
            assert get_ident() == caller
            self.requests.append(request)
            return dict(batch=[dict(actions=np.full((2, 16), i / 10)) for i in range(len(request["batch"]))])

        def close(self):
            self.closed = True

    package = SimpleNamespace(image_tools=vendored("image_tools"),
                              websocket_client_policy=SimpleNamespace(WebsocketClientPolicy=Server))
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", package.websocket_client_policy)
    images = np.zeros((4, 32, 48, 3), np.uint8)
    droid = InferenceClient("openpi", 8000)
    shared = OpenPIG1Client(num_envs=4, batched=True)
    try:
        requests = [dict(instruction=str(i), base_im=images[i], base_im_second=images[i], wrist_im=images[i],
                         robot_state=np.full(7, i), gripper_state=.5) for i in range(4)]
        droid.infer_batch(requests)
        assert [r["prompt"] for r in connections[0].requests[0]["batch"]] == ["0", "1", "2", "3"]
        obs = dict(state=np.zeros((4, 16)), prompt=[str(i) for i in range(4)],
                   images={key: images for key in ("head_left", "left_wrist", "right_wrist")})
        result = shared.act(obs, active=[True, False, True, True], hold=np.full((4, 16), -1.))
        assert [r["prompt"] for r in connections[1].requests[0]["batch"]] == ["0", "2", "3"]
        np.testing.assert_array_equal(result[:, 0], [0., -1., .1, .2])
        assert droid._observations._pool is not shared._observations._pool
    finally:
        droid.close()
        shared.close()
    assert droid._observations._pool is shared._observations._pool is None
    assert all(connection.closed for connection in connections)


def test_host_preparation_does_not_import_simulation_or_torch():
    subprocess.run([sys.executable, "-c", "import sys; import realm.inference.observations; "
                    "import realm.inference.client; import realm.inference.openpi_g1_client; "
                    "assert not any(name in sys.modules for name in ('isaaclab', 'torch', 'warp', 'pxr'))"],
                   check=True)
