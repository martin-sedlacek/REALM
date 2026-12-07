"""The wire clients of packages/realm-policy-clients against dummy servers, and the openpi batch server's batching
(packages/openpi-batch-server) with JAX and openpi stood in by NumPy. Host only, no policy."""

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


# --- openpi batch server -----------------------------------------------------------------------------------------

def _tree_map(fn, *trees):
    if isinstance(trees[0], dict):
        return {key: _tree_map(fn, *(tree[key] for tree in trees)) for key in trees[0]}
    return fn(*trees)


@pytest.fixture
def batch_server(monkeypatch):
    "serve_batched loaded by path, as the launch scripts run it, with JAX and openpi stood in by NumPy."
    jax = ModuleType("jax")
    jax.tree = SimpleNamespace(map=_tree_map)
    jax.random = SimpleNamespace(split=lambda rng: (rng + 1, rng))
    jnp = ModuleType("jax.numpy")
    jnp.stack, jnp.asarray = np.stack, np.asarray
    jax.numpy = jnp
    modules = {"jax": jax, "jax.numpy": jnp}
    for name in ("openpi", "openpi.models", "openpi.models.model", "openpi.policies", "openpi.policies.policy_config",
                 "openpi.serving", "openpi.serving.websocket_policy_server", "openpi.training", "openpi.training.config"):
        modules[name] = ModuleType(name)
    modules["openpi.models.model"].Observation = SimpleNamespace(from_dict=lambda stacked: stacked)
    for parent, child in (("openpi.models", "model"), ("openpi.policies", "policy_config"),
                          ("openpi.serving", "websocket_policy_server"), ("openpi.training", "config")):
        setattr(modules[parent], child, modules[f"{parent}.{child}"])
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = ROOT / "packages/openpi-batch-server/src/openpi_batch_server/serve_batched.py"
    spec = importlib.util.spec_from_file_location("serve_batched_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Policy:
    "An openpi policy whose action for an observation is its state plus the rng, one row."

    def __init__(self):
        self.metadata, self._rng, self._sample_kwargs, self.passes = dict(name="toy"), 0, {}, []

    def infer(self, obs):
        return dict(single=obs)

    def _input_transform(self, obs):
        return dict(state=np.asarray(obs["state"], float))

    def _sample_actions(self, rng, observation):
        self.passes.append(len(observation["state"]))
        return observation["state"][:, None, :] + rng

    def _output_transform(self, out):
        return dict(actions=out["actions"], state=out["state"])


def test_batch_server_answers_in_order_in_capacity_sized_passes(batch_server):
    policy = _Policy()
    server = batch_server.BatchPolicy(policy, batch=2)
    assert server.metadata == dict(name="toy", realm_batch_size=2)
    assert server.infer(dict(state=[1.0])) == dict(single=dict(state=[1.0]))
    out = server.infer(dict(batch=[dict(state=[float(k), -float(k)]) for k in range(5)]))["batch"]
    assert policy.passes == [2, 2, 2]            # the last pass padded to the capacity with its last item
    assert [r["policy_timing"]["batch"] for r in out] == [2, 2, 2, 2, 1]
    for k, r in enumerate(out):
        np.testing.assert_array_equal(r["state"], [k, -k])
        np.testing.assert_array_equal(r["actions"], [[k + k // 2, -k + k // 2]])   # the rng advances per pass


def test_batch_server_refuses_what_it_cannot_batch(batch_server):
    with pytest.raises(ValueError, match="positive"):
        batch_server.BatchPolicy(_Policy(), 0)
    torch_policy = _Policy()
    torch_policy._is_pytorch = True
    with pytest.raises(ValueError, match="JAX openpi checkpoint"):
        batch_server.BatchPolicy(torch_policy, 2)
