"Serve an openpi checkpoint with BATCHED inference: one forward pass for every env that needs a new chunk."

from __future__ import annotations

import argparse
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class BatchPolicy:
    def __init__(self, policy, batch):
        if batch < 1:
            raise ValueError("batch capacity must be positive")
        if getattr(policy, "_is_pytorch", False):
            raise ValueError("REALM's batched server requires a JAX openpi checkpoint")
        self.p, self.batch = policy, batch

    @property
    def metadata(self):
        return dict(self.p.metadata, realm_batch_size=self.batch)

    def infer(self, obs):
        if "batch" not in obs:
            return self.p.infer(obs)
        items = list(obs["batch"])
        out = []
        for k in range(0, len(items), self.batch):
            out += self._infer_chunk(items[k : k + self.batch])
        return {"batch": out}

    def _infer_chunk(self, items):
        n = len(items)
        ins = [self.p._input_transform(jax.tree.map(lambda x: x, o)) for o in items]
        ins += [ins[-1]] * (self.batch - n)
        stacked = jax.tree.map(
            lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *ins
        )
        self.p._rng, rng = jax.random.split(self.p._rng)
        t0 = time.monotonic()
        actions = np.asarray(
            self.p._sample_actions(
                rng, _model.Observation.from_dict(stacked), **self.p._sample_kwargs
            )
        )
        ms = (time.monotonic() - t0) * 1000
        state = np.asarray(stacked["state"])
        res = []
        for i in range(n):
            r = self.p._output_transform({"state": state[i], "actions": actions[i]})
            r["policy_timing"] = {"infer_ms": ms, "batch": n}
            res.append(r)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    policy = _policy_config.create_trained_policy(_config.get_config(a.config), a.dir)
    batched = BatchPolicy(policy, a.batch)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=batched,
        host="0.0.0.0",
        port=a.port,
        metadata=batched.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
