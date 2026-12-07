"""Per-env action-chunk queues and the policy fan-out, for both engines (host-importable).

DROID keeps the first ``keep_rows`` (``--horizon``) rows of a chunk and takes a 1-D answer as one action
(``single_action``); shared-engine adapters trim in their own ``chunk``.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from realm.inference.observations import ObservationBatcher


def hold_chunk(action, rows):
    "A debug chunk: ``rows`` copies of the hold ``action``."
    return np.tile(np.asarray(action, float), (int(rows), 1))


def close_connection(client):
    "Close a policy connection: its own ``close``, else the websocket of an openpi client that has none."
    if hasattr(client, "close"):
        client.close()
    elif getattr(client, "_ws", None) is not None:
        client._ws.close()


def queue_steps_to_query(queues, active=None):
    "Actions left in the shortest active queue plus one; ``active`` None: every queue."
    return min((len(q) for i, q in enumerate(queues) if active is None or active[i]), default=0) + 1


class ChunkClient:
    parallel = False
    parallel_observations = False
    batched = False
    keep_rows = None
    single_action = False
    clients = ()
    _pool = None
    _active = None
    _observations = None

    def _connect(self, host, port, num_envs, batched):
        "A shared-engine websocket policy: one connection per env, or one for a batched server."
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        self.batched = batched
        self.clients = [WebsocketClientPolicy(host=host, port=port)
                        for _ in range(1 if batched else num_envs)]
        self.queues = [deque() for _ in range(num_envs)]
        self._observations = ObservationBatcher()

    def request(self, i, obs, prompt):
        raise NotImplementedError

    def infer_one(self, i, request):
        return self.clients[i].infer(request)

    def infer_batch(self, requests):
        return self.clients[0].infer({"batch": requests})["batch"]

    def chunk(self, result):
        return result

    def reset(self):
        self.queues = [deque() for _ in self.queues]
        self._active = None

    def _is_active(self, i, active):
        return active is None or active[i]

    def needs(self, active=None):
        "Envs whose queue is empty and that still act (``active`` None: every env)."
        return [i for i, q in enumerate(self.queues) if not q and self._is_active(i, active)]

    def steps_to_query(self, active=None):
        "Actions left in the shortest active queue plus one; ``active`` defaults to the last :meth:`act` mask."
        return queue_steps_to_query(self.queues, self._active if active is None else active)

    def push(self, i, chunk):
        "Validate one answer and queue it for env ``i`` (``keep_rows`` / ``single_action`` contracts)."
        chunk = np.asarray(chunk)
        if chunk.ndim not in ((1, 2) if self.single_action else (2,)) or not chunk.size \
                or not np.isfinite(chunk).all():
            raise ValueError(f"policy returned an invalid action chunk: {chunk.shape}")
        if chunk.ndim == 1:
            self.queues[i].append(chunk.copy())
        else:
            self.queues[i].extend((chunk if self.keep_rows is None else chunk[:self.keep_rows]).copy())

    def pop(self, i):
        return self.queues[i].popleft()

    def refill(self, need, request):
        "Query the policy for every env in ``need`` and queue the answers in ``need`` order, whatever the fan-out."
        if not need:
            return
        if self.batched:
            if self.parallel_observations:
                if self._observations is None:
                    self._observations = ObservationBatcher()
                requests = self._observations.map(request, need)
            else:
                requests = [request(i) for i in need]
            results = self.infer_batch(requests)
            if len(results) != len(need):
                raise ValueError("policy returned a different batch size")
        elif self.parallel and len(need) > 1:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(len(self.queues), thread_name_prefix="policy")
            results = list(self._pool.map(lambda i: self.infer_one(i, request(i)), need))
        else:
            results = [self.infer_one(i, request(i)) for i in need]
        for i, result in zip(need, results):
            self.push(i, self.chunk(result))

    def act(self, obs, prompt=None, *, active=None, hold=None):
        "Refill the active envs that ran dry, then one action per env (``hold[i]`` for an inactive env)."
        self._active = active
        self.refill(self.needs(active), lambda i: self.request(i, obs, obs["prompt"][i] if prompt is None else prompt))
        return np.stack([self.pop(i) if self._is_active(i, active) else hold[i] for i in range(len(self.queues))])

    def shutdown(self):
        "Stop the worker threads; the connections stay open."
        if self._observations is not None:
            self._observations.close()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def close(self):
        self.shutdown()
        for client in self.clients:
            close_connection(client)


class HoldPolicy(ChunkClient):
    "Debug policy: each query answers ``horizon`` copies of env i's hold action, so it renders once per chunk."

    def __init__(self, hold, horizon=1):
        self.hold = np.asarray(hold, float)
        self.horizon = max(1, int(horizon))
        self.queues = [deque() for _ in range(len(self.hold))]

    def request(self, i, obs, prompt):
        return i

    def infer_one(self, i, request):
        return hold_chunk(self.hold[i], self.horizon)
