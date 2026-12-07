"""One chunk client for both engines (realm.inference.chunks): the same actions, in the same order, with
the same query steps as DROID's per-rollout SimpleQueue and the shared engine's old HoldPolicy."""
from __future__ import annotations

from queue import SimpleQueue

import numpy as np
import pytest

from realm.inference.chunks import ChunkClient, HoldPolicy, hold_chunk
from realm.inference.client import PolicyChunks


def _old_enqueue(buffer, chunk, horizon):
    "realm.rollout.enqueue_action_chunk before the unification."
    if chunk.ndim not in (1, 2) or chunk.size == 0 or horizon < 1 or not np.isfinite(chunk).all():
        raise ValueError(f"policy returned an invalid action chunk: {chunk.shape}")
    if len(chunk.shape) == 2:
        for action in chunk[:horizon].copy():
            buffer.put(np.squeeze(action))
    elif len(chunk.shape) < 2:
        buffer.put(chunk.copy())


class _OldHold:
    "realm.shared_eval.HoldPolicy before the unification."

    def __init__(self, start, num_envs, horizon=1):
        self.action = np.tile(start, (num_envs, 1))
        self.horizon = max(1, int(horizon))
        self._left = 0

    def act(self, obs):
        if self._left == 0:
            self._left = self.horizon
        self._left -= 1
        return self.action.copy()

    def steps_to_query(self):
        return self._left + 1


def _answers(rng, n):
    "Synthetic policy answers: chunks of varying length (some shorter than the horizon) and 1-D actions."
    out = []
    for _ in range(n):
        kind = rng.integers(3)
        out.append(rng.normal(size=8) if kind == 0 else rng.normal(size=(int(rng.integers(1, 40)), 8)))
    return out


@pytest.mark.parametrize("horizon", [1, 3, 8, 16])
@pytest.mark.parametrize("parallel", [False, True])
def test_droid_queue_replays_the_old_per_rollout_buffers(horizon, parallel):
    rng = np.random.default_rng(horizon)
    num_envs, steps = 3, 60
    answers = [_answers(rng, steps) for _ in range(num_envs)]
    old, asked = [SimpleQueue() for _ in range(num_envs)], [0] * num_envs
    old_out, old_queries = [], []
    for t in range(steps):
        row = []
        for i in range(num_envs):
            if old[i].empty():   # Rollout.act before the unification
                old_queries.append((t, i))
                _old_enqueue(old[i], answers[i][asked[i]], horizon)
                asked[i] += 1
            row.append(old[i].get())
        old_out.append(np.stack(row))

    class Client:
        def __init__(self, i):
            self.i, self.k = i, 0

        def infer(self, slot):
            self.k += 1
            return answers[self.i][self.k - 1]

    chunks = PolicyChunks([Client(i) for i in range(num_envs)], num_envs, horizon, parallel=parallel)
    new_out, new_queries = [], []
    try:
        for t in range(steps):
            need = chunks.needs()
            new_queries += [(t, i) for i in need]
            chunks.refill(need, lambda i: {"slot": i})
            new_out.append(np.stack([chunks.pop(i) for i in range(num_envs)]))
    finally:
        chunks.shutdown()
    assert new_queries == old_queries
    np.testing.assert_array_equal(np.stack(new_out), np.stack(old_out))


@pytest.mark.parametrize("horizon", [1, 4, 15])
def test_hold_policy_replays_the_old_debug_policy(horizon):
    start = np.linspace(-1, 1, 16)
    old, new = _OldHold(start, 3, horizon), HoldPolicy(np.tile(start, (3, 1)), horizon)
    obs = {"prompt": ["hold"] * 3}
    for _ in range(5 * horizon):
        np.testing.assert_array_equal(new.act(obs), old.act(obs))
        assert new.steps_to_query() == old.steps_to_query()
    new.reset()
    assert new.steps_to_query() == 1


def test_droid_debug_adapter_holds_through_the_same_chunk():
    from realm.inference.client import _DebugAdapter

    chunk = _DebugAdapter(None, None).infer("x", None, None, None, np.arange(7), 0.)
    np.testing.assert_array_equal(chunk, hold_chunk(np.r_[np.arange(7), 1.], _DebugAdapter.CHUNK))


def test_shared_engine_keeps_whole_two_dimensional_chunks():
    class Policy(ChunkClient):
        clients = [type("S", (), {"infer": lambda self, request: np.ones((5, 2))})()]

        def request(self, i, obs, prompt):
            return i

    policy = Policy()
    policy.queues = [__import__("collections").deque()]
    policy.act({"prompt": ["p"]})
    assert policy.steps_to_query() == 5      # no horizon cut: the adapter's chunk() trims
    with pytest.raises(ValueError, match="invalid action chunk"):
        policy.push(0, np.ones(2))            # a 1-D answer is DROID's contract only
