"""The shared engine's policy layer (realm/inference/policy.py and the G1 / YAM / LBM / UnifoLM clients) against
the retired bodies of 533764e, moved out of tests/test_engine_layout.py: shared robots' modules, so the DROID
release cut leaves this file behind."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from tests.test_engine_layout import ROOT, _same

_PROBE = """
import json, os, sys
reads, environ = [], os.environ
class Recorder(dict):
    def __getitem__(self, key):
        reads.append(key)
        return environ[key]
    def get(self, key, default=None):
        reads.append(key)
        return environ.get(key, default)
    def __contains__(self, key):
        reads.append(key)
        return key in environ
os.environ = Recorder(environ)
import realm.inference.policy
print(json.dumps(dict(reads=sorted(set(reads)))))
"""


def test_policy_factory_reads_no_biman_knobs():
    out = subprocess.run([sys.executable, "-c", _PROBE], cwd=ROOT, check=True, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(ROOT)))
    probe = json.loads(out.stdout.strip().splitlines()[-1])
    assert not [key for key in probe["reads"] if key.startswith("BIMAN_")]


# Retired bodies, verbatim from 533764e (the value-equal merges of P6 stage 1): the frozen references.
def _g1_state_533764e(robot_state, gripper_state):
    robot_state = np.asarray(robot_state, dtype=np.float32).reshape(-1)
    closure = np.asarray(gripper_state, dtype=np.float32).reshape(-1)
    assert robot_state.shape == (2 * 7,), robot_state.shape
    assert closure.shape == (2,), closure.shape
    opening = 1.0 - np.clip(closure, 0.0, 1.0)
    return np.concatenate([robot_state[:7], opening[:1], robot_state[7:], opening[1:]]).astype(np.float32)


def _yam_state_533764e(robot_state, gripper_state):
    arms = np.asarray(robot_state, dtype=np.float32)
    opening = 1 - np.clip(np.asarray(gripper_state, dtype=np.float32), 0, 1)
    if arms.shape != (2 * 6,) or opening.shape != (2,):
        raise ValueError("YAM policy state requires 12 arm joints and two grippers")
    return np.r_[arms[:6], opening[:1], arms[6:], opening[1:]]


def _g1_actions_533764e(actions, action_dim=16):
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[None]
    if actions.shape[-1] < action_dim:
        raise ValueError(f"policy returned {actions.shape[-1]} action values; expected {action_dim}")
    out = actions[..., :action_dim].copy()
    out[..., (7, 15)] = np.clip(out[..., (7, 15)], 0.0, 1.0)
    return out


def _yam_actions_533764e(actions):
    actions = np.atleast_2d(np.asarray(actions, dtype=float)).copy()
    if actions.ndim != 2 or actions.shape[1] != 14:
        raise ValueError(f"expected (N, 14) YAM actions, got {actions.shape}")
    actions[:, (6, 13)] = np.clip(actions[:, (6, 13)], 0, 1)
    return actions


def _lbm_chunk_533764e(horizon, action_dim, result):
    a = np.asarray(result["actions"], dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] >= action_dim, a.shape
    a = a[:horizon, :action_dim].copy()
    a[:, (7, 15)] = np.clip(a[:, (7, 15)], 0.0, 1.0)
    return a


def _steps_to_query_533764e(queues, last_active, active=None):
    active = last_active if active is None else active
    return min((len(q) for i, q in enumerate(queues) if active is None or active[i]), default=0) + 1


def _values(rng, shape):
    "Joint / gripper values as policies and envs produce them, plus the edges the clip and casts see."
    edges = np.array([0.0, -0.0, 1.0, -1e-9, 1 + 1e-9, -3.0, 4.5, np.nan, np.inf, -np.inf, 1e-45, 0.5])
    values = rng.uniform(-2.5, 2.5, shape)
    flat = values.reshape(-1)
    flat[rng.integers(0, flat.size, max(1, flat.size // 4))] = rng.choice(edges, max(1, flat.size // 4))
    return values


def test_policy_states_equal_the_retired_bodies():
    from realm.inference import openpi_g1, openpi_yam

    rng = np.random.default_rng(0)
    for case in range(2000):
        if case % 3 == 2:   # integer inputs, as tests and scripted callers pass np.arange
            g1_arms, yam_arms, grips = (rng.integers(-3, 4, n) for n in (14, 12, 2))
        else:
            dtype = (np.float64, np.float32)[case % 3]
            g1_arms, yam_arms, grips = (_values(rng, n).astype(dtype) for n in (14, 12, 2))
        assert _same(openpi_g1.policy_state(g1_arms, grips), _g1_state_533764e(g1_arms, grips))
        assert _same(openpi_g1.policy_state(g1_arms[None], grips[None]), _g1_state_533764e(g1_arms[None], grips[None]))
        assert _same(openpi_yam.policy_state(yam_arms, grips), _yam_state_533764e(yam_arms, grips))


def test_action_gripper_clips_equal_the_retired_bodies():
    from realm.inference import lbm_client, openpi_g1, openpi_yam

    rng = np.random.default_rng(1)
    lbm = object.__new__(lbm_client.LBMClient)
    for case in range(500):
        rows = int(rng.integers(1, 40))
        for width in (16, 17, 20):
            chunk = _values(rng, (rows, width))
            assert _same(openpi_g1.policy_actions_to_realm(chunk, min(width, 17)),
                         _g1_actions_533764e(chunk, min(width, 17)))
            assert _same(openpi_g1.policy_actions_to_realm(chunk[0]), _g1_actions_533764e(chunk[0]))
            lbm.horizon, lbm.action_dim = int(rng.integers(1, 45)), 16
            assert _same(lbm.chunk({"actions": chunk}), _lbm_chunk_533764e(lbm.horizon, 16, {"actions": chunk}))
        yam = _values(rng, (rows, 14))
        assert _same(openpi_yam.policy_actions_to_realm(yam), _yam_actions_533764e(yam))
        assert _same(openpi_yam.policy_actions_to_realm(yam[0]), _yam_actions_533764e(yam[0]))


def test_steps_to_query_equals_the_retired_bodies():
    from realm.inference.chunks import ChunkClient
    from realm.inference.unifolm_client import UnifoLMClient

    rng = np.random.default_rng(2)
    chunked, unifolm = ChunkClient(), object.__new__(UnifoLMClient)
    for _ in range(2000):
        n = int(rng.integers(1, 9))
        queues = [list(range(int(rng.integers(0, 30)))) for _ in range(n)]
        last = None if rng.random() < 0.3 else rng.random(n) < 0.6
        given = None if rng.random() < 0.5 else rng.random(n) < 0.6
        expected = _steps_to_query_533764e(queues, last, given)
        for client in (chunked, unifolm):
            client.queues, client._active = queues, last
            assert client.steps_to_query(given) == expected
