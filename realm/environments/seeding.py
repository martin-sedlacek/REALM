"""Per-task random streams: one parent draw per rollout, child seeded with it and the task's global id."""
from __future__ import annotations

import hashlib

import numpy as np


def task_words(task_uuid: str) -> list:
    """The task id as four 32-bit words (SHA-256, so it is stable across processes and platforms)."""
    digest = hashlib.sha256(str(task_uuid).encode("utf-8")).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]


def task_stream(rng: np.random.Generator, task_uuid: str) -> np.random.Generator:
    """A generator for one rollout of ``task_uuid``: advances ``rng`` by exactly one draw."""
    return np.random.default_rng([int(rng.integers(2 ** 63)), *task_words(task_uuid)])
