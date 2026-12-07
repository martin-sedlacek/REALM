"""Bounded CPU preparation of independent observations, before an ordered policy query."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

_WORKERS = 4


class ObservationBatcher:
    """Keep image workers across batches; transport calls stay on the caller's thread."""

    def __init__(self):
        self._pool = None

    def map(self, prepare, items):
        if len(items) < 2:
            return [prepare(item) for item in items]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(_WORKERS, thread_name_prefix="observation")
        return list(self._pool.map(prepare, items))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
