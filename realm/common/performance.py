"""Opt-in wall-clock phase timings; never changes simulation cadence.

`profile` is asynchronous (GPU work lands at the next sync); `sync_profile` syncs around each phase, slower."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

_NO_TIMING = nullcontext()


class Timings:
    def __init__(self, enabled=False, ranges=None, sync=None):
        self.enabled = enabled or ranges is not None or sync is not None
        self.ranges = ranges
        self.sync = sync  # callable run before and after every timed phase (device synchronization)
        self.started = time.perf_counter()
        self.sections = defaultdict(lambda: [0., 0])

    @classmethod
    def from_perf(cls, flags):
        ranges = None
        if "nvtx" in flags:
            # VERIFY-IN-CONTAINER: annotations in the CUDA-enabled runtime's Nsight trace.
            from torch.cuda import nvtx

            ranges = nvtx
        sync = None
        if "sync_profile" in flags:
            # VERIFY-IN-CONTAINER: synchronizes the CUDA-enabled runtime's default device.
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("--perf sync_profile needs CUDA-enabled torch")
            sync = torch.cuda.synchronize
        return cls("profile" in flags, ranges=ranges, sync=sync)

    def measure(self, name):
        return self._measure(name) if self.enabled else _NO_TIMING

    @contextmanager
    def _measure(self, name):
        if self.sync is not None:
            self.sync()
        start = time.perf_counter()
        if self.ranges is not None:
            self.ranges.range_push(f"REALM/{name}")
        try:
            yield
        finally:
            if self.sync is not None:
                self.sync()
            if self.ranges is not None:
                self.ranges.range_pop()
            section = self.sections[name]
            section[0] += time.perf_counter() - start
            section[1] += 1

    def write(self, root):
        if self.enabled:
            path = Path(root) / "performance.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(
                elapsed_s=time.perf_counter()-self.started,
                synchronized=self.sync is not None,
                phases={name: dict(seconds=seconds, calls=count)
                        for name, (seconds, count) in self.sections.items()},
            ), indent=2) + "\n")
