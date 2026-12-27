"""Dense wave storage: bulk frame copies with per-episode dtype and ownership preserved."""

from __future__ import annotations

import numpy as np


class TrajectoryBuffer:
    """One numeric slab per channel and dtype; extraction promotes only an episode's prefix, as stacking would."""

    def __init__(self, capacity, num_envs):
        self.capacity, self.num_envs = capacity, num_envs
        self._buffers, self._dtypes, self._prefix = {}, {}, {}

    def append(self, channel, values):
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[0] != self.num_envs:
            raise ValueError("trajectory frames must have shape (num_envs, width)")
        buffers = self._buffers.setdefault(channel, {})
        dtypes = self._dtypes.setdefault(channel, [])
        step = len(dtypes)
        if step >= self.capacity:
            raise ValueError("trajectory exceeds its declared capacity")
        if dtypes and values.shape[1] != buffers[dtypes[0]].shape[2]:
            raise ValueError("trajectory width changed within a wave")
        dtype = values.dtype
        if dtype not in buffers:
            buffers[dtype] = np.empty((self.capacity, *values.shape), dtype=dtype)
        buffers[dtype][step] = values
        if step == self._prefix.get(channel, 0) and (not dtypes or dtype == dtypes[0]):
            self._prefix[channel] = step + 1
        dtypes.append(dtype)

    def trajectory(self, channel, slot, length):
        dtypes = self._dtypes[channel]
        if not 0 < length <= len(dtypes) or not 0 <= slot < self.num_envs:
            raise ValueError("trajectory must select a nonempty recorded episode prefix")
        buffers = self._buffers[channel]
        if length <= self._prefix[channel]:
            return buffers[dtypes[0]][:length, slot].astype(np.result_type(dtypes[0]), copy=True)
        return np.stack([buffers[dtypes[t]][t, slot] for t in range(length)])

    def empty(self, channel):
        "A ``(0, width)`` episode of ``channel`` in its first frame's dtype: an env that never completed a step."
        dtypes = self._dtypes[channel]
        width = self._buffers[channel][dtypes[0]].shape[2]
        return np.empty((0, width), dtype=np.result_type(dtypes[0]))

    @property
    def nbytes(self):
        return sum(buffer.nbytes for buffers in self._buffers.values() for buffer in buffers.values())
