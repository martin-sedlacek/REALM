"""Bulk recording preserves episode prefixes, varying dtypes and independent owned storage."""

from __future__ import annotations

import numpy as np
import pytest

from realm.results.trajectory import TrajectoryBuffer


@pytest.mark.parametrize("dtypes", [(np.float32,) * 4, (np.uint64, np.float32, np.int16, ">f8"),
                                   (">f4",) * 4])
def test_dense_wave_matches_row_stacking_for_early_and_late_finishers(dtypes):
    buffer = TrajectoryBuffer(8, 3)
    reference = [[] for _ in range(3)]
    lengths = [1, 2, 4]
    for t, dtype in enumerate(dtypes):
        frame = np.full((3, 7), (2**63 + 9) if dtype == np.uint64 else t + .25, dtype=dtype)
        buffer.append("actions", frame)
        for i, length in enumerate(lengths):
            if t < length:
                reference[i].append(frame[i].copy())
        frame[:] = 0
    for i, length in enumerate(lengths):
        expected = np.stack(reference[i])
        actual = buffer.trajectory("actions", i, length)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype and actual.flags.owndata and actual.flags.c_contiguous
        actual[:] = 0
        np.testing.assert_array_equal(buffer.trajectory("actions", i, length), expected)


def test_channels_and_capacity_are_independent_and_recordings_cannot_grow_unbounded():
    buffer = TrajectoryBuffer(2, 2)
    for t in range(2):
        buffer.append("states", np.full((2, 17), t, np.float32))
        buffer.append("hands", np.full((2, 6), t, np.float64))
    assert buffer.trajectory("states", 1, 2).shape == (2, 17)
    assert buffer.trajectory("hands", 1, 2).shape == (2, 6)
    assert buffer.nbytes == 2 * 2 * (17 * 4 + 6 * 8)
    with pytest.raises(ValueError, match="capacity"):
        buffer.append("states", np.zeros((2, 17)))
    with pytest.raises(ValueError, match="nonempty"):
        buffer.trajectory("states", 1, 0)
    with pytest.raises(ValueError, match="shape"):
        buffer.append("invalid", np.zeros((3, 2)))


def test_width_changes_fail_instead_of_silently_broadcasting():
    buffer = TrajectoryBuffer(2, 2)
    buffer.append("states", np.zeros((2, 17)))
    with pytest.raises(ValueError, match="width"):
        buffer.append("states", np.zeros((2, 1)))
