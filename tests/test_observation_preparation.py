"""Ordered, independently owned CPU observations and unchanged NumPy wire bytes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from threading import Barrier, get_ident

import numpy as np
import pytest

from realm.inference.client import _OpenPIAdapter
from realm.inference.observations import ObservationBatcher


def vendored(name):
    path = Path(__file__).resolve().parents[1] / "packages/openpi-client/src/openpi_client" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"realm_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_identical(left, right):
    if isinstance(left, dict):
        assert list(left) == list(right)
        for key in left:
            assert_identical(left[key], right[key])
    elif isinstance(left, np.ndarray):
        assert (left.shape, left.dtype, left.tobytes()) == (right.shape, right.dtype, right.tobytes())
    else:
        assert left == right


def test_observation_workers_are_bounded_ordered_reused_and_owned():
    batcher, other = ObservationBatcher(), ObservationBatcher()
    barrier, threads = Barrier(4), set()
    caller = get_ident()

    def prepare(index):
        threads.add(get_ident())
        barrier.wait(timeout=5)
        return index

    assert batcher.map(lambda value: value, [0]) == [0]
    assert batcher._pool is None
    try:
        for _ in range(3):
            assert batcher.map(prepare, list(range(8))) == list(range(8))
        assert len(threads) == 4 and caller not in threads
        assert other._pool is None
    finally:
        batcher.close()
        other.close()
    assert batcher._pool is None


@pytest.mark.parametrize("kind", ["droid"])
def test_parallel_preparation_retains_pixels_state_dtype_and_key_order(kind):
    resize = vendored("image_tools").resize_with_pad
    rng = np.random.default_rng(13)
    # Include RGB views into RGBA storage and a differently sized wrist crop.
    images = {view: rng.integers(0, 256, (4, 72, 128, 4), np.uint8)[..., :3]
              for view in ("head_left", "head_right", "left_wrist", "right_wrist")}
    images["right_wrist"] = images["right_wrist"][:, 7:64]
    obs = dict(state=rng.random((4, 16 if kind in ("droid", "g1") else 14)), images=images)
    client = _OpenPIAdapter.__new__(_OpenPIAdapter)
    client.resize = resize

    def request(i):
        return client.request(str(i), images["head_left"][i], images["head_right"][i],
                              images["left_wrist"][i], obs["state"][i, :7], .25,
                              use_base_im_second=bool(i % 2))

    batcher = ObservationBatcher()
    try:
        reference = [request(i) for i in range(4)]
        actual = batcher.map(request, list(range(4)))
        for left, right in zip(reference, actual):
            assert_identical(left, right)
    finally:
        batcher.close()


def test_numpy_codec_preserves_exact_messages_and_decoded_ownership():
    msgpack = pytest.importorskip("msgpack")
    codec = vendored("msgpack_numpy")

    def reference(obj):
        result = codec.pack_array(obj)
        if isinstance(obj, np.ndarray):
            result[b"data"] = obj.tobytes()
        return result

    arrays = [np.arange(120, dtype=dtype).reshape(4, 5, 6)
              for dtype in (np.uint8, np.float32, ">f8", np.int64)]
    arrays += [arrays[0][:, ::-1, ::2], np.asfortranarray(arrays[1]), np.zeros((0, 3)),
               np.array(2.), np.array(["2020-01-01"], dtype="datetime64[D]"),
               np.array(["one", "two"]), np.array([b"a", b"b"]), np.array([True, False])]
    arrays[1].flags.writeable = False
    payload = dict(batch=arrays, scalar=np.float32(.1))
    expected = msgpack.packb(payload, default=reference)
    assert codec.packb(payload) == expected
    assert codec.Packer().pack(payload) == expected
    decoded = codec.unpackb(expected)
    for original, value in zip(arrays, decoded["batch"]):
        assert_identical(original, value)
        assert not value.flags.writeable and not np.shares_memory(original, value)
    arrays[0][:] = 99
    assert decoded["batch"][0].flat[0] == 0
    for dtype in (complex, object, [("field", int)]):
        with pytest.raises(ValueError, match="Unsupported dtype"):
            codec.packb(np.zeros(3, dtype=dtype))
