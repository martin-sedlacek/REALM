"""NumPy stand-ins for Isaac Lab 3 assets, sensors and cameras.

Each exposes ``.data.<field>.torch`` (a ProxyArray's torch view) as a :class:`FakeTensor`: a NumPy
array with the tensor methods the environments call (``cpu``, ``numpy``, ``detach``, ``clone``).
Writes to the simulator (``write_*`` / ``set_*`` / ``reset`` / ``update``) are recorded in ``calls``
in call order, so a test can pin what reached the simulator and in which order. A fake given a shared
``journal`` (:meth:`journal_into`) also appends ``(label, member)`` there for each write and each read: an
articulation's ``data.<field>`` (Isaac Lab computes those properties on read), a sensor's or camera's ``data``
(which refreshes its outdated buffers), so one list orders the reads and writes of every fake in a scene.
When that journal is a :class:`Journal`, each recorded call's arguments also land in ``journal.values``, in call
order; :func:`value_digest` turns them into a host-independent digest of what was written.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np

#: Decimals kept of every written float before it is hashed. A float64 computed through BLAS or a SIMD-dispatched
#: transcendental (a matmul, a norm, a sine) can differ in its last bits between CPUs (NOTE 78); rounding to 1e-9
#: hides that and still moves with any change a restructuring could make. A float32 value's last bit is far above
#: 1e-9, so a harness computes the float32 values it pins on host-independent kernels (``tests/fakes/droid_env.py``:
#: matmul and trigonometry).
DIGEST_DECIMALS = 9


class Journal(list):
    """The ordered ``(label, member, ...)`` reads and writes of a scene's fakes; ``values``: the ``(label, member,
    args, kwargs)`` of every recorded call, in order. ``clear`` empties both."""

    def __init__(self, *entries):
        super().__init__(*entries)
        self.values = []

    def clear(self):
        super().clear()
        self.values.clear()


def _canonical(value):
    "Bytes that name ``value`` exactly, floats rounded to :data:`DIGEST_DECIMALS` (``-0.0`` and NaN made canonical)."
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value).encode()
    if isinstance(value, dict):
        return b"{" + b",".join(_canonical(k) + b":" + _canonical(v) for k, v in sorted(value.items())) + b"}"
    if isinstance(value, (list, tuple)) and not all(isinstance(v, (int, float, np.number)) for v in value):
        return b"[" + b",".join(_canonical(v) for v in value) + b"]"
    if isinstance(value, (float, np.floating)):
        return b"f" + _canonical(np.array([value]))
    array = np.asarray(value)
    if array.dtype == object:
        return repr(value).encode()
    head = f"{array.dtype.str}{array.shape}:".encode()
    if array.dtype.kind == "f":
        exact = np.round(array.astype(np.float64), DIGEST_DECIMALS) + 0.0      # + 0.0: -0.0 -> 0.0
        exact[np.isnan(exact)] = np.nan
        return head + exact.astype("<f8").tobytes()
    return head + np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<")).tobytes()


def value_digest(args=(), kwargs=None) -> str:
    "12 hex digits naming a call's arguments (keywords by name), the same on every host."
    blob = _canonical(list(args)) + b"|" + _canonical(dict(kwargs or {}))
    return hashlib.sha256(blob).hexdigest()[:12]


class FakeTensor(np.ndarray):
    device = SimpleNamespace(type="cpu")

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def detach(self):
        return self

    def clone(self):
        return self.copy()

    def new_empty(self, shape):
        return np.empty(shape, dtype=self.dtype).view(FakeTensor)

    def new_tensor(self, values):
        return np.array(values, dtype=self.dtype).view(FakeTensor)

    def numel(self):
        return self.size

    def amax(self, dim):
        return self.max(axis=dim)

    def sum(self, *args, dim=None, **kwargs):
        if dim is not None:
            kwargs["axis"] = dim
        return super().sum(*args, **kwargs)


class FakeProxyArray:
    """An Isaac Lab ProxyArray: ``.torch`` is the data."""

    def __init__(self, values):
        self.torch = np.array(values).view(FakeTensor)


class FakeData(SimpleNamespace):
    "Data fields; a read of one is noted in the owner's journal when the owner has one."
    __slots__ = ("_owner",)

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if not name.startswith("_"):
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.note(f"data.{name}")
        return value


def fake_data(**fields):
    return FakeData(**{name: FakeProxyArray(values) for name, values in fields.items()})


class _Recorder:
    _RECORDED = ("write_", "set_", "reset", "update")
    journal = None
    label = None

    def __init__(self):
        self.calls = []

    def journal_into(self, journal, label):
        "Also append ``(label, member)`` to the shared ``journal`` for every recorded call and read."
        self.journal, self.label = journal, label
        return self

    def note(self, member):
        if self.journal is not None:
            self.journal.append((self.label, member))

    def __getattr__(self, name):
        if not name.startswith(self._RECORDED):
            raise AttributeError(name)

        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            self.note(name)
            if isinstance(self.journal, Journal):
                self.journal.values.append((self.label, name, args, kwargs))
        return record


class FakeArticulation(_Recorder):
    """``FakeArticulation(joint_names=[...], body_names=[...], joint_pos=(N, J), root_pose_w=(N, 7), ...)``."""

    def __init__(self, joint_names=(), body_names=(), **fields):
        super().__init__()
        self.joint_names = list(joint_names)
        self.body_names = list(body_names)
        self.data = fake_data(**fields)
        first = next(iter(vars(self.data).values()), None)
        self.num_instances = 0 if first is None else len(first.torch)
        self.data._owner = self

    def find_joints(self, names):
        ids = [self.joint_names.index(name) for name in names]
        return ids, [self.joint_names[i] for i in ids]

    def find_bodies(self, names):
        ids = [self.body_names.index(name) for name in names]
        return ids, [self.body_names[i] for i in ids]


class FakeSensor(_Recorder):
    """A contact sensor: ``FakeSensor(net_normal_forces_w=(N, B, 3), normal_force_matrix_w=...)``."""

    def __init__(self, **fields):
        super().__init__()
        self._data = fake_data(**fields)

    @property
    def data(self):
        self.note("data")
        return self._data


class FakeCamera(_Recorder):
    """``FakeCamera(rgb=(N, H, W, 4), depth=(N, H, W, 1), info={"semantic_segmentation": {...}})``; ``poses``: the
    camera's pose fields (``pos_w``, ``quat_w_world``, ...)."""

    def __init__(self, info=None, poses=None, **outputs):
        super().__init__()
        self._data = SimpleNamespace(output={name: FakeProxyArray(values) for name, values in outputs.items()},
                                     info=dict(info or {}),
                                     **{name: FakeProxyArray(values) for name, values in (poses or {}).items()})

    @property
    def data(self):
        self.note("data")
        return self._data
