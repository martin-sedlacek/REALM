"""DROID's env (``env.droid_env``) on the host, over recording stand-ins for the simulator.

:func:`load` imports ``realm.environments.env`` against stand-in ``isaaclab`` / ``pxr`` / ``warp`` / ``torch`` modules
(NumPy behind the ``torch`` functions the env, the scene builder's reset helpers and ``DroidController`` call); the
``realm`` modules that import added are dropped when the test ends, so no later test sees a module bound to a stand-in.
:func:`open_env` builds a wave through the env's own constructor over a real plan, robot definition, scene layout,
``DroidController`` and ``EEControl``. What the build would hand back (``scene_builder.build_scene``) is
:func:`fake_scene`: the scene, the simulation context, the stage, the articulations, the contact sensors and the
cameras are fakes that write into one :class:`~tests.fakes.sim_data.Journal`, and so do the PhysX / Newton managers
behind the rebind snapshot, the timer scopes (``Timings`` with its range hooks recording) and the IK worker (its
inputs are recorded; it answers with a fixed function of them). Every ``sim.step`` moves the fake robot and objects by
a fixed increment, so each substep reads, and writes, different values.

Host independence: the float32 values the env writes come from the stand-in ``torch``, whose matmul and
trigonometry are computed here on IEEE elementwise operations and the C library (no BLAS, no SIMD-dispatched
transcendental), so they are the same bits on every x86 host; float64 values are rounded before they are hashed
(``sim_data.DIGEST_DECIMALS``).

These are the one place that knows how DROID's env is composed: the tests drive construction, ``reset``,
``warmup``, ``step``, ``rebind`` and ``close`` and read the journal.
"""
from __future__ import annotations

import importlib
import math
import sys
from types import SimpleNamespace

import numpy as np

from tests.fakes.sim_data import FakeArticulation, FakeCamera, FakeSensor, FakeTensor, Journal
from tests.fakes.simulator import StubModule, _Finder, is_simulator

FRAME = (16, 12)              # the fake cameras' frame (W, H)
DEVICE = "cpu"


# ----- a NumPy torch whose float32 results do not depend on the CPU ---------------------------------------------------

_LIBM = {np.sin: math.sin, np.cos: math.cos, np.tan: math.tan, np.arcsin: math.asin, np.arccos: math.acos,
         np.arctan: math.atan, np.arctan2: math.atan2, np.exp: math.exp, np.log: math.log}


def _wrap(value):
    if isinstance(value, np.ndarray) and not isinstance(value, Tensor):
        return value.view(Tensor)
    if isinstance(value, tuple):
        return tuple(_wrap(v) for v in value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _plain(value):
    return np.asarray(value) if isinstance(value, np.ndarray) else value


def matmul(a, b):
    """``a @ b`` with NumPy's broadcasting and result dtype, accumulated over the inner axis one term at a time in
    float64 (elementwise products and sums only: the same bits on every host, unlike a BLAS kernel)."""
    a, b = np.asarray(a), np.asarray(b)
    dtype = np.result_type(a, b)
    vector_a, vector_b = a.ndim == 1, b.ndim == 1
    a64 = (a[None, :] if vector_a else a).astype(np.float64)
    b64 = (b[:, None] if vector_b else b).astype(np.float64)
    out = a64[..., :, 0, None] * b64[..., 0, None, :]
    for k in range(1, a64.shape[-1]):
        out = out + a64[..., :, k, None] * b64[..., k, None, :]
    if vector_a:
        out = out[..., 0, :]
    if vector_b:
        out = out[..., 0]
    return out.astype(dtype)


class Tensor(FakeTensor):
    """A ``torch.Tensor`` stand-in: torch's ``sum`` / ``transpose`` / ``unsqueeze`` / ``to`` on NumPy; matmul and
    trigonometry on host-independent kernels (:func:`matmul`, the C library's ``math``)."""

    is_cuda = False

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method == "__call__" and not kwargs.get("out"):
            if ufunc is np.matmul:
                return _wrap(matmul(*inputs))
            if ufunc in _LIBM:
                arrays = [np.asarray(x) for x in inputs]
                dtype = np.result_type(*arrays)
                dtype = dtype if dtype.kind == "f" else np.dtype(np.float64)
                compute = np.vectorize(_LIBM[ufunc], otypes=[np.float64])
                return _wrap(np.asarray(compute(*[x.astype(np.float64) for x in arrays])).astype(dtype))
        inputs = tuple(_plain(x) for x in inputs)
        if kwargs.get("out"):
            kwargs["out"] = tuple(_plain(x) for x in kwargs["out"])
        return _wrap(getattr(ufunc, method)(*inputs, **kwargs))

    def __array_function__(self, func, types, args, kwargs):
        return _wrap(super().__array_function__(func, tuple(np.ndarray if t is Tensor else t for t in types),
                                                args, kwargs))

    def sum(self, *args, dim=None, keepdim=False, **kwargs):
        if dim is not None:
            kwargs["axis"] = dim
        if keepdim:
            kwargs["keepdims"] = True
        return _wrap(np.asarray(self).sum(*args, **kwargs))

    def amax(self, dim):
        return _wrap(np.asarray(self).max(axis=dim))

    def transpose(self, *axes):
        return self.swapaxes(*axes) if len(axes) == 2 else super().transpose(*axes)

    def unsqueeze(self, dim):
        return _wrap(np.expand_dims(np.asarray(self), dim))

    def to(self, target):
        return self if isinstance(target, str) else _wrap(np.asarray(self).astype(target))

    def double(self):
        return self.to(np.float64)

    def clone(self):
        return _wrap(np.array(self))

    def new_empty(self, shape):
        return _wrap(np.empty(shape, dtype=self.dtype))

    def new_tensor(self, values):
        return _wrap(np.array(values, dtype=self.dtype))


def tensor(data, dtype=None, device=None):
    "``torch.tensor``: a copy; Python floats become float32 (torch's default dtype)."
    array = np.array(np.asarray(data) if isinstance(data, np.ndarray) else data, dtype=dtype)
    if dtype is None and not isinstance(data, np.ndarray) and array.dtype == np.float64:
        array = array.astype(np.float32)
    return _wrap(array)


def as_tensor(data, dtype=None, device=None):
    "``torch.as_tensor``: no copy when nothing changes."
    if isinstance(data, Tensor) and (dtype is None or data.dtype == dtype):
        return data
    if isinstance(data, np.ndarray):
        return _wrap(np.asarray(data, dtype=dtype))
    return tensor(data, dtype=dtype)


def _shape(shape):
    return tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape


def _torch():
    "The ``torch`` functions the DROID env, scene_builder's reset helpers, DroidController and realm.sim.arrays call."
    def norm(x, dim=None):
        x = np.asarray(x)
        return _wrap(np.sqrt((x * x).sum(axis=dim)))

    return dict(
        Tensor=Tensor, float32=np.float32, float64=np.float64, int32=np.int32, int64=np.int64, long=np.int64,
        bool=np.bool_,
        tensor=tensor, as_tensor=as_tensor,
        zeros=lambda *shape, device=None, dtype=None: _wrap(np.zeros(_shape(shape), dtype=dtype or np.float32)),
        ones=lambda *shape, device=None, dtype=None: _wrap(np.ones(_shape(shape), dtype=dtype or np.float32)),
        zeros_like=lambda x, dtype=None: _wrap(np.zeros_like(np.asarray(x), dtype=dtype)),
        stack=lambda xs, dim=0: _wrap(np.stack([np.asarray(x) for x in xs], axis=dim)),
        cat=lambda xs, dim=0: _wrap(np.concatenate([np.asarray(x) for x in xs], axis=dim)),
        minimum=lambda a, b: _wrap(np.minimum(np.asarray(a), np.asarray(b))),
        maximum=lambda a, b: _wrap(np.maximum(np.asarray(a), np.asarray(b))),
        linalg=SimpleNamespace(norm=norm, vector_norm=norm),
        cuda=SimpleNamespace(is_available=lambda: False, synchronize=lambda: None),
    )


def _quat_mul(a, b):
    "Hamilton product of xyzw quaternions, elementwise."
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _quat_conj(q):
    return np.concatenate([-q[..., :3], q[..., 3:]], -1)


def _rotate(q, v):
    "``v`` rotated by unit xyzw ``q``, elementwise."
    pure = np.concatenate([v, np.zeros(v.shape[:-1] + (1,))], -1)
    return _quat_mul(_quat_mul(q, pure), _quat_conj(q))[..., :3]


def _unit(q):
    q = np.asarray(q, np.float64)
    return q / np.sqrt((q * q).sum(-1, keepdims=True))


def matrix_from_quat(quat):
    "Isaac Lab 3 ``matrix_from_quat`` (xyzw), elementwise: the columns are the rotated unit axes."
    q = _unit(quat)
    axes = np.eye(3)
    columns = [_rotate(q, np.broadcast_to(axis, q.shape[:-1] + (3,))) for axis in axes]
    return _wrap(np.stack(columns, -1).astype(np.asarray(quat).dtype))


def subtract_frame_transforms(t01, q01, t02, q02):
    "Isaac Lab 3 ``subtract_frame_transforms`` (xyzw): frame 2 in frame 1."
    dtype = np.asarray(t02).dtype
    q01, q02 = _unit(q01), _unit(q02)
    inverse = _quat_conj(q01)
    position = _rotate(inverse, np.asarray(t02, np.float64) - np.asarray(t01, np.float64))
    return _wrap(position.astype(dtype)), _wrap(_quat_mul(inverse, q02).astype(dtype))


# ----- the managers, the stage and the timers -------------------------------------------------------------------------

class SimulationContext:
    "Only ``clear_instance`` is reached after the build (``scene_builder.close_scene``)."
    journal = None

    @classmethod
    def clear_instance(cls):
        cls.journal.append(("SimulationContext", "clear_instance"))


class WarpArray:
    "A Newton ``State`` array: ``assign`` writes it back."

    def __init__(self, journal, label, values):
        self.journal, self.label, self.values = journal, label, np.asarray(values)

    def assign(self, saved):
        self.journal.append((self.label, "assign"))
        self.journal.values.append((self.label, "assign", (saved.values,), {}))


def _warp():
    def clone(array):
        if isinstance(array, WarpArray):
            return WarpArray(array.journal, array.label, array.values.copy())
        return np.array(array)

    return dict(clone=clone, array=lambda values, dtype=None, device=None: np.asarray(values, dtype=dtype),
                int32=np.int32, float32=np.float32)


class NewtonManager:
    "``isaaclab_newton.physics.NewtonManager``: the one ``State`` a rebind restores."
    journal = None
    state = None

    @classmethod
    def get_state_0(cls):
        cls.journal.append(("NewtonManager", "get_state_0"))
        return cls.state

    @classmethod
    def invalidate_fk(cls):
        cls.journal.append(("NewtonManager", "invalidate_fk"))


class BodyView:
    "A PhysX rigid-body view over the authored bodies (``create_rigid_body_view``)."

    def __init__(self, journal, globs):
        self.journal, self.count = journal, len(globs)
        self.poses = np.tile(np.r_[0.5, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0], (self.count, 1))
        self.velocities = np.zeros((self.count, 6))

    def get_transforms(self):
        self.journal.append(("body_view", "get_transforms"))
        return self.poses

    def get_velocities(self):
        self.journal.append(("body_view", "get_velocities"))
        return self.velocities

    def set_transforms(self, values, indices):
        self.journal.append(("body_view", "set_transforms"))
        self.journal.values.append(("body_view", "set_transforms", (values,), dict(indices=indices)))

    def set_velocities(self, values, indices):
        self.journal.append(("body_view", "set_velocities"))
        self.journal.values.append(("body_view", "set_velocities", (values,), dict(indices=indices)))


class PhysxManager:
    "``isaaclab_physx.physics.PhysxManager``."
    journal = None

    @classmethod
    def get_physics_sim_view(cls):
        cls.journal.append(("PhysxManager", "get_physics_sim_view"))
        journal = cls.journal

        def create_rigid_body_view(globs):
            journal.append(("PhysxManager", "create_rigid_body_view", *globs))
            return BodyView(journal, globs)
        return SimpleNamespace(create_rigid_body_view=create_rigid_body_view)

    @classmethod
    def invalidate_transforms(cls):
        cls.journal.append(("PhysxManager", "invalidate_transforms"))


class RigidBodyAPI:
    "``UsdPhysics.RigidBodyAPI``: a prim's rigid-body flags."

    def __init__(self, prim):
        self.prim = prim

    def GetRigidBodyEnabledAttr(self):
        return SimpleNamespace(Get=lambda: self.prim.enabled)

    def GetKinematicEnabledAttr(self):
        return SimpleNamespace(Get=lambda: self.prim.kinematic)


class Prim:
    def __init__(self, path, rigid=False, enabled=True, kinematic=False, children=()):
        self.path, self.rigid, self.enabled, self.kinematic, self.children = path, rigid, enabled, kinematic, children

    def GetPath(self):
        return self.path

    def HasAPI(self, api):
        return api is RigidBodyAPI and self.rigid

    def IsA(self, schema):
        "No geometry: the scorer keeps the planned boxes (``DroidReader._scored_geometry``)."
        return False


def prim_range(prim, predicate=None):
    "``Usd.PrimRange``: the prim and its descendants, depth first."
    yield prim
    for child in prim.children:
        yield from prim_range(child)


class Stage:
    """env_0's prims: the robot and the object entities (each reset by its own view), an authored desk (a dynamic
    rigid body no view resets: what a PhysX rebind restores), a kinematic and a disabled body (skipped)."""

    def __init__(self, env0, keys):
        owned = [Prim(f"{env0}/Robot", rigid=True)] + [Prim(f"{env0}/{key}", rigid=True) for key in keys]
        authored = [Prim(f"{env0}/Desk", rigid=True), Prim(f"{env0}/Rail", rigid=True, kinematic=True),
                    Prim(f"{env0}/Shelf", rigid=True, enabled=False)]
        self.root = Prim(env0, children=owned + authored)

    def GetPrimAtPath(self, path):
        return self.root


class Ranges:
    "``Timings``' range hooks (nvtx): every timer scope's entry and exit in the journal."

    def __init__(self, journal):
        self.journal = journal

    def range_push(self, name):
        self.journal.append(("timings", "push", name))

    def range_pop(self):
        self.journal.append(("timings", "pop"))


def _modules(journal):
    def update_batch(cameras, dt):
        journal.append(("cameras", "update_batch", len(cameras), dt))

    return {
        "torch": _torch(),
        "warp": _warp(),
        "pxr": dict(Usd=SimpleNamespace(PrimRange=prim_range, TraverseInstanceProxies=lambda: None),
                    UsdGeom=SimpleNamespace(Gprim="Gprim"), UsdPhysics=SimpleNamespace(RigidBodyAPI=RigidBodyAPI)),
        "isaaclab": {},
        "isaaclab.sim": dict(SimulationContext=SimulationContext),
        "isaaclab.sensors": dict(SensorBase=SimpleNamespace(update_batch=update_batch)),
        "isaaclab.utils": {},
        "isaaclab.utils.math": dict(matrix_from_quat=matrix_from_quat,
                                    subtract_frame_transforms=subtract_frame_transforms),
        "isaaclab_physx": {},
        "isaaclab_physx.physics": dict(PhysxManager=PhysxManager),
        "isaaclab_newton": {},
        "isaaclab_newton.physics": dict(NewtonManager=NewtonManager),
    }


def _keep_until_teardown(monkeypatch, name):
    "A module imported during the test: removed from ``sys.modules`` and from its package afterwards."
    module = sys.modules.pop(name)
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent in sys.modules and getattr(sys.modules[parent], child, None) is module:
        delattr(sys.modules[parent], child)
        monkeypatch.setattr(sys.modules[parent], child, module, raising=False)


def load(monkeypatch):
    "``realm.environments.env`` imported against the stand-ins; returns ``(module, journal)``."
    journal = Journal()
    for manager in (SimulationContext, NewtonManager, PhysxManager):
        monkeypatch.setattr(manager, "journal", journal)
    stubs = _modules(journal)
    for name in [name for name in sys.modules if is_simulator(name)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])   # any other simulator module: stand-ins
    for name, attributes in stubs.items():
        module = StubModule(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    for name in stubs:
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, sys.modules[name])
    for name in ("realm.environments.env", "realm.sim.scene_builder", "realm.robots.ik_worker"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    before = set(sys.modules)
    module = importlib.import_module("realm.environments.env")
    # the fakes build no asset root: the run-start guard on the prepared twin files is tested in test_twin_assets
    monkeypatch.setattr(module, "require_current_twin_assets", lambda plan, **_: None)
    importlib.import_module("realm.robots.ik_worker")
    added = set(sys.modules) - before
    dropped = (n for n in added if n == "realm" or n.startswith("realm.") or is_simulator(n))
    for name in sorted(dropped, key=len, reverse=True):
        _keep_until_teardown(monkeypatch, name)
    return module, journal


# ----- the scene ------------------------------------------------------------------------------------------------------

class FakeScene:
    "An ``InteractiveScene``: buffer writes, updates and resets go to the journal."

    def __init__(self, journal, env_origins, keys):
        self.journal = journal
        self.env_origins = env_origins
        self.env_prim_paths = [f"/World/envs/env_{i}" for i in range(len(env_origins))]
        self.stage = Stage(self.env_prim_paths[0], keys)

    def write_data_to_sim(self):
        self.journal.append(("scene", "write_data_to_sim"))

    def update(self, dt):
        self.journal.append(("scene", "update", dt))

    def reset(self):
        self.journal.append(("scene", "reset"))


class FakeSim:
    """A ``SimulationContext`` after start-up: steps, renders, forwards and the teardown go to the journal; every
    step calls ``advance`` (the fake physics)."""

    has_gui = False
    device = DEVICE

    def __init__(self, journal, physics_dt, advance):
        self.journal, self.physics_dt, self.advance = journal, physics_dt, advance

    def get_physics_dt(self):
        return self.physics_dt

    def step(self, render):
        self.journal.append(("sim", "step", render))
        self.advance()

    def render(self):
        self.journal.append(("sim", "render"))

    def forward(self):
        self.journal.append(("sim", "forward"))

    def stop(self):
        self.journal.append(("sim", "stop"))

    def get_or_create_backend(self, renderer_cfg):
        "One renderer backend per renderer config (Isaac Lab 3.0.0); its history reset goes to the journal."
        self.journal.append(("sim", "get_or_create_backend", renderer_cfg))
        journal, backends = self.journal, self.__dict__.setdefault("_backends", {})
        if renderer_cfg not in backends:
            backends[renderer_cfg] = SimpleNamespace(backend=SimpleNamespace(renderer=SimpleNamespace(
                reset=lambda t: journal.append(("renderer", "reset", renderer_cfg, t)))))
        return backends[renderer_cfg]


class IKWorker:
    """The DM Robotics IK worker (``realm.robots.ik_worker.IKWorker``): records each solve's inputs and answers a
    fixed elementwise function of the joint-space velocity, so the targets move with every input."""

    journal = None

    def __init__(self, num_envs, shards=1):
        self.num_envs = num_envs
        self.journal.append(("ik", "start", num_envs, shards))

    def solve(self, q, qd, velocity):
        self.journal.append(("ik", "solve"))
        self.journal.values.append(("ik", "solve", (q, qd, velocity), {}))
        velocity = np.asarray(velocity, np.float64)
        return 0.01 * velocity[:, [0, 1, 2, 3, 4, 5, 0]] - 0.001 * np.asarray(qd, np.float64)

    def reset(self):
        self.journal.append(("ik", "reset"))

    def close(self):
        self.journal.append(("ik", "close"))


def _float32(values):
    return np.asarray(values, np.float32)


def _robot(definition, num_envs, origins, rng):
    "The Franka with its Robotiq: arm, gripper and follower joints; base, arm, hand, gripper and finger bodies."
    joints = [*definition.arm_joints, definition.gripper_joint, "robotiq_follower_0", "robotiq_follower_1"]
    bodies = [definition.base_link, *(f"panda_link{i}" for i in range(1, 8)), definition.ee_link, "robotiq_base",
              *definition.finger_links]
    n, j, b = num_envs, len(joints), len(bodies)
    reset = np.zeros(j)
    reset[:7] = definition.reset_joint_pos
    joint_pos = reset + rng.normal(0, 0.05, (n, j))
    positions = origins[:, None, :] + [0.0, 0.0, 0.8] + rng.normal(0, 0.2, (n, b, 3))
    quats = _unit(rng.normal(0, 1, (n, b, 4)))
    robot = FakeArticulation(
        joint_names=joints, body_names=bodies,
        default_joint_pos=_float32(np.zeros((n, j))), joint_pos=_float32(joint_pos),
        joint_vel=_float32(rng.normal(0, 0.1, (n, j))), joint_vel_limits=_float32(np.full((n, j), 2.5)),
        body_link_pos_w=_float32(positions), body_link_quat_w=_float32(quats),
        body_link_pose_w=_float32(np.concatenate([positions, quats], -1)),
        body_link_jacobian_w=_float32(rng.normal(0, 0.3, (n, b - 1, 6, j))),
        root_pose_w=_float32(np.c_[origins + [0.0, 0.0, 0.8], np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))]))
    robot.is_fixed_base, robot.num_base_dofs = True, 0
    return robot


def _object(env_ids, specs, origins, rng):
    "An object entity: its instances' root poses at the planned positions plus noise."
    poses = np.array([[*(origins[e] + spec.position), *spec.orientation] for e, spec in zip(env_ids, specs)])
    poses[:, :3] += rng.normal(0, 0.01, (len(env_ids), 3))
    fields = dict(root_pose_w=_float32(poses), root_pos_w=_float32(poses[:, :3]), root_quat_w=_float32(poses[:, 3:]),
                  default_root_pose=_float32(poses), root_vel_w=_float32(np.zeros((len(env_ids), 6))))
    if specs[0].is_articulated:
        fields.update(joint_pos=_float32(np.zeros((len(env_ids), 2))), default_joint_pos=_float32(np.zeros((len(env_ids), 2))),
                      joint_pos_limits=_float32(np.tile([[0.0, 0.3], [0.0, 0.3]], (len(env_ids), 1, 1))))
    return FakeArticulation(joint_names=["base", str((specs[0].articulation or {}).get("joint", "joint"))],
                            **fields)


def _tensors(asset):
    "Every data field of a fake as a :class:`Tensor` (what ``.torch`` hands back), in place."
    data = asset.data if not isinstance(asset, (FakeSensor, FakeCamera)) else asset._data
    proxies = vars(data).values() if not isinstance(asset, FakeCamera) else asset._data.output.values()
    for proxy in proxies:
        if hasattr(proxy, "torch"):
            proxy.torch = proxy.torch.view(Tensor)
    return asset


#: The fake physics: per ``sim.step``, the data fields that move and how far (a fixed draw per field).
MOVING = {"robot": ("joint_pos", "joint_vel", "body_link_pos_w", "body_link_jacobian_w"),
          "object": ("root_pose_w",)}


def fake_scene(journal, plan, preset, camera_setup, seed=0):
    """The ``SceneHandles`` ``scene_builder.build_scene`` would return for ``plan`` on ``preset``: real definition,
    layout and object specs; fake assets, sensors, cameras, scene and simulation context, all journalled."""
    from realm.environments.env_logic import wave_main_names
    from realm.sim.layout import has_view
    from realm.sim.scene_handles import ContactLayout, ObjectHandle, SceneHandles
    from realm.sim.scene_plan import resolve_definition, world_strategy

    rng = np.random.default_rng(seed)
    n = plan.num_envs
    definition = resolve_definition(plan.env_specs[0].robot)
    layout, _ = world_strategy(plan, preset.physics_family)
    origins = np.c_[np.arange(n) * layout.env_spacing, np.zeros((n, 2))]

    robot = _robot(definition, n, origins, rng)
    objects, env_objects, instance_env_ids = {}, [dict() for _ in range(n)], {"robot": list(range(n))}
    for proto in layout.objects:
        key = layout.entity_key(proto.key)
        viewed = has_view(proto.spec)
        if viewed and key not in objects:
            env_ids = list(layout.prototype(key).env_ids)
            specs = [plan.env_specs[e].object(next(p.name for p in layout.objects
                                                   if layout.entity_key(p.key) == key and e in p.env_ids))
                     for e in env_ids]
            objects[key] = _object(env_ids, specs, origins, rng)
            instance_env_ids[key] = env_ids
        for env_id in proto.env_ids:
            spec = plan.env_specs[env_id].object(proto.name)
            handle = ObjectHandle(name=proto.name, key=key, spec=spec, asset=objects.get(key) if viewed else None,
                                  inst=instance_env_ids[key].index(env_id) if viewed else -1,
                                  articulated=spec.is_articulated, joint_id=1 if spec.is_articulated else None)
            if handle.articulated and handle.has_view:
                handle.joint_limits = (0.0, 0.3)
            env_objects[env_id][proto.name] = handle

    specs = plan.env_specs
    main_names = wave_main_names(specs)
    target = specs[0].target_object()
    body_names = list(robot.body_names)
    contacts = ContactLayout(
        finger_keys=["contact_left_finger", "contact_right_finger"], robot_main_key="contact_robot_main",
        robot_target_key=None if target is None else "contact_robot_target", robot_self_key="contact_robot_self",
        main_name=main_names[0], target_name=None if target is None else target.name,
        main_filters=[f"{{ENV_REGEX_NS}}/{name}" for name in main_names],
        target_filters=[] if target is None else [f"{{ENV_REGEX_NS}}/{target.name}"],
        main_names=main_names, main_filter_names=list(main_names))
    sensed, filters = len(body_names), len(main_names)

    def matrix(rows, columns):
        forces = rng.normal(0, 1.0, (n, rows, columns, 3))
        return _float32(np.where(rng.random((n, rows, columns, 1)) < 0.5, forces, 0.0))

    sensors = {key: FakeSensor(normal_force_matrix_w=matrix(1, filters), net_normal_forces_w=_float32(
        rng.normal(0, 1, (n, 1, 3)))) for key in contacts.finger_keys}
    sensors[contacts.robot_main_key] = FakeSensor(normal_force_matrix_w=matrix(sensed, filters),
                                                  net_normal_forces_w=_float32(rng.normal(0, 2, (n, sensed, 3))))
    sensors[contacts.robot_main_key].body_names = body_names
    if target is not None:
        sensors[contacts.robot_target_key] = FakeSensor(normal_force_matrix_w=matrix(sensed, 1))
    sensors[contacts.robot_self_key] = FakeSensor(normal_force_matrix_w=matrix(sensed, sensed))
    sensors[contacts.robot_self_key].filter_object_names = list(body_names)

    cameras = {}
    if camera_setup is not None and camera_setup.render:
        for cam in specs[0].cameras:
            camera = FakeCamera(rgb=rng.integers(0, 255, (n, FRAME[1], FRAME[0], 4), dtype=np.uint8))
            camera.supports_batch_update = True
            camera.cfg = SimpleNamespace(renderer_cfg=preset.renderer)
            cameras[cam.name] = camera

    def advance():
        for asset, fields in moving:
            for name in fields:
                proxy = vars(asset.data)[name]         # not through the journalled read
                proxy.torch += steps[id(proxy)]

    for label, asset in [("robot", robot), *objects.items(), *sensors.items(),
                         *((f"camera_{name}", camera) for name, camera in cameras.items())]:
        _tensors(asset).journal_into(journal, label)
    moving = [(robot, MOVING["robot"]), *((asset, MOVING["object"]) for asset in objects.values())]
    steps = {id(vars(asset.data)[name]): _float32(rng.normal(0, 1e-4, vars(asset.data)[name].torch.shape))
             for asset, fields in moving for name in fields}

    sim = FakeSim(journal, preset.physics_dt, advance)
    scene = FakeScene(journal, _wrap(_float32(origins)), list(objects))
    if preset.physics_family == "newton":
        NewtonManager.state = SimpleNamespace(**{name: WarpArray(journal, f"state.{name}", rng.normal(0, 1, (n, 4)))
                                                 for name in ("joint_q", "joint_qd", "body_q", "body_qd")})
    adjacent = {frozenset(pair) for pair in zip(body_names, body_names[1:])}
    return SceneHandles(
        scene=scene, sim=sim, preset=preset, plan=plan, layout=layout, definition=definition, robot=robot,
        objects=objects, env_objects=env_objects, cameras=cameras, camera_specs={c.name: c for c in specs[0].cameras},
        sensors=sensors, contacts=contacts, env_origins=scene.env_origins,
        arm_joint_ids=[robot.joint_names.index(name) for name in definition.arm_joints],
        gripper_joint_id=robot.joint_names.index(definition.gripper_joint),
        finger_link_ids=[body_names.index(name) for name in definition.finger_links],
        ee_body_id=body_names.index(definition.ee_link), root_body_id=body_names.index(definition.base_link),
        robot_body_names=body_names, adjacent_link_pairs=adjacent, self_filter_names=list(body_names),
        decimation=preset.decimation, dt=preset.physics_dt, device=DEVICE, num_envs=n,
        instance_env_ids=instance_env_ids)


def plan_of(task, control, run_ids=(0, 1), perturbation="Default", seed=0):
    "The DROID twin plan ``realm.run.eval`` would build for ``task`` (the twin suite) with ``control``."
    from realm.config.shared import DROID_SUITE
    from realm.environments.planner import build_plan

    return build_plan(f"{DROID_SUITE}/{task}/default.yaml", perturbation, len(run_ids), np.random.default_rng(seed),
                      run_ids=list(run_ids), control=control, seed=seed)


def open_env(monkeypatch, module, journal, plan, family, cameras=True, seed=0):
    """DROID's env of ``plan`` through its own constructor on ``family``'s preset; the build is
    :func:`fake_scene`, the timers record their scopes, the IK worker is :class:`IKWorker`. Returns the env."""
    from realm.common.performance import Timings
    from realm.sim.presets import resolve_preset
    from realm.sim.render_products import PINNED_VERSIONS

    ik_worker = sys.modules["realm.robots.ik_worker"]
    monkeypatch.setattr(IKWorker, "journal", journal)
    monkeypatch.setattr(ik_worker, "IKWorker", IKWorker)
    monkeypatch.setattr(ik_worker, "default_shards", lambda num_envs: 1)
    monkeypatch.setattr(module, "installed_versions", lambda: dict(PINNED_VERSIONS))   # the container's renderer
    setup = SimpleNamespace(render=cameras, multi_view=False, depth=False, segmentation=False)
    monkeypatch.setattr(module, "build_scene",
                        lambda plan, preset, camera_setup, device, full_res=False:
                        fake_scene(journal, plan, preset, camera_setup, seed))
    return module.droid_env(plan, resolve_preset(family), setup if cameras else None, device=DEVICE,
                            timings=Timings(ranges=Ranges(journal)))
