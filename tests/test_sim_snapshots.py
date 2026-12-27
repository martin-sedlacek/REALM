"""CPU tensor checks of packed object reads and vectorized bounds, without importing Isaac."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from realm.sim.arrays import N, snapshot_tensors


def test_numpy_snapshots_copy_cpu_buffers_and_retain_transferred_storage():
    source = torch.arange(6, dtype=torch.float32)
    cpu = N(source)

    class DeviceTensor:
        device = SimpleNamespace(type="cuda")

        def detach(self):
            return self

        def cpu(self):
            return source.clone()

    transferred = N(DeviceTensor())
    assert cpu.base is None and isinstance(transferred.base, torch.Tensor)
    source += 1
    np.testing.assert_array_equal(cpu, np.arange(6))
    np.testing.assert_array_equal(transferred, np.arange(6))


def test_packed_snapshot_handles_heterogeneous_groups_with_one_transfer(monkeypatch):
    fields = {"robot": torch.arange(24, dtype=torch.float32).reshape(3, 2, 4),
              ("pose", "variant0"): torch.arange(7, dtype=torch.float32).reshape(1, 7),
              ("pose", "variant1"): torch.arange(14, dtype=torch.float32).reshape(2, 7)}
    calls, cpu = [], torch.Tensor.cpu

    def transfer(tensor, *args, **kwargs):
        calls.append(tensor.numel())
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", transfer)
    result = snapshot_tensors(fields, dtype=np.float64)
    assert calls == [45]
    for key, tensor in fields.items():
        np.testing.assert_array_equal(result[key], tensor.numpy())
        assert result[key].shape == tuple(tensor.shape) and result[key].dtype == np.float64
        tensor += 1
        np.testing.assert_array_equal(result[key], tensor.numpy()-1)


def test_droid_packed_snapshot_preserves_values_and_skips_fixed_root_reads():
    from realm.environments.env import DroidReader
    from realm.environments.spec import ObjectSpec

    env = DroidReader.__new__(DroidReader)
    from realm.environments.object_snapshot import ObjectStateReader
    from realm.environments.scoring import droid_scorer
    from realm.common.performance import Timings

    env.timings = Timings()
    env.num_envs = 2
    env._origins = np.array([[0,0,0], [4,4,0]], float)
    env.definition = SimpleNamespace(ee_quat=lambda q: np.asarray(q, float),  # identity EE offset
                                     finger_points=lambda p, q: np.asarray(p, float))  # zero finger offsets
    rng = np.random.default_rng(31)
    pos, quat, joints = (torch.tensor(rng.normal(size=shape), dtype=torch.float32)
                         for shape in ((2,4,3), (2,4,4), (2,8)))
    data = SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=pos),
                           body_link_quat_w=SimpleNamespace(torch=quat),
                           joint_pos=SimpleNamespace(torch=joints), joint_vel=SimpleNamespace(torch=joints * 0))
    fixed = ObjectSpec(name="desk", role="immutable", kind="primitive", fixed_base=True,
                       position=[0,0,.7], bounding_box=[1,1,.04], primitive=dict(shape="cube"))
    env.handles = SimpleNamespace(
        contacts=SimpleNamespace(main_name="main", target_name=None),
        robot=SimpleNamespace(data=data), objects=dict(desk=SimpleNamespace(data=SimpleNamespace())),
        layout=SimpleNamespace(prototype=lambda _: SimpleNamespace(spec=fixed)),
        env_objects=[dict(desk=SimpleNamespace(spec=fixed, has_view=True, origin_offset=[0,0,0],
                                             articulated=False, joint_limits=None)) for _ in range(2)],
        finger_link_ids=[1,2], ee_body_id=3, gripper_joint_id=7, arm_joint_ids=list(range(7)))
    env._contact_tensors = lambda: (np.zeros((2,2)), np.zeros(2), None, np.zeros(2,bool), np.zeros(2,bool))
    env._object_reader = ObjectStateReader(env.handles.env_objects)
    env._main_names, env._target_names, env._target_rows = ["desk"] * 2, [None] * 2, None
    env._main_sensed, env._main_on_target, env._all_sensed = np.ones(2, bool), np.zeros(2, bool), True
    env._contact_keys = ["main"] * 2
    env.scorer = droid_scorer(["pick"] * 2, {"pick": ["REACH"]}, [False] * 2)
    env._park_rows = {}                                               # what DroidWaveLogic._bind sets
    env._read_states()
    np.testing.assert_array_equal(env._robot_snapshot[0], pos.numpy().astype(float))
    np.testing.assert_array_equal(env._robot_snapshot[1], quat.numpy().astype(float))
    np.testing.assert_array_equal(env.states[1].joint_pos, joints.numpy()[1,:7])
    np.testing.assert_array_equal(env.states[1].ee_position, pos.numpy()[1,3]-env._origins[1])
    np.testing.assert_array_equal(env.states[0].objects["desk"].position, fixed.position)
    saved = env._robot_snapshot[0].copy()
    pos += 1
    np.testing.assert_array_equal(env._robot_snapshot[0], saved)


def test_droid_close_releases_compiled_object_handles_before_context_teardown(monkeypatch):
    import weakref

    import realm.environments.env as module
    from realm.environments.object_snapshot import ObjectStateReader

    env = module.Env.__new__(module.Env)
    env.handles, env.drive = SimpleNamespace(sim="sim"), SimpleNamespace(close=lambda: None)
    env.reader = module.DroidReader.__new__(module.DroidReader)
    env.reader._object_reader = ObjectStateReader([{}])
    reader = weakref.ref(env.reader._object_reader)

    closed = []

    def close_scene(handles):
        assert reader() is None
        closed.append(handles)

    monkeypatch.setattr(module, "close_scene", close_scene)
    env.close()
    assert env.handles is None and len(closed) == 1
    env.close()
    assert len(closed) == 1
