"""CPU tensor checks of packed object reads and vectorized bounds, without importing Isaac."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from realm.sim.object_poses import ObjectPoses  # noqa: E402
from realm.sim.scene_object import SceneObject  # noqa: E402
from realm.sim.arrays import N, snapshot_tensors  # noqa: E402
from tests.frozen_scalar_scoring import scalar_object_aabb  # noqa: E402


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


@pytest.mark.parametrize("channels", [1, 4])
def test_crop_before_transfer_preserves_calibrated_pixels_and_ownership(channels):
    from realm.robots.cameras import CalibratedCameras

    robot = CalibratedCameras()
    robot.camera_crops = {"head": (3, 5, 8, 10)}
    frame = torch.arange(2*20*24*channels, dtype=torch.int32).reshape(2,20,24,channels)
    expected = robot.crop("head", N(frame))[..., :3]
    actual = N(robot.crop("head", frame)[..., :3])
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, expected)
    frame += 1
    np.testing.assert_array_equal(actual, expected)


def test_pill_counts_pack_live_positions_without_changing_membership(monkeypatch):
    from realm.sim import arrays
    from realm.sim import solids
    from realm.sim.solids import SolidPour

    env = SimpleNamespace()
    positions = torch.arange(6*4*3, dtype=torch.float32).reshape(6,4,3) / 30
    env.scene = {f"pour_particle_{i}": SimpleNamespace(data=SimpleNamespace(root_pos_w=positions[i]))
                 for i in range(6)}
    boxes = {"target": np.tile([[0,0,0], [1,1,1]], (4,1,1)),
             "source": np.tile([[1,1,1], [2,2,2]], (4,1,1))}
    env.object_aabb = lambda name: boxes[name]
    expected = [np.all((positions.numpy().transpose(1,0,2) >= box[:, None, 0])
                       & (positions.numpy().transpose(1,0,2) <= box[:, None, 1]), axis=-1).sum(1)
                for box in boxes.values()]
    calls, snapshot = [], arrays.N
    monkeypatch.setattr(solids, "N", lambda tensor: calls.append(tuple(tensor.shape)) or snapshot(tensor))
    result = SolidPour(env, "source", "target", 6).counts()
    assert calls == [(4, 6, 3)]
    for actual, reference in zip(result, expected):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("env_i", [None, 2])
@pytest.mark.parametrize("height", ["table", "floor", "live"])
def test_object_placement_batches_selected_slots_and_avoids_unused_aabbs(env_i, height):
    env = ObjectPoses.__new__(ObjectPoses)
    env.num_envs, env._pose_cache, env._aabb_cache = 5, None, {}
    env.T_base_torso = np.eye(4)
    env.T_base_torso[2, 3] = .3
    env.floor_z, env.table_z_in_torso = 0., .4
    origins = torch.arange(15, dtype=torch.float32).reshape(5,3)
    writes, reads = [], []
    default = torch.tensor([[0,0,0,0,0,0,1]]*5, dtype=torch.float32)
    saved = default.clone()
    obj = SimpleNamespace(data=SimpleNamespace(default_root_pose=default),
                          write_root_pose_to_sim_index=lambda **kw: writes.append(kw),
                          write_root_velocity_to_sim_index=lambda **kw: None)
    scene = {"object": obj}
    class Scene(dict):
        env_origins = origins

    env.scene = Scene(scene)
    env.objects = {"object": SceneObject("object", dict(bounding_box=[.06,.08,.1]), "object", False, "usd",
                                         [.03,.04,.05], (.01,.02,.03))}
    env._nominal_quats = {}

    def current(name):
        reads.append(name)
        return np.c_[np.zeros((5,2)), np.arange(5)*.1+.5]

    env.object_pose_torso = current
    env.set_object_pose_torso("object", env_i, [.1, .2], z_floor=height == "floor", z_table=height == "table")
    ids = list(range(5)) if env_i is None else [env_i]
    assert writes[0]["env_ids"].tolist() == ids
    expected = []
    for i in ids:
        z = -.3+.05+.005 if height == "floor" else .4+.05+.003 if height == "table" else i*.1+.5
        expected.append(torch.tensor([.09,.18,z+.3-.03], dtype=torch.float32)+origins[i])
    torch.testing.assert_close(writes[0]["root_pose"][:, :3], torch.stack(expected), rtol=0, atol=0)
    np.testing.assert_array_equal(writes[0]["root_pose"][:, 3:], np.tile([0,0,0,1], (len(ids),1)))
    assert len(reads) == int(height == "live")
    env.set_object_pose_torso("object", env_i, [.1, .2], z_table=True)
    torch.testing.assert_close(default, saved)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_poses_and_batched_bounds_match_scalar_and_invalidate(dtype):
    env = ObjectPoses.__new__(ObjectPoses)
    env.num_envs = 23
    env.objects, env.scene = {}, {}
    env._pose_cache, env._aabb_cache, env._pts_cache = None, {}, {}
    env.pose_faults = np.zeros(env.num_envs, bool)   # ObjectPoses.__init__'s, which this stand-in skips
    rng = np.random.default_rng(118)
    for name, kind in (("rigid", "usd"), ("drawer", "articulation")):
        quat = rng.normal(size=(env.num_envs,4))
        quat /= np.linalg.norm(quat, axis=1)[:, None]
        pose = torch.tensor(np.c_[rng.normal(size=(env.num_envs,3)), quat], dtype=dtype)
        data = SimpleNamespace(root_pose_w=pose, root_pos_w=pose[:, :3], root_quat_w=pose[:, 3:])
        env.scene[name] = SimpleNamespace(data=data)
        env.objects[name] = SceneObject(name, {}, name, False, kind, [.1,.15,.05], (.03,-.01,.04),
                                        articulated=dict(root_quat=[.5,.5,.5,.5]))
    env._pts_cache["rigid"] = rng.normal(size=(400,3))*.05
    expected = {name: scalar_object_aabb(env, name) for name in env.objects}
    env.cache_object_poses()
    for name in env.objects:
        np.testing.assert_allclose(env.object_aabb(name), expected[name], atol=1e-12)
        assert env.object_aabb(name) is env._aabb_cache[name]
    env.scene["rigid"].data.root_pose_w[:, :3] += 1
    np.testing.assert_allclose(env.object_aabb("rigid"), expected["rigid"], atol=1e-12)
    env.invalidate()
    np.testing.assert_allclose(env.object_aabb("rigid"), expected["rigid"]+1, atol=1e-6)
    env.cache_object_poses()
    np.testing.assert_allclose(env.object_aabb("rigid"), expected["rigid"]+1, atol=1e-6)
    robot_joints = torch.arange(23*7, dtype=dtype).reshape(23,7)
    snapshot = env.cache_object_poses({("robot", "joints"): robot_joints})
    env.joint_snapshot = snapshot["robot", "joints"]
    robot_joints += 1
    np.testing.assert_array_equal(env.joint_snapshot, robot_joints.numpy()-1)
    env.invalidate()
    assert env.joint_snapshot is None


def test_droid_packed_snapshot_preserves_values_and_skips_fixed_root_reads():
    from realm.environments.env import DroidReader
    from realm.environments.spec import ObjectSpec

    env = DroidReader.__new__(DroidReader)
    from realm.environments.object_snapshot import ObjectStateReader
    from realm.environments.scoring import droid_scorer
    from realm.performance import Timings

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
    env.h = SimpleNamespace(
        contacts=SimpleNamespace(main_name="main", target_name=None),
        robot=SimpleNamespace(data=data), objects=dict(desk=SimpleNamespace(data=SimpleNamespace())),
        layout=SimpleNamespace(prototype=lambda _: SimpleNamespace(spec=fixed)),
        env_objects=[dict(desk=SimpleNamespace(spec=fixed, has_view=True, origin_offset=[0,0,0],
                                             articulated=False, joint_limits=None)) for _ in range(2)],
        finger_link_ids=[1,2], ee_body_id=3, gripper_joint_id=7, arm_joint_ids=list(range(7)))
    env._contact_tensors = lambda: (np.zeros((2,2)), np.zeros(2), None, np.zeros(2,bool), np.zeros(2,bool))
    env._object_reader = ObjectStateReader(env.h.env_objects)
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
    env.h, env.drive = SimpleNamespace(sim="sim"), SimpleNamespace(close=lambda: None)
    env.reader = module.DroidReader.__new__(module.DroidReader)
    env.reader._object_reader = ObjectStateReader([{}])
    reader = weakref.ref(env.reader._object_reader)

    closed = []

    def close_scene(h):
        assert reader() is None
        closed.append(h)

    monkeypatch.setattr(module, "close_scene", close_scene)
    env.close()
    assert env.h is None and len(closed) == 1
    env.close()
    assert len(closed) == 1
