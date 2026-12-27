"""Batched host geometry preserves the previous DROID snapshot, frames and storage ownership."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments.object_snapshot import ObjectStateReader
from realm.environments.spec import ObjectSpec
from realm.sim.frames import aabb_bounds, aabb_centre, articulation_prim_pose, prim_origin


def scalar_states(handles, origins, poses, joints):
    result = []
    for i, objects in enumerate(handles):
        values = {}
        for name, h in objects.items():
            spec = h.spec
            if h.has_view and not spec.fixed_base:
                p, q = poses[h.key]
                p, q = p[h.inst] - origins[i], q[h.inst]
                if h.root_link_offset is not None:   # the view's body (root link / rigid body) is off the prim
                    p, q = articulation_prim_pose(spec, p, q, h.root_link_offset)
            else:
                p, q = prim_origin(spec, h.origin_offset), np.asarray(spec.orientation, float)
            centre = aabb_centre(spec, p, q, h.origin_offset)
            lo, hi = aabb_bounds(centre, spec.extent, q)
            joint = float(joints[h.key][h.inst, h.joint_id]) if h.articulated else None
            values[name] = (centre, q, lo, hi, joint)
        result.append(values)
    return result


@pytest.mark.parametrize("count", [1, 7, 23])
@pytest.mark.parametrize("root_offset", [False, True])
def test_compiled_object_geometry_is_identical_to_scalar_and_owns_each_frame(count, root_offset):
    rng = np.random.default_rng(23)
    origins = rng.normal(size=(count, 3))
    poses, joints, handles = {}, {}, [{} for _ in range(count)]
    for k, name in enumerate(("fixed", "rigid", "artic", "fixed_artic", "authored")):
        perm = rng.permutation(count)
        positions = rng.normal(size=(count, 3))
        quats = Rotation.random(count, random_state=rng).as_quat()
        poses[name] = positions, quats
        joints[name] = rng.normal(size=(count, 2))
        for i in range(count):
            spec = ObjectSpec(name=name, role="distractor", kind="primitive",
                              position=rng.normal(size=3).tolist(),
                              orientation=Rotation.random(random_state=rng).as_quat().tolist(),
                              bounding_box=[.1, .2, .3], native_extent=[.1/.8, .2/1.1, .3/1.2],
                              primitive={"shape": "cube"},
                              native_origin_offset=[.01, -.02, .04] if k % 2 else None,
                              fixed_base=name in ("fixed", "fixed_artic"))
            handles[i][name] = SimpleNamespace(
                spec=spec, key=name, inst=int(perm[i]), has_view=name != "authored",
                articulated="artic" in name, joint_id=1, joint_limits=(-1., 1.),
                origin_offset=[.02, -.01, .03] if k % 3 == 0 else None,
                root_link_offset=([.1, .2, .3], Rotation.from_euler("x", .3).as_quat())
                if root_offset else None)
    expected = scalar_states(handles, origins, poses, joints)
    reader = ObjectStateReader(handles)
    actual = reader.read(poses, joints, origins)
    for env, reference in zip(actual, expected):
        for name, state in env.items():
            for field, wanted in zip(("position", "orientation", "aabb_min", "aabb_max", "joint_pos"), reference[name]):
                np.testing.assert_array_equal(getattr(state, field), wanted, err_msg=f"{name}.{field}")
    saved = actual[0]["rigid"].position.copy()
    poses["rigid"][0][:] += 2
    actual[0]["fixed"].position[:] = 100
    fresh = reader.read(poses, joints, origins)
    np.testing.assert_array_equal(actual[0]["rigid"].position, saved)
    np.testing.assert_array_equal(fresh[0]["fixed"].position, expected[0]["fixed"][0])
    assert not np.shares_memory(fresh[0]["rigid"].position, actual[0]["rigid"].position)
    for step in range(5):
        poses["rigid"][0][:] += .1
        if step % 2:
            poses["rigid"][1][0] = Rotation.random(random_state=rng).as_quat()
            poses["artic"][1][-1] = Rotation.random(random_state=rng).as_quat()
        reference = scalar_states(handles, origins, poses, joints)
        current = reader.read(poses, joints, origins)
        for env, wanted in zip(current, reference):
            for name, state in env.items():
                for field, value in zip(("position", "orientation", "aabb_min", "aabb_max", "joint_pos"), wanted[name]):
                    np.testing.assert_array_equal(getattr(state, field), value, err_msg=f"{step}: {name}.{field}")
    handles[0]["fixed"].spec.position[0] += 1
    rebound = ObjectStateReader(handles).read(poses, joints, origins)
    np.testing.assert_allclose(rebound[0]["fixed"].position, fresh[0]["fixed"].position + [1, 0, 0])


def test_empty_object_slots_keep_their_place():
    assert ObjectStateReader([{}, {}]).read({}, {}, np.zeros((2, 3))) == [{}, {}]


def test_geometry_reuse_is_exact_and_recomputes_only_changed_quaternions(monkeypatch):
    import realm.environments.object_snapshot as module

    handles = []
    for i in range(2):
        spec = ObjectSpec(name="object", kind="primitive", role="main", position=[0, 0, 0],
                          primitive=dict(shape="cube"), bounding_box=[.1, .2, .3],
                          native_origin_offset=[.01, .02, .03])
        handles.append({"object": SimpleNamespace(spec=spec, key="object", inst=i, has_view=True,
                         articulated=False, root_link_offset=None, origin_offset=None, joint_limits=None)})
    reader = ObjectStateReader(handles)
    calls = []

    def from_quat(quats):
        calls.append(len(quats))
        return Rotation.from_quat(quats)

    monkeypatch.setattr(module, "Rotation", SimpleNamespace(from_quat=from_quat))
    pos, quat = np.zeros((2, 3)), np.tile([0., 0., 0., 1.], (2, 1))
    poses, origins = {"object": (pos, quat)}, np.zeros((2, 3))
    first = reader.read(poses, {}, origins)
    pos[:] += 1
    second = reader.read(poses, {}, origins)
    assert calls == [2]
    np.testing.assert_array_equal(second[0]["object"].position, first[0]["object"].position + 1)
    quat[0, 0] = np.nextafter(0., 1.)
    reader.read(poses, {}, origins)
    assert calls == [2, 1]
    quat[1, 0] = -0.0
    reader.read(poses, {}, origins)
    assert calls == [2, 1, 1]


def test_asset_gathers_preserve_unequal_clone_groups_and_empty_slots():
    origins = np.arange(12, dtype=float).reshape(4, 3)
    poses = {"variant_a": (np.array([[7., 8, 9], [1., 2, 3]]), np.tile([0., 0, 0, 1], (2, 1))),
             "variant_b": (np.array([[4., 5, 6]]), np.array([[0., 0, 0, 1]]))}
    handles = [{}, {}, {}, {}]
    for env_id, key, inst in ((0, "variant_a", 1), (1, "variant_b", 0), (2, "variant_a", 0)):
        spec = ObjectSpec(name="main", kind="primitive", role="main", position=[0, 0, 0],
                          primitive=dict(shape="cube"), bounding_box=[.1, .2, .3])
        handles[env_id]["main"] = SimpleNamespace(spec=spec, key=key, inst=inst, has_view=True,
            articulated=False, root_link_offset=None, origin_offset=None, joint_limits=None)
    reader = ObjectStateReader(handles)
    actual = reader.read(poses, {}, origins)
    expected = scalar_states(handles, origins, poses, {})
    assert len(actual) == 4 and actual[3] == {}
    for env_id in (0, 1, 2):
        np.testing.assert_array_equal(actual[env_id]["main"].position, expected[env_id]["main"][0])
        np.testing.assert_array_equal(actual[env_id]["main"].aabb_min, expected[env_id]["main"][2])
