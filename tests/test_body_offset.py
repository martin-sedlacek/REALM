"""DROID objects whose rigid body is not at the asset root: spawned and read back at the plan's pose.

SimReady packages author their body at ``Geometry/<package>_obj_NN``, often away from the root frame
(dishware_mug_a01 +3.7 cm in z, cleaning_towel_a01 +24 cm, food_egg_chicken_a01 turned 90 deg). Isaac
Lab's ``RigidObject`` view is that body, so its root pose is the BODY's pose: written as the prim pose it
moves the asset by the offset, and read as the prim pose it reports the asset off by it. Host-only; the
pxr measurement is in test_body_offset_usd.py.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm.environments.object_snapshot import ObjectStateReader
from realm.environments.spec import ObjectSpec
from realm.sim.frames import prim_origin, view_root_pose
from realm.sim.scene_handles import ObjectHandle

MUG_BODY = ((0.0, 0.0, 0.03704), (0.0, 0.0, 0.0, 1.0))
EGG_BODY = ((0.0, 0.0, 0.0317), tuple(Rotation.from_euler("x", 90, degrees=True).as_quat()))


def _spec(position=(0.5, 0.05, 0.80), yaw=30.0, scale=1.0):
    extent = [0.1144, 0.0902, 0.08]
    return ObjectSpec(name="mug", role="main", kind="simready", asset="dishware_mug_a01",
                      position=list(position), orientation=list(Rotation.from_euler("z", yaw, degrees=True).as_quat()),
                      native_extent=extent, bounding_box=[scale * e for e in extent],
                      native_origin_offset=[0.0121, 0.0, 0.0423])


def _compose(pos, quat, offset, scale):
    """World pose of a child at ``offset`` (asset frame, scale 1) below a prim at (pos, quat)."""
    t, q = offset
    r = Rotation.from_quat(quat)
    return np.asarray(pos) + r.apply(np.asarray(scale) * np.asarray(t)), (r * Rotation.from_quat(q)).as_quat()


def _mesh_centre(spec, body_pos, body_quat, body_offset):
    """Where the asset's AABB centre physically is when its body is at (body_pos, body_quat)."""
    t, q = body_offset
    r_prim = Rotation.from_quat(body_quat) * Rotation.from_quat(q).inv()
    prim_pos = np.asarray(body_pos) - r_prim.apply(np.asarray(spec.scale) * np.asarray(t))
    return prim_pos + r_prim.apply(np.asarray(spec.scale) * np.asarray(spec.native_origin_offset))


def _read(spec, handle, body_pos, body_quat):
    reader = ObjectStateReader([{spec.name: handle}])
    pose = {handle.key: (np.asarray([body_pos], float), np.asarray([body_quat], float))}
    return reader.read(pose, {}, np.zeros((1, 3)))[0][spec.name]


def _handle(spec, body_offset):
    return ObjectHandle(name=spec.name, key="mug", spec=spec, asset=object(), inst=0,
                        origin_offset=spec.native_origin_offset, root_link_offset=body_offset)


def test_written_body_pose_puts_the_asset_where_the_plan_says():
    for body in (MUG_BODY, EGG_BODY):
        for scale in (1.0, 1.3):
            spec = _spec(scale=scale)
            pos, quat = view_root_pose(spec, spec.native_origin_offset, body)
            assert np.allclose(_mesh_centre(spec, pos, quat, body), spec.position, atol=1e-9)
            want_pos, want_quat = _compose(prim_origin(spec, spec.native_origin_offset), spec.orientation, body,
                                           spec.scale)
            assert np.allclose(pos, want_pos) and np.allclose(quat, want_quat)


def test_zero_offset_writes_the_prim_pose_unchanged():
    spec = _spec()
    pos, quat = view_root_pose(spec, spec.native_origin_offset, None)
    assert np.array_equal(pos, prim_origin(spec, spec.native_origin_offset))
    assert list(quat) == spec.orientation


def test_reader_reports_the_asset_pose_of_an_offset_body():
    for body in (MUG_BODY, EGG_BODY):
        spec = _spec(scale=1.3)
        body_pos, body_quat = _compose(prim_origin(spec, spec.native_origin_offset), spec.orientation, body,
                                       spec.scale)
        state = _read(spec, _handle(spec, body), body_pos, body_quat)
        assert np.allclose(state.position, spec.position, atol=1e-9), (body, state.position)
        assert np.allclose(Rotation.from_quat(state.orientation).as_matrix(),
                           Rotation.from_quat(spec.orientation).as_matrix(), atol=1e-9)
        assert np.isclose(state.aabb_min[2], spec.bottom, atol=1e-9)


def test_reader_keeps_bodies_at_the_prim_bit_identical():
    spec = _spec()
    body_pos = prim_origin(spec, spec.native_origin_offset)
    state = _read(spec, _handle(spec, None), body_pos, spec.orientation)
    want = body_pos + Rotation.from_quat(spec.orientation).apply(np.asarray(spec.native_origin_offset))
    assert np.array_equal(state.position, want)


def test_body_at_prim_for_slots_merged_assemblies_and_primitives():
    from realm.assets.catalog import Catalog
    from realm.environments.planner import build_plan
    from realm.sim.layout import body_at_prim, build_layout, merge_view_variants

    from tests._paths import droid_task_cfg

    plan = build_plan(droid_task_cfg("rotate_mug"), "VSB-NOBJ", 8, np.random.default_rng(1237),   # env 5 draws the bulb
                      run_ids=list(range(8)), catalog=Catalog.load(), robot="DROID", control="joint", seed=1237)
    bodies = {"consumable_lightBulb_h7_a01": 2}
    count = lambda spec: 1 if spec.kind == "primitive" else bodies.get(spec.asset, 1)   # noqa: E731
    newton = merge_view_variants(build_layout(plan))
    physx = build_layout(plan)
    slot_protos = [p for p in newton.objects if p.key in newton.slot_of]
    assert slot_protos and all(body_at_prim(newton, p, count) for p in slot_protos)
    for proto in physx.objects:     # PhysX: no slots; a package in every env keeps its own body ...
        spec = proto.spec
        variant = len(proto.env_ids) < physx.num_envs and not spec.fixed_base and not spec.is_articulated
        want = spec.kind == "primitive" or variant or (count(spec) > 1 and not spec.fixed_base and not spec.is_articulated)
        assert body_at_prim(physx, proto, count) == want, proto.key   # ... per-env variants and the welded bulb do not
    assert any(p.spec.asset == "consumable_lightBulb_h7_a01" and body_at_prim(physx, p, count) for p in physx.objects)
    assert any(len(p.env_ids) == physx.num_envs and not body_at_prim(physx, p, count) for p in physx.objects)
