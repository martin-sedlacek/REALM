"""Shared-engine physics / renderer selection and Newton contact-partner ordering (host only)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.sim.shared_backend import DEFAULT, PHYSX_RTX, Backend, refuse_unsupported, resolve, resolve_from_args


def test_no_flags_run_the_default_preset_physx_with_kit_rtx():
    from realm.sim.presets import DEFAULT_PRESET

    assert DEFAULT_PRESET == "physx"                         # one default for both engines (2026-11-11)
    assert resolve() == DEFAULT == resolve(DEFAULT_PRESET) == PHYSX_RTX == Backend("isaacsim_physx", "isaacsim_rtx")
    assert PHYSX_RTX.is_historical and PHYSX_RTX.journal() == DEFAULT.journal() == {}
    # Newton stays selectable and journals itself exactly as when it was the default.
    assert resolve("newton") == Backend("newton_mjwarp", "ovrtx")
    assert resolve("newton").journal() == dict(physics="newton_mjwarp", renderer="ovrtx")
    assert resolve_from_args(dict(sim_preset=None, physics=None, renderer=None)) == DEFAULT
    # --physics physx (the Isaac Lab auto selector) still means Isaac Sim PhysX here.
    assert resolve(physics="physx") == PHYSX_RTX
    assert resolve("newton", physics="isaacsim_physx") == PHYSX_RTX  # PhysX falls back to Kit RTX
    assert resolve(physics="isaacsim_physx", deterministic=True).journal() == {}


def test_presets_take_backend_and_renderer_only():
    assert resolve("newton") == Backend("newton_mjwarp", "ovrtx")
    assert resolve("physx") == PHYSX_RTX
    assert resolve("smoke") == Backend("newton_mjwarp", "newton_warp")
    assert resolve(physics="newton_mjwarp") == Backend("newton_mjwarp", "ovrtx")  # Newton renders with OVRTX
    assert resolve("physx", physics="newton") == Backend("newton_mjwarp", "ovrtx")
    assert resolve("smoke", physics="newton_mjwarp") == Backend("newton_mjwarp", "newton_warp")
    assert resolve(physics="newton_mjwarp", renderer="isaacsim_rtx").needs_kit
    assert resolve("newton", renderer="isaacsim_rtx").needs_kit
    assert not resolve("newton").needs_kit
    assert resolve("newton").journal() == dict(physics="newton_mjwarp", renderer="ovrtx")


@pytest.mark.parametrize("kwargs", [dict(physics="ovphysx"), dict(physics="newton_vbd"),
                                    dict(physics="physx", renderer="ovrtx"), dict(sim_preset="mujoco")])
def test_unsupported_selections_refuse(kwargs):
    with pytest.raises(ValueError):
        resolve(**kwargs)


def test_physx_only_features_refuse_on_newton():
    refuse_unsupported(PHYSX_RTX, liquid=True)
    with pytest.raises(ValueError):
        refuse_unsupported(resolve(physics="newton_mjwarp"), liquid=True)


def test_foam_ball_pours_are_rigid_and_only_pbd_liquid_refuses(monkeypatch):
    pytest.importorskip("torch")
    from realm.environments.task_specs import load_spec
    from realm.sim import shared_physics as physics

    for task in ("DROID10/pour_from_bottle__g1_yellow", "DROID10/pour_from_bottle__g1_garden",
                 "G1_ST/pour_into_goblet", "G1_ST/pour_pills_into_box"):
        spec = load_spec(task)
        assert int(spec["rubric"]["n_foam_balls"]) > 0
        assert not physics.uses_liquid(spec, None), task
    monkeypatch.setattr(physics, "fluid_vessel", lambda spec, knobs: {"r_in": 0.02})
    assert physics.uses_liquid(dict(task_type="pour_proxy", rubric={}), None)


def test_newton_partner_columns_follow_the_configured_filters():
    torch = pytest.importorskip("torch")
    from realm.sim.link_contacts import reorder_partners
    from realm.sim.contact_topology import partner_order

    filters = ["{ENV_REGEX_NS}/obj_apple", "{ENV_REGEX_NS}/obj_box/base/lid", "{ENV_REGEX_NS}/BimanTable"]
    sensor = SimpleNamespace(filter_object_names=["lid", "obj_apple"])
    order = partner_order(sensor, filters)
    assert order == [1, 0, -1]
    matrix = torch.arange(2 * 3, dtype=torch.float32).reshape(1, 1, 2, 3)
    out = reorder_partners(matrix, order).numpy()
    np.testing.assert_array_equal(out[0, 0, 0], matrix[0, 0, 1].numpy())
    np.testing.assert_array_equal(out[0, 0, 1], matrix[0, 0, 0].numpy())
    np.testing.assert_array_equal(out[0, 0, 2], np.zeros(3))
    with pytest.raises(RuntimeError):
        partner_order(SimpleNamespace(filter_object_names=["stranger"]), filters)


def test_compiled_contact_order_reuses_indices_and_handles_identity_and_no_partners(monkeypatch):
    torch = pytest.importorskip("torch")
    from realm.sim.link_contacts import PartnerOrder

    matrix = torch.arange(24, dtype=torch.float32).reshape(2, 1, 4, 3)
    identity = PartnerOrder(range(4), "cpu")
    assert identity(matrix) is matrix
    order = PartnerOrder([3, -1, 0, 3], "cpu")
    index = order.index

    def allocate_indices(*args, **kwargs):
        raise AssertionError("contact reads must reuse scene-owned device indices")

    monkeypatch.setattr(torch, "tensor", allocate_indices)
    for shift in (0, 10):
        result = order(matrix + shift)
        assert order.index is index
        torch.testing.assert_close(result[..., 0, :], (matrix + shift)[..., 3, :])
        torch.testing.assert_close(result[..., 1, :], torch.zeros_like(result[..., 1, :]))
        torch.testing.assert_close(result[..., 2, :], (matrix + shift)[..., 0, :])
    empty = matrix[..., :0, :]
    assert order(empty).shape == (2, 1, 4, 3)
    assert not order(empty).any()


def _stage():
    usd = pytest.importorskip("pxr.Usd")
    return usd, usd.Stage.CreateInMemory()


def test_newton_collision_xforms_move_onto_their_shapes():
    _, stage = _stage()
    from pxr import UsdGeom, UsdPhysics

    from realm.sim.shared_backend import newton_collision_collections

    holder = UsdGeom.Xform.Define(stage, "/robot/hand/collisions").GetPrim()
    UsdPhysics.CollisionAPI.Apply(holder)
    UsdPhysics.MeshCollisionAPI.Apply(holder).CreateApproximationAttr("convexHull")
    mesh = UsdGeom.Mesh.Define(stage, "/robot/hand/collisions/part/mesh").GetPrim()
    sphere = UsdGeom.Sphere.Define(stage, "/robot/hand/collisions/ball").GetPrim()
    own = UsdGeom.Xform.Define(stage, "/robot/arm/collisions").GetPrim()  # a G1D-style holder
    UsdPhysics.CollisionAPI.Apply(own)
    cylinder = UsdGeom.Cylinder.Define(stage, "/robot/arm/collisions/cylinder").GetPrim()
    UsdPhysics.CollisionAPI.Apply(cylinder)

    assert newton_collision_collections(stage, ["/robot"]) == 2
    assert mesh.HasAPI(UsdPhysics.CollisionAPI) and sphere.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == "convexHull"
    assert not sphere.HasAPI(UsdPhysics.MeshCollisionAPI)
    assert not holder.HasAPI(UsdPhysics.CollisionAPI)
    assert own.HasAPI(UsdPhysics.CollisionAPI)  # its shape already collides: left alone


def test_newton_prop_edits():
    pytest.importorskip("isaaclab")                       # spawn_normalize imports Isaac Lab's clone utils
    _, stage = _stage()
    from pxr import UsdGeom, UsdPhysics

    from realm.sim.colliders import newton_full_hulls
    from realm.sim.spawn_normalize import newton_lock_zero_range_joints, select_simready_variants

    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    src = UsdGeom.Xform.Define(stage, "/obj/src").GetPrim()
    for name in ("PhysX", "Newton", "MuJoCo"):
        sets = src.GetVariantSets().AddVariantSet(name)
        for choice in ("Disabled", "Enabled"):
            sets.AddVariant(choice)
        sets.SetVariantSelection("Enabled" if name == "PhysX" else "Disabled")
    mesh = UsdGeom.Mesh.Define(stage, "/obj/hull")
    mesh.CreatePointsAttr([(0, 0, 0)] * 300)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/obj/hinge")
    hinge.CreateLowerLimitAttr(-90.0), hinge.CreateUpperLimitAttr(0.0)
    lock = UsdPhysics.RevoluteJoint.Define(stage, "/obj/lock")
    lock.CreateLowerLimitAttr(0.0), lock.CreateUpperLimitAttr(0.0)

    assert select_simready_variants(root, "newton") == ["/obj/src"]
    selection = src.GetVariantSets().GetAllVariantSelections()
    assert selection == {"PhysX": "Disabled", "Newton": "Enabled", "MuJoCo": "Disabled"}
    assert newton_full_hulls(root) == 1
    assert mesh.GetPrim().GetAttribute("newton:maxHullVertices").Get() == 300
    assert newton_lock_zero_range_joints(root) == ["lock"]
    assert stage.GetPrimAtPath("/obj/lock").IsA(UsdPhysics.FixedJoint)
    assert stage.GetPrimAtPath("/obj/hinge").IsA(UsdPhysics.RevoluteJoint)


def test_visual_only_import_exclusions_stay_within_the_clone_source(monkeypatch):
    """Room exclusions must preserve caller filters and never exclude another source's bodies."""
    import sys

    from realm.sim import shared_backend as backend

    calls = []

    class Builder:
        def add_usd(self, source, *args, **kwargs):
            calls.append((source, args, kwargs))
            return "built"

    monkeypatch.setitem(sys.modules, "newton", SimpleNamespace(ModelBuilder=Builder))
    monkeypatch.setattr(backend, "_NEWTON_VISUAL_ONLY", {
        "/World/envs/env_0/Room_office", "/World/envs/env_1/Room_hospital",
        "/World/envs/env_01/Room_warehouse",
    })
    backend.newton_import_filter()
    wrapped = Builder.add_usd
    backend.newton_import_filter()
    assert Builder.add_usd is wrapped

    supplied = ["/World/envs/env_0/IgnoreMe"]
    assert Builder().add_usd("stage", root_path="/World/envs/env_0", ignore_paths=supplied) == "built"
    assert calls[-1][2]["ignore_paths"] == [*supplied, "/World/envs/env_0/Room_office"]
    assert supplied == ["/World/envs/env_0/IgnoreMe"]
    Builder().add_usd("other-stage", root_path="/World/envs/env_2")
    assert calls[-1][2]["ignore_paths"] is None


def test_newton_collision_residual_detects_static_and_exempts_task_object_contacts():
    torch = pytest.importorskip("torch")
    from realm.sim.link_contacts import CollisionMonitor

    # robot, dynamic obstacle, intended task object; static table has no Newton column.
    pairs = torch.zeros((4, 1, 3, 3))
    pairs[0, 0, 2, 2] = 4.0  # intended manipulation only
    pairs[2, 0, 1, 0] = 3.0  # dynamic obstacle
    pairs[3, 0, 0, 1] = 2.0  # non-adjacent robot body
    net = pairs.sum(dim=2)
    net[1, 0, 2] = 5.0  # table contact missing from pair matrix
    scene = {"arm": SimpleNamespace(data=SimpleNamespace(
        normal_force_matrix_w=pairs, net_normal_forces_w=net))}
    monitor = CollisionMonitor(scene, ["arm"], [[True]], 1, environment_columns=1)
    self_contact, env_contact = monitor.flags()
    np.testing.assert_array_equal(self_contact, [False, False, False, True])
    np.testing.assert_array_equal(env_contact, [False, True, True, False])
    # the force behind the environment flag: the table's unexplained 5 N, the obstacle's 3 N
    *read_flags, env_force = monitor.read()
    np.testing.assert_array_equal(np.stack(read_flags), np.stack((self_contact, env_contact)))
    np.testing.assert_allclose(env_force, [0.0, 5.0, 3.0, 0.0])
    # Historical path uses only filtered obstacle columns, without consulting net forces.
    historical = CollisionMonitor(scene, ["arm"], [[True]], 1)
    scene["arm"].data.net_normal_forces_w = None
    _, historical_env = historical.flags()
    np.testing.assert_array_equal(historical_env, [True, False, True, False])


def test_newton_partner_order_matches_duplicate_body_names_by_path():
    from realm.sim.contact_topology import partner_order

    labels = ["/World/envs/env_0/Robot/base_link", "/World/envs/env_0/Robot/link_1",
              "/World/envs/env_0/cabinet/base_link", "/World/envs/env_0/cabinet/drawer_0"]
    columns = [2, 0, 3, 1]  # Newton's own counterpart order
    view = SimpleNamespace(counterpart_type="body", counterpart_indices=[columns])
    sensor = SimpleNamespace(filter_object_names=[labels[k].split("/")[-1] for k in columns],
                             contact_view=view, _get_model_labels=lambda kind: labels)
    filters = ["{ENV_REGEX_NS}/Robot/base_link", "{ENV_REGEX_NS}/Robot/link_1", "{ENV_REGEX_NS}/BimanTable",
               "/World/ground", "{ENV_REGEX_NS}/cabinet/base_link", "{ENV_REGEX_NS}/cabinet/drawer_0"]
    assert partner_order(sensor, filters) == [1, 3, -1, -1, 0, 2]
    # Isaac Lab may hand the sensor the substituted namespace; the match is the same.
    substituted = [f.replace("{ENV_REGEX_NS}", "/World/envs/env_.*") for f in filters]
    assert partner_order(sensor, substituted) == [1, 3, -1, -1, 0, 2]
    with pytest.raises(RuntimeError, match="not configured"):
        partner_order(sensor, filters[:4])
    # Without full labels the name fallback still refuses the ambiguity instead of guessing.
    bare = SimpleNamespace(filter_object_names=sensor.filter_object_names)
    with pytest.raises(RuntimeError, match="not unique"):
        partner_order(bare, filters)


def test_newton_mesh_contact_buffer_scales_with_the_wave(monkeypatch):
    # 128 G1_unitree worlds overflowed Newton's shared mesh-contact reducer at its 1M default
    # (2026-11-09: 37 of 128 worlds NaN from the first control step); DROID already scaled it.
    import realm.sim.presets as presets
    from realm.sim.shared_backend import physics_cfg

    seen = []
    monkeypatch.setattr(presets, "newton_mjwarp_cfg", lambda *a, **kw: seen.append(kw) or kw)
    physics_cfg(resolve("newton"), SimpleNamespace(), 16, physics_hz=120)
    physics_cfg(resolve("newton"), SimpleNamespace(), 128, physics_hz=120)
    assert seen[0]["max_triangle_pairs"] is None
    assert seen[1]["max_triangle_pairs"] == presets.newton_triangle_pairs(128) > presets.NEWTON_TRIANGLE_PAIRS_DEFAULT
