"""B-HOBJ on the simulator (realm/sim/hidden_physics.py): recompute, then scale. The plan's mass factor
multiplies the mass the collider ladder left on the built body, exactly once however many resets follow;
the inertia follows the mass; the clip comes after the scale; both engines call the one implementation."""
from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.shared import MASS_CLIP_KG
from realm.sim.hidden_physics import JOINT_FACTORS, apply, capture, scaled_mass_properties

#: the shipped mug of the rotate_mug twin: authored 2.242 kg, 0.3654 kg after the ladder's mass rule
AUTHORED_KG, RULED_KG = 2.242, 0.3654
FACTORS = dict(mass_scale=2.59451, max_velocity_scale=0.8, max_effort_scale=1.3, stiffness_scale=0.5,
               damping_scale=2.0, friction_scale=1.7, mass_clip_kg=MASS_CLIP_KG)


def box(lo, hi):
    "Points and triangles of an axis-aligned box."
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return pts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


class FakeAsset:
    """An Isaac Lab asset as far as B-HOBJ sees it: ``data`` is the live simulator state, which the
    setters overwrite (so a scale computed from ``data`` would compound on the next reset)."""

    def __init__(self, masses, joints=0):
        mass = np.asarray(masses, np.float32)
        inertia = np.zeros(mass.shape + (9,), np.float32)
        inertia[..., [0, 4, 8]] = mass[..., None] * np.float32(1e-3)
        self.data = SimpleNamespace(body_mass=mass, body_inertia=inertia)
        for k, (attribute, _, _, _) in enumerate(JOINT_FACTORS):
            if joints:
                setattr(self.data, attribute, np.full((len(mass), joints), 10.0 + k, np.float32))
        self.writes = []

    def set_masses_index(self, *, masses, env_ids):
        self.data.body_mass[env_ids] = masses
        self.writes.append("mass")

    def set_inertias_index(self, *, inertias, env_ids):
        self.data.body_inertia[env_ids] = inertias
        self.writes.append("inertia")

    def __getattr__(self, name):
        for attribute, _, method, argument in JOINT_FACTORS:
            if name == f"write_joint_{method}_to_sim_index":
                def write(env_ids, joint_ids=None, **values):
                    target = getattr(self.data, attribute)
                    cols = list(range(target.shape[1])) if joint_ids is None else joint_ids
                    target[np.ix_(env_ids, cols)] = values[argument]
                    self.writes.append(attribute)
                return write
        raise AttributeError(name)


def test_scale_then_clip_and_the_inertia_follows_the_mass():
    base = np.array([[RULED_KG], [1.5], [AUTHORED_KG], [0.0]], np.float32)
    inertia = np.ones((4, 1, 9), np.float32)
    mass, scaled = scaled_mass_properties(base, inertia, [2.0, 2.0, 0.5, 2.0], [MASS_CLIP_KG] * 4)
    assert mass.ravel().tolist() == pytest.approx([2 * RULED_KG, MASS_CLIP_KG, AUTHORED_KG / 2, 0.0])
    # the ratio that survived the clip, not the plan's factor; a massless body stays finite
    assert scaled[:, 0, 0].tolist() == pytest.approx([2.0, MASS_CLIP_KG / 1.5, 0.5, 0.0])
    # an authored mass above the clip is clipped even by a factor that would leave it there (1.x)
    mass, scaled = scaled_mass_properties(base[2:3], inertia[2:3], [1.0], [MASS_CLIP_KG])
    assert float(mass[0, 0]) == pytest.approx(MASS_CLIP_KG)
    assert float(scaled[0, 0, 0]) == pytest.approx(MASS_CLIP_KG / AUTHORED_KG)


@pytest.mark.parametrize("built_kg", [RULED_KG, AUTHORED_KG], ids=["rules_auto", "rules_off"])
def test_factor_multiplies_the_built_mass_once_over_any_number_of_resets(built_kg):
    """The baseline is the built body: the ladder's recomputed mass under ``auto``, the authored one
    under ``off``. Three resets write the same absolute values."""
    scales = [2.59451, 0.59662, 2.06937, 0.51899]
    asset = FakeAsset([[built_kg]] * 4)
    built_inertia = asset.data.body_inertia.copy()
    baseline = capture(asset)
    want = np.minimum(built_kg * np.asarray(scales), MASS_CLIP_KG)
    for _ in range(3):
        apply(asset, baseline, range(4), [dict(FACTORS, mass_scale=s) for s in scales])
        assert asset.data.body_mass.ravel().tolist() == pytest.approx(want.tolist(), rel=1e-6)
        assert (asset.data.body_inertia / built_inertia.clip(min=1e-30))[:, 0, 0].tolist() == \
            pytest.approx((want / built_kg).tolist(), rel=1e-6)
    assert baseline["mass"].ravel().tolist() == pytest.approx([built_kg] * 4)      # a copy, never the live state
    assert asset.writes == ["mass", "inertia"] * 3                                 # a rigid body: no joint writes


def test_joint_factors_scale_the_named_joints_from_the_baseline():
    asset = FakeAsset([[0.25, 0.02]] * 2, joints=3)
    baseline = capture(asset, articulated=True)
    for _ in range(2):
        apply(asset, baseline, [1], [FACTORS], joint_ids=[2])
    for k, (attribute, factor, _, _) in enumerate(JOINT_FACTORS):
        values = getattr(asset.data, attribute)
        assert values[0].tolist() == [10.0 + k] * 3                               # the other instance: untouched
        assert values[1].tolist() == pytest.approx([10.0 + k, 10.0 + k, (10.0 + k) * FACTORS[factor]])
    np.testing.assert_allclose(asset.data.body_mass, [[0.25, 0.02], [0.25 * 2.59451, 0.02 * 2.59451]], rtol=1e-6)
    apply(asset, baseline, [0, 1], [FACTORS, FACTORS])                             # joint_ids None: every joint
    np.testing.assert_allclose(asset.data.joint_damping, [[11.0 * 2.0] * 3] * 2, rtol=1e-6)


def test_a_partial_override_writes_only_what_it_names():
    asset = FakeAsset([[1.0]] * 2, joints=1)
    baseline = capture(asset, articulated=True)
    apply(asset, baseline, [0, 1], [dict(damping_scale=3.0), {}], joint_ids=[0])
    assert asset.writes == ["joint_damping"]
    assert asset.data.joint_damping.ravel().tolist() == [33.0, 11.0]


def _droid_handles(asset, physics, articulated=False):
    from realm.sim.scene_handles import ObjectHandle

    handles = [{"mug": ObjectHandle(name="mug", key="Mug", spec=SimpleNamespace(physics=p), asset=asset, inst=i,
                                    articulated=articulated, joint_id=0 if articulated else None),
                "desk": ObjectHandle(name="desk", key="Desk", spec=SimpleNamespace(physics={}), asset=None, inst=-1)}
               for i, p in enumerate(physics)]
    return SimpleNamespace(env_objects=handles, physics_baseline={})


def test_droid_engine_captures_at_build_and_resets_do_not_compound(simulator):
    """scene_builder: ``capture_physics_baseline`` runs once at build; ``apply_physics_overrides`` (every
    reset) never reads the live state back, so neither masses nor joint properties compound."""
    from realm.sim.scene_builder import apply_physics_overrides, capture_physics_baseline

    asset = FakeAsset([[RULED_KG]] * 2, joints=2)
    h = _droid_handles(asset, [dict(FACTORS), dict(FACTORS, mass_scale=0.5)], articulated=True)
    h.physics_baseline = capture_physics_baseline(h)
    assert list(h.physics_baseline) == ["Mug"]
    for _ in range(3):
        apply_physics_overrides(h)
    assert asset.data.body_mass.ravel().tolist() == pytest.approx([RULED_KG * 2.59451, RULED_KG * 0.5], rel=1e-6)
    np.testing.assert_allclose(asset.data.joint_stiffness, [[10.0 * 0.5, 10.0]] * 2, rtol=1e-6)   # the task joint only
    assert asset.data.body_inertia[:, 0, 0].tolist() == pytest.approx([RULED_KG * 2.59451e-3, RULED_KG * 0.5e-3], rel=1e-5)

    default = _droid_handles(FakeAsset([[RULED_KG]]), [{}])
    assert capture_physics_baseline(default) == {}
    apply_physics_overrides(default)
    assert default.env_objects[0]["mug"].asset.writes == []                        # no B-HOBJ: nothing written


def test_shared_engine_calls_the_same_implementation():
    """The shared scene's ``PhysicsEdits`` (``capture`` once at build, ``apply_plan`` at every reset with the wave's
    ``SharedPlan``) scales from the built baseline through the same ``apply``: no compounding, per-episode factors,
    and nothing written for a plan that is not B-HOBJ."""
    pytest.importorskip("torch")
    from realm.sim.shared_physics import PhysicsEdits
    from realm.sim.scene_object import SceneObject

    asset = FakeAsset([[RULED_KG]] * 2)
    wave = SimpleNamespace(spec=dict(objects=[dict(name="mug", role="main")]), knobs=None, robot=None, backend=None,
                           num_envs=2, T_base_torso=None, table_z_in_torso=None)
    objects = dict(mug=SceneObject("mug", {}, "obj_mug", False, "rigid", [0.05] * 3, (0, 0, 0)))
    edits = PhysicsEdits({"obj_mug": asset}, objects, SimpleNamespace(origins=None), wave)
    edits.capture()
    plan = SimpleNamespace(perturbation="B-HOBJ", episodes=[SimpleNamespace(extra=dict(physics=dict(FACTORS))),
                                                            SimpleNamespace(extra=dict(physics=dict(FACTORS,
                                                                                                    mass_scale=4.0)))])
    for _ in range(2):
        edits.apply_plan(plan)
    assert asset.data.body_mass.ravel().tolist() == pytest.approx([RULED_KG * 2.59451, 4 * RULED_KG], rel=1e-6)
    plan.perturbation = "Default"
    asset.writes.clear()
    edits.apply_plan(plan)
    assert asset.writes == []


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_mass_rule_runs_before_the_scale(mode, monkeypatch):
    """The whole order on one USD body: the ladder's mass rule edits the spawned prim, the build reads
    it, B-HOBJ scales what the build read. ``off`` passes the authored mass through to the scale."""
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    from realm.sim.colliders import apply_collider_rules

    stage = usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    mesh = UsdGeom.Mesh.Define(stage, "/obj/block")       # 10 cm cube, unclassified: fallback 3 mm walls, authored 1.9 kg
    pts, faces = box([0, 0, 0], [0.1, 0.1, 0.1])
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(faces).ravel()])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    api = UsdPhysics.MassAPI.Apply(mesh.GetPrim())
    api.CreateMassAttr(1.9)
    api.CreateDensityAttr(1000.0)
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.01, 0.01))
    monkeypatch.setenv("REALM_COLLIDER_RULES", mode)
    apply_collider_rules(root, engine="physx", static=False, grasped=True)
    built = float(api.GetMassAttr().Get())                # what the physics build parses
    ruled = 6 * 0.1 * 0.1 * 0.003 * 1000.0                 # mass rule fallback class: 3 mm walls at 1000 kg/m^3
    assert built == pytest.approx(ruled if mode == "auto" else 1.9, rel=1e-4)
    asset = FakeAsset([[built]])
    baseline = capture(asset)
    for _ in range(2):
        apply(asset, baseline, [0], [dict(mass_scale=1.5, mass_clip_kg=MASS_CLIP_KG)])
    assert float(asset.data.body_mass[0, 0]) == pytest.approx(1.5 * ruled if mode == "auto" else MASS_CLIP_KG, rel=1e-4)
