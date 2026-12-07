"""Spawn-time collider rules (realm/sim/colliders/): main / target objects never collide as a hull
that a finger could reach into, and keep hulls that already follow their surface."""

import types

import numpy as np
import pytest

from realm.sim.colliders import (COARSE_APPROXIMATIONS, PRECISE_MIN_DEPTH_M, PRECISE_ROLES, concavity_depth,
                                 needs_precise_collider)


def box(lo, hi):
    "Points and triangles of an axis-aligned box."
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return pts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def union(*meshes):
    pts, faces, n = [], [], 0
    for p, f in meshes:
        pts.append(p)
        faces.append(f + n)
        n += len(p)
    return np.concatenate(pts), np.concatenate(faces)


def u_shape():
    "A 16 cm wide U (two 10 cm arms 6 cm apart): its hull fills the gap a finger could enter."
    return union(box([0, 0, 0], [0.16, 0.03, 0.03]), box([0, 0.03, 0], [0.05, 0.13, 0.03]),
                 box([0.11, 0.03, 0], [0.16, 0.13, 0.03]))


def cylinder(radius, height, n=48):
    "Open tube surface (side wall only) of a cylinder."
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    pts = np.r_[np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, height)]]
    faces = [t for i in range(n) for t in ((i, (i + 1) % n, n + i), ((i + 1) % n, n + (i + 1) % n, n + i))]
    return pts, np.asarray(faces)


def hollow_bottle():
    "A 1 mm plastic shell, as the SimReady water bottle: outer wall, inner wall, closed ends."
    outer, inner = cylinder(0.03, 0.16), cylinder(0.029, 0.159)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    cap = np.c_[0.03 * np.cos(a), 0.03 * np.sin(a), np.full(48, 0.16)], np.array([(0, i, i + 1) for i in range(1, 47)])
    bottom = np.c_[0.03 * np.cos(a), 0.03 * np.sin(a), np.zeros(48)], np.array([(0, i + 1, i) for i in range(1, 47)])
    return union(outer, inner, cap, bottom)


def test_roles_approximations_and_depth():
    assert PRECISE_ROLES == {"main", "target"}
    for role in ("main", "target"):
        for approximation in COARSE_APPROXIMATIONS:
            assert needs_precise_collider(role, approximation)
            assert needs_precise_collider(role, approximation, PRECISE_MIN_DEPTH_M + 1e-3)
            assert not needs_precise_collider(role, approximation, PRECISE_MIN_DEPTH_M - 1e-3)
        for exact in ("none", "convexDecomposition", "meshSimplification", "sdf", None):
            assert not needs_precise_collider(role, exact)
    for role in ("distractor", "immutable", "surface", "pool"):
        assert not needs_precise_collider(role, "convexHull")


def test_concavity_depth():
    assert concavity_depth(*u_shape()) > 0.025                       # the 6 cm gap between the arms
    assert concavity_depth(*hollow_bottle()) < 0.003                 # the hull hugs the outside of the shell
    assert concavity_depth(*box([0, 0, 0], [0.1, 0.05, 0.02])) < 0.002
    assert concavity_depth(*box([0, 0, 0], [0.1, 0.05, 0.02]), approximation="boundingCube") < 0.002
    assert concavity_depth(*cylinder(0.05, 0.1), approximation="boundingCube") > PRECISE_MIN_DEPTH_M
    assert concavity_depth(*box([0, 0, 0], [0.1, 0.05, 0.02]), approximation="boundingSphere") > PRECISE_MIN_DEPTH_M
    assert concavity_depth(np.zeros((3, 3)), np.zeros((1, 3), int)) == 0.0     # degenerate


def test_precise_manipulated_colliders_upgrades_deep_hulls_and_instances():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics, Vt

    from realm.sim.colliders import precise_manipulated_colliders

    stage = usd.Stage.CreateInMemory()

    def collider(path, approximation, geometry):
        mesh = UsdGeom.Mesh.Define(stage, path)
        pts, faces = geometry
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(faces).ravel()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        if approximation:
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(approximation)
        return mesh.GetPrim()

    # an instanced concave part, as the registry / SimReady wrappers author them
    proto = UsdGeom.Xform.Define(stage, "/proto").GetPrim()
    collider("/proto/banana", "convexHull", u_shape())
    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    inst = UsdGeom.Xform.Define(stage, "/obj/inst").GetPrim()
    inst.GetReferences().AddInternalReference(proto.GetPath())
    inst.SetInstanceable(True)
    ball = collider("/obj/ball", "boundingCube", cylinder(0.05, 0.1))              # cube overfills: upgraded
    bottle = collider("/obj/bottle", "convexHull", hollow_bottle())               # hull hugs it: kept
    brick = collider("/obj/brick", "boundingCube", box([0, 0, 0], [0.1, 0.05, 0.02]))  # exact: kept
    mesh = collider("/obj/mesh", None, u_shape())                                 # triangle mesh: exact, kept
    parts = collider("/obj/parts", "convexDecomposition", u_shape())              # already precise, kept
    guide = collider("/obj/guide", "convexHull", u_shape())                       # disabled: never collides
    UsdPhysics.CollisionAPI(guide).CreateCollisionEnabledAttr(False)
    # a hollow instance whose hull hugs it stays instanced
    shell_proto = UsdGeom.Xform.Define(stage, "/shell_proto").GetPrim()
    collider("/shell_proto/bottle", "convexHull", hollow_bottle())
    shell = UsdGeom.Xform.Define(stage, "/obj/shell").GetPrim()
    shell.GetReferences().AddInternalReference(shell_proto.GetPath())
    shell.SetInstanceable(True)

    assert precise_manipulated_colliders(root) == 2
    assert not inst.IsInstance() and shell.IsInstance()
    assert stage.GetPrimAtPath("/obj/inst/banana").GetAttribute("physics:approximation").Get() == "convexDecomposition"
    assert ball.GetAttribute("physics:approximation").Get() == "convexDecomposition"
    assert bottle.GetAttribute("physics:approximation").Get() == "convexHull"
    assert brick.GetAttribute("physics:approximation").Get() == "boundingCube"
    assert not mesh.GetAttribute("physics:approximation").HasAuthoredValue()
    assert parts.GetAttribute("physics:approximation").Get() == "convexDecomposition"
    assert guide.GetAttribute("physics:approximation").Get() == "convexHull"
    assert precise_manipulated_colliders(root) == 0       # idempotent


def test_precise_colliders_measure_in_metres_after_scale():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    from realm.sim.colliders import precise_manipulated_colliders

    stage = usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/obj")
    root.AddScaleOp().Set(Gf.Vec3f(0.1, 0.1, 0.1))              # a U authored 10x too large, spawned at 1/10
    mesh = UsdGeom.Mesh.Define(stage, "/obj/u")
    pts, faces = u_shape()
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts * 10, np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.ravel()])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    assert precise_manipulated_colliders(root.GetPrim()) == 1


# ---- REALM's collider default for every object (REALM_COLLIDER_RULES=auto) -------------------------

def _m(depth, sphere=1.0, box=1.0):
    return dict(concavity_depth=depth, sphere_overfill=sphere, box_overfill=box)


@pytest.mark.parametrize("approximation,metrics,engine,movable,expected", [
    # a ball / a block: the primitive, on both engines, whatever the asset authors
    ("sdf", _m(0.0, sphere=0.001), "physx", True, ("boundingSphere", "sphere")),
    ("sdf", _m(0.004), "physx", True, (None, "physx_sdf")),          # PhysX: its SDF is the exact mesh
    ("convexHull", _m(0.004), "physx", True, (None, "hull")),
    (None, _m(0.0, sphere=0.001), "newton", True, ("boundingSphere", "sphere")),
    ("convexHull", _m(0.0, box=0.001), "newton", True, ("boundingCube", "box")),
    ("boundingCube", _m(0.0, box=0.001), "physx", True, (None, "box")),            # already there
    # lime / soup can / tuna can: one hull (Newton raw mesh, PhysX SDF, authored pieces alike)
    ("none", _m(0.002, sphere=0.007), "newton", True, ("convexHull", "hull")),
    ("convexDecomposition", _m(0.004), "newton", True, ("convexHull", "hull")),
    # banana / mug / bowl: pieces
    ("sdf", _m(0.05), "physx", True, (None, "physx_sdf")),
    ("none", _m(0.05), "physx", True, ("convexDecomposition", "decomposition")),
    ("convexHull", _m(0.045), "newton", True, ("convexDecomposition", "decomposition")),
    ("convexDecomposition", _m(0.03), "newton", True, (None, "decomposition")),
    # static scenery: kept on PhysX (exact static meshes), the ladder on Newton
    ("sdf", _m(0.39), "physx", False, (None, "static_kept")),
    ("sdf", _m(0.39, box=0.001), "physx", False, ("boundingCube", "box")),
    ("none", _m(0.39), "newton", False, ("convexDecomposition", "scenery_decomposition")),
])
def test_choose_collider(approximation, metrics, engine, movable, expected):
    from realm.sim.colliders import choose_collider

    assert choose_collider(approximation, metrics, engine=engine, movable=movable) == expected


def test_newton_depth_switch_is_newton_only(monkeypatch):
    from realm.sim.colliders import (NEWTON_DEPTH_ENV, NEWTON_PRECISE_MIN_DEPTH_M, PRECISE_MIN_DEPTH_M,
                                     choose_collider, precise_min_depth)

    monkeypatch.delenv(NEWTON_DEPTH_ENV, raising=False)
    assert precise_min_depth("physx") == PRECISE_MIN_DEPTH_M == 0.015
    assert precise_min_depth("newton") == NEWTON_PRECISE_MIN_DEPTH_M
    monkeypatch.setenv(NEWTON_DEPTH_ENV, "0.004")
    assert precise_min_depth("newton") == 0.004 and precise_min_depth("physx") == 0.015
    # a 6 mm concavity: pieces on Newton under the override, PhysX unchanged (hull / its SDF)
    assert choose_collider("convexHull", _m(0.006), engine="newton") == ("convexDecomposition", "decomposition")
    assert choose_collider("convexHull", _m(0.006), engine="physx") == (None, "hull")
    assert choose_collider("convexHull", _m(0.003), engine="newton") == (None, "hull")


@pytest.mark.parametrize("thickness,grasped,engine,expected", [
    # PhysX keeps an authored SDF unless the grasped (main) object is thinner than THIN_GRASP_FEATURE_M
    (0.0009, True, "physx", ("convexDecomposition", "thin_decomposition")),   # a teaspoon's sheet
    (0.0034, True, "physx", ("convexDecomposition", "thin_decomposition")),   # a mug wall
    (0.0059, True, "physx", (None, "physx_sdf")),                             # a bowl wall
    (0.014, True, "physx", (None, "physx_sdf")),                              # a banana
    (0.0009, False, "physx", (None, "physx_sdf")),                            # a target / distractor, however thin
    (float("nan"), True, "physx", (None, "physx_sdf")),                       # an open mesh: no thickness
    (0.0009, True, "newton", ("convexDecomposition", "decomposition")),       # Newton: the plain ladder
])
def test_thin_grasped_sdf_takes_the_convex_rung(thickness, grasped, engine, expected):
    from realm.config.shared import THIN_GRASP_FEATURE_M
    from realm.sim.colliders import choose_collider

    assert THIN_GRASP_FEATURE_M == 0.005
    metrics = dict(_m(0.03), thickness=thickness)
    assert choose_collider("sdf", metrics, engine=engine, movable=True, grasped=grasped) == expected
    # a thin sheet whose hull follows it (a flat spoon handle alone) is its hull
    if engine == "physx" and grasped and thickness == thickness and thickness < THIN_GRASP_FEATURE_M:
        assert choose_collider("sdf", dict(_m(0.004), thickness=thickness), engine="physx", movable=True,
                               grasped=True) == ("convexHull", "thin_hull")
    # static scenery and the primitive rungs come first, whatever the thickness
    assert choose_collider("sdf", metrics, engine="physx", movable=False, grasped=True) == (None, "static_kept")


def test_mesh_metrics_on_solids_and_shells():
    from realm.sim.colliders import mesh_metrics, solid_properties

    pts, faces = box([0, 0, 0], [0.1, 0.05, 0.02])
    volume, centroid, inertia = solid_properties(pts, faces)
    assert volume == pytest.approx(1e-4)
    assert centroid == pytest.approx([0.05, 0.025, 0.01])
    assert np.diag(inertia) == pytest.approx(np.array([0.05**2 + 0.02**2, 0.1**2 + 0.02**2, 0.1**2 + 0.05**2]) * 1e-4 / 12)
    m = mesh_metrics(pts, faces)
    assert m["watertight"] and m["components"] == 1 and m["solidity"] == pytest.approx(1.0)
    assert m["thickness"] == pytest.approx(2 * 1e-4 / (2 * (0.1 * 0.05 + 0.1 * 0.02 + 0.05 * 0.02)))
    assert m["box_overfill"] < 0.002
    shell = mesh_metrics(*hollow_bottle())
    assert shell["watertight"] is False or shell["thickness"] < 0.003     # open ends / 1 mm walls
    tube = mesh_metrics(*cylinder(0.03, 0.1))
    assert not tube["watertight"] and tube["open_edges"] == 96
    assert shell["cylinder_overfill"] < 0.003 < shell["box_overfill"]       # a can-like solid: a cylinder fits


def test_impossible_inertia_and_its_replacement():
    from realm.sim.colliders import geometric_mass_properties, inertia_problems

    pts, faces = box([-0.05, -0.04, -0.04], [0.05, 0.04, 0.04])      # a mug-sized 10 x 8 x 8 cm block
    # SimReady dishware_mug_a01: 0.1 kg with 0.0028-0.0031 kg m^2 (4x what any 0.1 kg body this size can have)
    assert inertia_problems(0.1, (0, 0, 0), (0.0027560615, 0.003091566, 0.003056542), pts) == ["inertia_bound"]
    assert inertia_problems(0.1, (0, 0, 0), (1e-4, 1e-4, 3e-4), pts) == ["inertia_triangle"]
    assert inertia_problems(0.1, (0.2, 0, 0), None, pts) == ["com_outside"]
    centre, moments, quat = geometric_mass_properties(0.1, pts, faces)
    assert centre == pytest.approx([0, 0, 0], abs=1e-9)
    assert sorted(moments) == pytest.approx(sorted(np.array([0.08**2 + 0.08**2, 0.1**2 + 0.08**2, 0.1**2 + 0.08**2]) * 0.1 / 12))
    assert not inertia_problems(0.1, centre, moments, pts)
    assert abs(np.linalg.norm(quat) - 1) < 1e-9


def _stage_with_body():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics, Vt

    stage = usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    body = UsdGeom.Xform.Define(stage, "/obj/body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)

    def collider(path, approximation, geometry, mass=None):
        mesh = UsdGeom.Mesh.Define(stage, path)
        pts, faces = geometry
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(faces).ravel()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        if approximation:
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(approximation)
        if mass:
            api = UsdPhysics.MassAPI.Apply(mesh.GetPrim())
            api.CreateMassAttr(mass[0])
            api.CreateDiagonalInertiaAttr(mass[1])
        return mesh.GetPrim()

    return stage, root, collider


def l_prism(h=0.03):
    "A closed L-shaped block (10 cm arms, 3 cm wide and thick): concave, solid, watertight."
    poly = np.array([(0, 0), (0.1, 0), (0.1, 0.03), (0.03, 0.03), (0.03, 0.1), (0, 0.1)])
    n = len(poly)
    pts = np.r_[np.c_[poly, np.zeros(n)], np.c_[poly, np.full(n, h)]]
    fan = [(3, 4, 5), (3, 5, 0), (3, 0, 1), (3, 1, 2)]          # star-shaped from the inner corner
    faces = [(a, c, b) for a, b, c in fan] + [(a + n, b + n, c + n) for a, b, c in fan]
    faces += [t for i in range(n) for t in ((i, (i + 1) % n, n + (i + 1) % n), (i, n + (i + 1) % n, n + i))]
    return pts, np.asarray(faces)




def test_every_collider_of_every_object_gets_the_ladder(monkeypatch):
    stage, root, collider = _stage_with_body()
    from pxr import UsdGeom

    from realm.sim.colliders import apply_collider_rules

    lime = collider("/obj/body/lime", None, cylinder_solid(0.03, 0.05), mass=(0.1, (0.003, 0.003, 0.003)))
    brick = collider("/obj/body/brick", "sdf", box([0, 0, 0.1], [0.1, 0.05, 0.12]))
    ell = collider("/obj/body/ell", "convexHull", l_prism())
    UsdGeom.Xform.Define(stage, "/obj/static")
    floor = collider("/obj/static/floor", None, l_prism())          # no rigid body: static scenery
    monkeypatch.setenv("REALM_COLLIDER_RULES", "legacy")
    assert apply_collider_rules(root, engine="physx", precise=False) == ""
    assert not lime.GetAttribute("physics:approximation").HasAuthoredValue()
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    log = apply_collider_rules(root, engine="physx")
    # the lime's impossible authored inertia goes with REALM's mass rule (tests/test_mass_rule.py): the body is
    # weighed, each collider gets its share with the inertia of its closed mesh
    assert "hull 1" in log and "box 1" in log and "decomposition 1" in log and "mass 1" in log
    assert lime.GetAttribute("physics:approximation").Get() == "convexHull"
    assert brick.GetAttribute("physics:approximation").Get() == "boundingCube"
    assert ell.GetAttribute("physics:approximation").Get() == "convexDecomposition"
    assert not floor.GetAttribute("physics:approximation").HasAuthoredValue()      # PhysX: scenery as authored
    inertia = lime.GetAttribute("physics:diagonalInertia").Get()
    assert max(inertia) < 0.1 * 0.03 ** 2                                           # possible now
    assert "scenery_decomposition 1" in apply_collider_rules(root, engine="newton")
    assert floor.GetAttribute("physics:approximation").Get() == "convexDecomposition"   # Newton: the ladder
    assert lime.GetAttribute("newton:maxHullVertices").Get() >= 64
    assert apply_collider_rules(root, engine="newton").startswith("; ")             # idempotent: hulls only


def test_articulated_objects_keep_the_legacy_rules(monkeypatch):
    stage, root, collider = _stage_with_body()
    from pxr import UsdPhysics

    from realm.sim.colliders import apply_collider_rules

    joint = UsdPhysics.RevoluteJoint.Define(stage, "/obj/hinge")
    joint.CreateBody1Rel().SetTargets(["/obj/body"])
    lid = collider("/obj/body/lid", None, box([0, 0, 0], [0.1, 0.1, 0.01]))
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    assert apply_collider_rules(root, engine="physx", precise=True) == ""
    assert not lid.GetAttribute("physics:approximation").HasAuthoredValue()


def cylinder_solid(radius, height, n=48):
    "A closed cylinder (a can, a lime-sized round): its hull fits, no box or sphere does."
    side = cylinder(radius, height, n)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    top = np.c_[ring, np.full(n, height)], np.array([(0, i, i + 1) for i in range(1, n - 1)])
    bottom = np.c_[ring, np.zeros(n)], np.array([(0, i + 1, i) for i in range(1, n - 1)])
    return union(side, top, bottom)


def _child_route(monkeypatch, tmp_path, child):
    "REALM's Newton CoACD route with ``child`` (cap, settings) -> pieces in place of the child process, a fresh cache."
    from realm.sim.colliders import newton_coacd

    monkeypatch.setattr(newton_coacd, "child_run", lambda mesh, cap, settings: child(cap, settings))
    monkeypatch.setattr(newton_coacd, "_PIECES", {})
    monkeypatch.setenv("REALM_COLLIDER_CACHE", str(tmp_path))
    return newton_coacd


def test_newton_decomposition_is_capped_and_cached(monkeypatch, tmp_path):
    calls = []
    nc = _child_route(monkeypatch, tmp_path, lambda cap, settings: calls.append(dict(settings, max_convex_hull=cap))
                      or [(np.eye(3), np.array([[0, 1, 2]]))])
    mesh = types.SimpleNamespace(vertices=np.eye(3), indices=np.array([0, 1, 2]))
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    nc.run_filtered(mesh, merge=False, max_convex_hull=64)
    nc._PIECES.clear()
    nc.run_filtered(mesh, merge=False, max_convex_hull=64)          # from the cache
    monkeypatch.setenv("REALM_COLLIDER_RULES", "legacy")
    nc.run_filtered(mesh, merge=False, max_convex_hull=64)
    # a flat (0 mm) piece is merged down 32 -> 16 -> 8 -> 4, then cached; legacy is CoACD as called (in a child too)
    assert calls == [dict(merge=True, max_convex_hull=n) for n in (nc.MAX_DECOMPOSITION_PIECES, 16, 8, 4)] + [
        dict(merge=False, max_convex_hull=64)]
    assert len(list(tmp_path.glob("coacd_*.npz"))) == 1


def test_newton_decomposition_drops_flat_component_hulls(monkeypatch, tmp_path):
    "A decal shell's component hull has no volume (MuJoCo: 'mesh volume is too small'); a solid's is kept."
    nc = _child_route(monkeypatch, tmp_path, lambda cap, settings: pytest.fail("a hull component never reaches CoACD"))
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    decal = box([0, 0, 0], [0.001, 0.001, 1e-8])           # 1e-14 m^3
    solid = box([0, 0, 0], [0.02, 0.02, 0.02])
    as_mesh = lambda m: types.SimpleNamespace(vertices=m[0], indices=np.asarray(m[1]).reshape(-1))  # noqa: E731
    assert nc.run_filtered(as_mesh(decal), merge=False, max_convex_hull=64) == []
    pieces = nc.run_filtered(as_mesh(solid), merge=False, max_convex_hull=64)
    assert len(pieces) == 1 and len(pieces[0][0]) == 8


def test_the_importer_passes_settings_as_keywords_only(monkeypatch, tmp_path):
    nc = _child_route(monkeypatch, tmp_path, lambda cap, settings: [])
    with pytest.raises(TypeError):
        nc.run_filtered(types.SimpleNamespace(vertices=np.eye(3), indices=np.arange(3)), 0.05)


def test_fixed_base_spawns_are_scenery(monkeypatch):
    "Isaac Lab authors kinematicEnabled after the spawn function: the spawn config decides (the DROID desk)."
    import types

    stage, root, collider = _stage_with_body()
    from realm.sim.colliders import apply_collider_rules, is_static_spawn

    top = collider("/obj/body/top", "sdf", l_prism())
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    fixed = types.SimpleNamespace(rigid_props=types.SimpleNamespace(kinematic_enabled=True))
    assert is_static_spawn(fixed) and not is_static_spawn(types.SimpleNamespace(rigid_props=None))
    assert apply_collider_rules(root, engine="physx", static=is_static_spawn(fixed)) == ""
    assert top.GetAttribute("physics:approximation").Get() == "sdf"
    assert apply_collider_rules(root, engine="newton", static=True) == "scenery_decomposition 1; 0 full hulls"
    assert top.GetAttribute("physics:approximation").Get() == "convexDecomposition"


def test_off_leaves_every_collider_as_shipped(monkeypatch):
    stage, root, collider = _stage_with_body()
    from realm.sim.colliders import apply_collider_rules

    lime = collider("/obj/body/lime", None, cylinder_solid(0.03, 0.05))
    ell = collider("/obj/body/ell", "convexHull", l_prism())
    sdf = collider("/obj/body/sdf", "sdf", l_prism(), mass=(0.1, (0.003, 0.003, 0.003)))
    monkeypatch.setenv("REALM_COLLIDER_RULES", "off")
    for engine in ("physx", "newton"):           # a pure pass-through on both engines, the rules only logged
        log = apply_collider_rules(root, engine=engine, precise=True)
        assert log.startswith("off, as shipped; auto would:") and "hull 1" in log
        assert not lime.GetAttribute("physics:approximation").HasAuthoredValue()
        assert ell.GetAttribute("physics:approximation").Get() == "convexHull"
        assert sdf.GetAttribute("physics:approximation").Get() == "sdf"
        assert sdf.GetAttribute("physics:diagonalInertia").Get()[0] == pytest.approx(0.003)   # impossible, kept
        assert not ell.GetAttribute("newton:maxHullVertices").HasAuthoredValue()
    for value in ("0", "none", "OFF"):
        monkeypatch.setenv("REALM_COLLIDER_RULES", value)
        assert apply_collider_rules(root, engine="physx").startswith("off")


def test_legacy_rules_on_physx_touch_only_main_target_hulls(monkeypatch):
    stage, root, collider = _stage_with_body()
    from realm.sim.colliders import apply_collider_rules

    lime = collider("/obj/body/lime", None, cylinder_solid(0.03, 0.05))
    deep = collider("/obj/body/deep", "convexHull", u_shape())
    monkeypatch.setenv("REALM_COLLIDER_RULES", "legacy")
    assert apply_collider_rules(root, engine="physx", precise=False) == ""
    assert deep.GetAttribute("physics:approximation").Get() == "convexHull"
    assert apply_collider_rules(root, engine="physx", precise=True) == "1 coarse -> convexDecomposition, 0 full hulls"
    assert deep.GetAttribute("physics:approximation").Get() == "convexDecomposition"
    assert not lime.GetAttribute("physics:approximation").HasAuthoredValue()      # raw meshes stay raw under legacy
