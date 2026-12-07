"""Spawn normaliser on small synthetic USDs (container pxr; Newton's own importer when installed).

Each asset is a file referenced into an in-memory stage, as a spawn does; the file layer must stay untouched.
For every rule: the authored construct, the reading each engine takes before, and the normalised form.
"""

import hashlib

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from realm.sim.spawn_normalize import normalize_spawned  # noqa: E402

CUBE = [(x, y, z) for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)]
FACES = [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]


def write_asset(path, collider, *, scale=(1.0, 1.0, 3.0), angle=45.0, instanced=False, disabled=False,
                articulated=False, part_scale=None):
    "An object: a body (scaled) over a rotated part holding one collider (or a disabled body with a cube)."
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/obj")
    stage.SetDefaultPrim(root.GetPrim())
    api = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    if disabled:
        api.CreateRigidBodyEnabledAttr(False)
    if articulated:
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    root.AddScaleOp().Set(Gf.Vec3f(*scale))
    holder = "/obj/part"
    if instanced:
        proto = UsdGeom.Xform.Define(stage, "/proto")
        proto.GetPrim().SetSpecifier(pxr.Sdf.SpecifierClass)
        holder = "/proto"
    part = UsdGeom.Xform.Define(stage, holder)
    part.AddRotateXYZOp().Set(Gf.Vec3f(0.0, angle, 0.0))
    if part_scale:
        part.AddScaleOp().Set(Gf.Vec3f(*part_scale))
    geom_path = f"{holder}/geom"
    if collider == "Mesh":
        geom = UsdGeom.Mesh.Define(stage, geom_path)
        geom.CreatePointsAttr(CUBE)
        geom.CreateFaceVertexCountsAttr([4] * 6)
        geom.CreateFaceVertexIndicesAttr(FACES)
        UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
    else:
        geom = getattr(UsdGeom, collider).Define(stage, geom_path)
        if collider == "Cube":
            geom.CreateSizeAttr(0.1)
        else:
            geom.CreateRadiusAttr(0.02)
            if collider != "Sphere":
                geom.CreateHeightAttr(0.1)
                geom.CreateAxisAttr("X")
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    if instanced:
        inst = stage.DefinePrim("/obj/part")
        inst.GetInherits().AddInherit("/proto")
        inst.SetInstanceable(True)
    stage.GetRootLayer().Save()


def spawn(path):
    "The asset referenced below /World/envs/env_0/obj of an in-memory stage, as Isaac Lab spawns it."
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    prim = stage.DefinePrim("/World/envs/env_0/obj")
    prim.GetReferences().AddReference(str(path))
    return stage, prim


def world_points(stage):
    "World-space collider surface of every collider prim below the object (instance proxies included)."
    out = []
    xc = UsdGeom.XformCache()
    for part in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/obj"), Usd.TraverseInstanceProxies()):
        if not part.HasAPI(UsdPhysics.CollisionAPI):
            continue
        m = np.asarray(xc.GetLocalToWorldTransform(part))
        if part.IsA(UsdGeom.Mesh):
            local = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get(), float)
        else:
            from realm.sim.spawn_rules import primitive_points

            get = lambda n, d=None: part.GetAttribute(n).Get() if part.GetAttribute(n) else d  # noqa: E731
            local = primitive_points(part.GetTypeName(), size=get("size", 2.0), radius=get("radius", 1.0),
                                     height=get("height", 2.0), axis=get("axis", "Z"))
        out.append(np.c_[local, np.ones(len(local))] @ m)
    return np.vstack(out)[:, :3]


def descriptor_extent(stage):
    """World AABB of the collider as the shared UsdPhysics parser describes it (rigid pose + per-axis size):
    the descriptor Newton's importer builds its shape from."""
    parsed = _parse(stage, ["/World"])
    xc = UsdGeom.XformCache()
    for kind, (paths, descs) in parsed.items():
        for path, desc in zip(paths, descs):
            if not hasattr(desc, "localRot") or not hasattr(desc, "rigidBody"):
                continue
            prim = stage.GetPrimAtPath(path)
            body = np.asarray(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(desc.rigidBody)))
            rot_body = body[:3, :3] / np.linalg.norm(body[:3, :3], axis=1, keepdims=True)
            q = desc.localRot
            local_rot = np.asarray(Gf.Matrix3d().SetRotate(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary()))))
            if kind == UsdPhysics.ObjectType.MeshShape:
                pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float) * np.asarray(desc.meshScale)
            elif kind == UsdPhysics.ObjectType.CubeShape:
                h = np.asarray(desc.halfExtents)
                pts = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
            else:
                continue
            w = pts @ local_rot @ rot_body
            return w.max(0) - w.min(0)
    raise AssertionError("no mesh / cube descriptor")


def _parse(stage, roots):
    loader = getattr(UsdPhysics, "LoadUsdPhysicsFromRange")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return loader(stage, roots)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("collider", ["Mesh", "Cube"])
def test_sheared_collider_newton_reads_authored_geometry(tmp_path, collider):
    path = tmp_path / "asset.usda"
    write_asset(path, collider)
    before_file = file_digest(path)
    stage, prim = spawn(path)
    authored = world_points(stage)
    extent = authored.max(0) - authored.min(0)
    assert not np.allclose(descriptor_extent(stage), extent, atol=1e-4)     # the importer's reading drops the shear

    assert normalize_spawned(prim, engine="physx") == {}                     # geometry rewrites are Newton only
    counts = normalize_spawned(prim, engine="newton")
    assert counts.get("sheared colliders baked") == 1
    assert counts.get("sheared primitives meshed", 0) == (collider != "Mesh")
    after = world_points(stage)
    assert after.max(0) - after.min(0) == pytest.approx(extent, abs=1e-6)  # world geometry unchanged
    assert descriptor_extent(stage) == pytest.approx(extent, abs=1e-5)      # one reading left
    assert normalize_spawned(prim, engine="newton") == {}                    # idempotent
    assert file_digest(path) == before_file and not Usd.Stage.Open(str(path)).GetRootLayer().dirty


def test_representable_scale_is_left_alone(tmp_path):
    path = tmp_path / "asset.usda"
    write_asset(path, "Mesh", angle=0.0)
    stage, prim = spawn(path)
    assert normalize_spawned(prim, engine="newton") == {}
    path = tmp_path / "uniform.usda"
    write_asset(path, "Cube", scale=(2.0, 2.0, 2.0))
    stage, prim = spawn(path)
    assert normalize_spawned(prim, engine="newton") == {}


@pytest.mark.parametrize("collider", ["Sphere", "Capsule", "Cylinder", "Cone"])
def test_round_primitives_become_their_surface(tmp_path, collider):
    path = tmp_path / "asset.usda"
    write_asset(path, collider)
    stage, prim = spawn(path)
    authored = world_points(stage)
    counts = normalize_spawned(prim, engine="newton")
    assert counts == {"sheared primitives meshed": 1, "sheared colliders baked": 1}
    geom = stage.GetPrimAtPath("/World/envs/env_0/obj/part/geom")
    assert geom.IsA(UsdGeom.Mesh) and geom.HasAPI(UsdPhysics.CollisionAPI)
    assert geom.GetAttribute("physics:approximation").Get() == "convexHull"
    assert geom.GetAttribute("newton:maxHullVertices").Get() >= len(UsdGeom.Mesh(geom).GetPointsAttr().Get())
    after = world_points(stage)
    assert after.max(0) - after.min(0) == pytest.approx(authored.max(0) - authored.min(0), abs=1e-6)


def test_reflection_is_baked_with_flipped_winding(tmp_path):
    path = tmp_path / "asset.usda"
    write_asset(path, "Mesh", scale=(1.0, 1.0, 1.0), angle=30.0, part_scale=(-1.0, 1.0, 1.0))
    stage, prim = spawn(path)
    authored = world_points(stage)
    assert normalize_spawned(prim, engine="newton") == {"sheared colliders baked": 1}
    geom = UsdGeom.Mesh(stage.GetPrimAtPath("/World/envs/env_0/obj/part/geom"))
    assert list(geom.GetFaceVertexIndicesAttr().Get())[:4] == FACES[:4][::-1]
    assert np.sort(world_points(stage), axis=0) == pytest.approx(np.sort(authored, axis=0), abs=1e-6)


def test_instanced_collider_is_made_editable(tmp_path):
    path = tmp_path / "asset.usda"
    write_asset(path, "Mesh", instanced=True)
    stage, prim = spawn(path)
    assert stage.GetPrimAtPath("/World/envs/env_0/obj/part/geom").IsInstanceProxy()
    assert normalize_spawned(prim, engine="newton") == {"sheared colliders baked": 1}
    assert not stage.GetPrimAtPath("/World/envs/env_0/obj/part/geom").IsInstanceProxy()


def test_disabled_body_is_authored_kinematic_on_both_engines(tmp_path):
    path = tmp_path / "asset.usda"
    write_asset(path, "Cube", disabled=True, scale=(1, 1, 1))
    before_file = file_digest(path)
    for engine in ("physx", "newton"):
        stage, prim = spawn(path)
        body = UsdPhysics.RigidBodyAPI(prim)
        assert body.GetKinematicEnabledAttr().Get() is False
        assert normalize_spawned(prim, engine=engine) == {"disabled bodies made kinematic": 1}
        assert body.GetRigidBodyEnabledAttr().Get() is False and body.GetKinematicEnabledAttr().Get() is True
        parsed = _parse(stage, ["/World"])
        (desc,) = parsed[UsdPhysics.ObjectType.RigidBody][1]
        assert not desc.rigidBodyEnabled and desc.kinematicBody
    assert file_digest(path) == before_file


def test_disabled_articulation_link_is_left_alone(tmp_path):
    path = tmp_path / "asset.usda"
    write_asset(path, "Cube", disabled=True, articulated=True, scale=(1, 1, 1))
    stage, prim = spawn(path)
    assert normalize_spawned(prim, engine="newton") == {}


def test_newton_importer_reads_the_normalised_stage(tmp_path):
    """Newton 1.6.1's own add_usd: before, a disabled body is a free body and a sheared cube a 0.28 x 0.28 box;
    after, the body is kinematic and the collider spans the authored 0.14 x 0.42."""
    newton = pytest.importorskip("newton")
    for collider in ("Cube", "Mesh"):
        path = tmp_path / f"{collider}.usda"
        write_asset(path, collider)
        extents = []
        for normalise in (False, True):
            stage, prim = spawn(path)
            authored = world_points(stage)
            if normalise:
                normalize_spawned(prim, engine="newton")
            builder = newton.ModelBuilder()
            builder.add_usd(stage)
            model = builder.finalize(device="cpu")
            extents.append(_newton_extent(model, newton))
        target = authored.max(0) - authored.min(0)
        assert not np.allclose(extents[0], target, atol=1e-3)
        assert extents[1] == pytest.approx(target, abs=1e-4)
    path = tmp_path / "desk.usda"
    write_asset(path, "Cube", disabled=True, scale=(1, 1, 1))
    flags = []
    for normalise in (False, True):
        stage, prim = spawn(path)
        if normalise:
            normalize_spawned(prim, engine="newton")
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        flags.append(int(builder.finalize(device="cpu").body_flags.numpy()[0]))
    assert flags == [int(newton.BodyFlags.DYNAMIC), int(newton.BodyFlags.KINEMATIC)]


def _newton_extent(model, newton):
    import warp as wp

    kind = int(model.shape_type.numpy()[0])
    scale = model.shape_scale.numpy()[0]
    tf = model.shape_transform.numpy()[0]
    body_q = model.body_q.numpy()[0]
    if kind == int(newton.GeoType.BOX):
        local = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * scale
    else:
        local = np.asarray(model.shape_source[0].vertices, float) * scale
    r_shape = np.array(wp.quat_to_matrix(wp.quat(*tf[3:7]))).reshape(3, 3)
    r_body = np.array(wp.quat_to_matrix(wp.quat(*body_q[3:7]))).reshape(3, 3)
    pts = (local @ r_shape.T + tf[:3]) @ r_body.T
    return pts.max(0) - pts.min(0)
