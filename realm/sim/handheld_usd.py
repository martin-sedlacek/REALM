"""The handheld pair's USD, authored from its device spec (``realm.robots.handheld.body.layout``); pxr only.

Never an edit of a shipped asset: the pair is a new articulation REALM writes from the spec on each host, named by
the spec's digest, with the device meshes **referenced** from ``mesh_root`` (a mesh is a USD file whose default prim
holds the geometry; other formats are converted by the device lane first). One Xform-rooted articulation
(``realm.sim.articulation.fixed_root_spawner`` fixes ``hands_root`` to the world): bodies flat under the root (the
contact sensors' ``{ENV_REGEX_NS}/Robot/<link>``), joints under ``joints/``. Within a hand the base link does not
collide with its fingers (the fingers collide with each other: the jaws meet); the hands collide with each other and
with the scene. A ``mimic`` jaw couples the right finger to the left (``author_jaw_mimic``, the attribute names both
engines' importers read).

``tests/test_handheld_usd.py`` checks the authored stage with usd-core on the host.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from realm.robots import occupancy
from realm.robots.handheld import body as hand_body
from realm.robots.handheld.meshes import READ_SUFFIXES, read_mesh
from realm.robots.handheld.spec import MESH_ROOT_VARIABLE
from realm.sim.articulation_usd import author_jaw_mimic

ROOT = "/Hands"
MESH_SUFFIXES = (".usd", ".usda", ".usdc")
COLLISION_RGBA = (0.25, 0.25, 0.28, 1.0)


def usd_dir() -> Path:
    "Where the authored pairs are written (per host, regenerated when absent)."
    return Path(tempfile.gettempdir()) / "realm_handheld"


def _quatf(xyzw):
    x, y, z, w = (float(v) for v in xyzw)
    return Gf.Quatf(w, Gf.Vec3f(x, y, z))


def _place(prim, matrix):
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    position, quat = hand_body.matrix_pose(matrix)
    xform.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in position)))
    xform.AddOrientOp().Set(_quatf(quat))


def _mesh_path(spec, shape) -> str:
    path = spec.mesh_path(shape.mesh)
    if not path.lower().endswith(MESH_SUFFIXES + READ_SUFFIXES):
        raise ValueError(f"{spec.source_path}: mesh {shape.mesh!r} is neither USD ({MESH_SUFFIXES}) nor "
                         f"{READ_SUFFIXES}")
    if not os.path.isfile(path):
        root = (spec.mesh_root or "").split("}")[0].lstrip("${") or MESH_ROOT_VARIABLE
        raise FileNotFoundError(f"{spec.source_path}: mesh {path} not found (set {root} to the device meshes; a mesh "
                                f"that cannot ship is never in the tree; default variable {MESH_ROOT_VARIABLE})")
    return path


def _inline_mesh(stage, path, file):
    "An STL / OBJ file authored as one UsdGeom.Mesh (the vendors' URDF meshes; nothing is converted on disk)."
    vertices, triangles = read_mesh(file)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*(float(c) for c in v)) for v in vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(triangles).ravel()])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh.GetPrim()


def _shape(stage, path, shape, spec, collision: bool, visible: bool):
    "One shape prim under a body; a mesh is a reference (its mesh prims convex-hulled when colliding)."
    if shape.kind == "mesh" and _mesh_path(spec, shape).lower().endswith(READ_SUFFIXES):
        prim = _inline_mesh(stage, path, _mesh_path(spec, shape))
    elif shape.kind == "mesh":
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(_mesh_path(spec, shape))
    elif shape.kind == "box":
        prim = UsdGeom.Cube.Define(stage, path).GetPrim()
        UsdGeom.Cube(prim).CreateSizeAttr(1.0)
    elif shape.kind == "sphere":
        prim = UsdGeom.Sphere.Define(stage, path).GetPrim()
        UsdGeom.Sphere(prim).CreateRadiusAttr(shape.radius)
    else:
        cls = UsdGeom.Capsule if shape.kind == "capsule" else UsdGeom.Cylinder
        prim = cls.Define(stage, path).GetPrim()
        geom = cls(prim)
        geom.CreateRadiusAttr(shape.radius)
        geom.CreateHeightAttr(shape.height)
        geom.CreateAxisAttr("Z")
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*shape.pose.position))
    xform.AddOrientOp().Set(_quatf(shape.pose.quat_xyzw))
    if shape.kind in ("box", "mesh"):
        xform.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in (shape.size if shape.kind == "box" else shape.scale))))
    if not visible:
        UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
    elif shape.rgba is not None or collision:
        rgba = shape.rgba or COLLISION_RGBA
        if prim.IsA(UsdGeom.Gprim):
            UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*rgba[:3])])
    if collision:
        for target in [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Gprim)] or [prim]:
            UsdPhysics.CollisionAPI.Apply(target)
            if target.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(target).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return prim


def _mass(prim, b):
    "Mass, centre of mass and the principal inertia (eigen decomposition of the spec's tensor)."
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(b.mass_kg))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*(float(v) for v in b.com)))
    ixx, iyy, izz, ixy, ixz, iyz = b.inertia
    values, vectors = np.linalg.eigh(np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]))
    if np.linalg.det(vectors) < 0:
        vectors[:, 0] *= -1
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(v) for v in values)))
    api.CreatePrincipalAxesAttr(_quatf(hand_body.matrix_pose(np.block([[vectors, np.zeros((3, 1))],
                                                                       [np.zeros((1, 3)), np.ones((1, 1))]]))[1]))


def _joint(stage, joint):
    path = f"{ROOT}/joints/{joint.name}"
    cls = {"prismatic": UsdPhysics.PrismaticJoint, "revolute": UsdPhysics.RevoluteJoint,
           "fixed": UsdPhysics.FixedJoint}[joint.type]
    usd = cls.Define(stage, path)
    usd.CreateBody0Rel().SetTargets([Sdf.Path(f"{ROOT}/{joint.parent}")])
    usd.CreateBody1Rel().SetTargets([Sdf.Path(f"{ROOT}/{joint.child}")])
    usd.CreateLocalPos0Attr(Gf.Vec3f(*joint.pos0))
    usd.CreateLocalRot0Attr(_quatf(joint.rot0))
    usd.CreateLocalPos1Attr(Gf.Vec3f(*joint.pos1))
    usd.CreateLocalRot1Attr(_quatf(joint.rot1))
    if joint.type != "fixed":
        usd.CreateAxisAttr(joint.axis)
        if joint.limit is not None:
            scale = 1.0 if joint.type == "prismatic" else 180.0 / math.pi   # USD revolute limits are degrees
            usd.CreateLowerLimitAttr(float(joint.limit[0]) * scale)
            usd.CreateUpperLimitAttr(float(joint.limit[1]) * scale)
    return usd.GetPrim()


def author_pair(robot, path=None) -> str:
    """Write the pair of ``robot`` (a ``HandheldRobot``) to ``path`` (default :func:`usd_dir` / its ``usd_path``
    name) and return the path; an existing file of the same spec digest is reused."""
    spec = robot.spec
    path = Path(path) if path is not None else usd_dir() / Path(robot.usd_path).name
    if path.is_file():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bodies, joints = hand_body.layout(spec)
    poses = occupancy.link_poses(hand_body.occupancy_model(spec), {})
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    for b in bodies:
        prim = UsdGeom.Xform.Define(stage, f"{ROOT}/{b.name}").GetPrim()
        _place(prim, poses[b.name])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        _mass(prim, b)
        meshes_here = all(os.path.isfile(spec.mesh_path(s.mesh)) for s in b.visual if s.kind == "mesh") \
            if spec.mesh_root is not None else not any(s.kind == "mesh" for s in b.visual)   # per hand (sides)
        visuals = b.visual if b.visual and meshes_here else ()
        if b.visual and not meshes_here and b.visual_fallback != "collision":
            _mesh_path(spec, next(s for s in b.visual if s.kind == "mesh"))   # raises: names the variable
        for k, shape in enumerate(b.collision):
            _shape(stage, f"{ROOT}/{b.name}/collision_{k}", shape, spec, collision=True, visible=not visuals)
        for k, shape in enumerate(visuals):
            _shape(stage, f"{ROOT}/{b.name}/visual_{k}", shape, spec, collision=False, visible=True)
    UsdGeom.Scope.Define(stage, f"{ROOT}/joints")
    prims = {j.name: _joint(stage, j) for j in joints}
    for side in hand_body.SIDES:
        base = stage.GetPrimAtPath(f"{ROOT}/{hand_body.link_name(side, spec.base_link)}")
        fingers = [stage.GetPrimAtPath(f"{ROOT}/{hand_body.link_name(side, j.child)}")
                   for j in spec.jaw_joints_of(side).values()]
        for finger in fingers:   # the base link does not touch its own fingers; the fingers meet
            UsdPhysics.FilteredPairsAPI.Apply(base).CreateFilteredPairsRel().AddTarget(finger.GetPath())
        if spec.jaw.coupling == "mimic":
            left, right = (prims[hand_body.link_name(side, spec.jaw.joints[s].name)] for s in ("left", "right"))
            author_jaw_mimic(right, left, -mimic_ratio(spec), typed=False)
    stage.GetRootLayer().Export(str(path))
    return str(path)


def mimic_ratio(spec) -> float:
    "dq_right / dq_left over the jaw map's stroke (the mimic is linear: a linkage's map is approximated end to end)."
    first, last = spec.jaw.map[0], spec.jaw.map[-1]
    return (last[2] - first[2]) / (last[1] - first[1])
