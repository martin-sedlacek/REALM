"""pxr readers of the USD file an object spawn references (container pxr or usd-core; no Isaac Lab)."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from realm.environments.spec import ObjectSpec
from realm.assets.catalog import expand_path
from realm.sim.object_rules import IDENTITY_XYZW, _pose_xyzw
from realm.sim.wrapper_usd import resolve as resolve_wrapper


def _plain(value):
    """A USD value as plain Python, the same under every OpenUSD build: arrays and vectors as lists, numbers as
    Python floats / ints, asset paths as their authored path, anything else as its string."""
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return float(value)
    if hasattr(value, "path") and hasattr(value, "resolvedPath"):        # Sdf.AssetPath
        return value.path
    if isinstance(value, str) or not hasattr(value, "__len__"):
        try:
            return float(value)
        except (TypeError, ValueError):
            return str(value)
    return [_plain(v) for v in value]


def usd_content(path) -> dict:
    """What a USD file says, independent of the order its prims and properties are written in: layer metadata and
    {prim path: (type, applied schemas, {property: value, connections or targets})}. Needs pxr."""
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(path)), Usd.Stage.LoadNone)
    out = {"": [str(stage.GetRootLayer().pseudoRoot.GetInfo(k)) for k in ("defaultPrim", "upAxis", "metersPerUnit")]}
    for prim in stage.TraverseAll():
        props = {}
        for prop in prim.GetAuthoredProperties():
            if isinstance(prop, Usd.Attribute):
                props[prop.GetName()] = [str(prop.GetTypeName()), _plain(prop.Get()), str(prop.GetConnections()),
                                         str(prop.GetMetadata("interpolation")), str(prop.GetVariability())]
            else:
                props[prop.GetName()] = ["rel", str(prop.GetTargets())]
        out[str(prim.GetPath())] = [str(prim.GetTypeName()), str(prim.GetAppliedSchemas()), props]
    return out


def content_sha256(path) -> str:
    "SHA-256 of :func:`usd_content` (canonical JSON)."
    return hashlib.sha256(json.dumps(usd_content(path), sort_keys=True).encode()).hexdigest()


def usd_path_of(spec: ObjectSpec, catalog) -> str:
    """The file an object spawns from: a SimReady package's root USD, an object-list row's wrapper in the axes its
    ``native_extent`` (the wrapper's extent, kept when a perturbation rescales the box) gives, else its path."""
    if spec.kind == "simready":
        return catalog.resolve_usd(spec.asset)
    return resolve_wrapper(expand_path(spec.usd_path), spec.native_extent or spec.bounding_box)


def _open_default_prim(path: str):
    "(stage, default prim) of the USD file ``path``; the prim is falsy when the file names none."
    stage = Usd.Stage.Open(path)
    if stage is None:
        raise FileNotFoundError(f"cannot open USD {path}")
    return stage, stage.GetDefaultPrim()


def _relative_pose(prim, root, cache) -> tuple:
    "The pose (:func:`_pose_xyzw`) of ``prim`` in ``root``'s frame."
    m = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(root).GetInverse()
    return _pose_xyzw(m.ExtractTranslation(), m.ExtractRotationQuat())


@lru_cache(maxsize=64)
def inspect_usd(path: str) -> dict:
    """Rigid-body sub-paths, joints (raw USD limits: degrees for revolute) and root link pose of a USD asset."""
    stage, root = _open_default_prim(path)
    if not root:
        root = stage.GetPseudoRoot()
    root_path = root.GetPath().pathString.rstrip("/")
    bodies, joints, body_prims, children = [], [], [], set()
    for prim in Usd.PrimRange(root):
        if prim == root:
            continue
        path_str = prim.GetPath().pathString
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(path_str[len(root_path):])
            body_prims.append(prim)
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            lower = prim.GetAttribute("physics:lowerLimit").Get()
            upper = prim.GetAttribute("physics:upperLimit").Get()
            kind = "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else "prismatic"
            joints.append((prim.GetName(), kind, lower, upper))
            children.update(t.name for t in UsdPhysics.Joint(prim).GetBody1Rel().GetTargets())
    cache = UsdGeom.XformCache()
    root_link = next((_relative_pose(prim, root, cache) for prim in body_prims if prim.GetName() not in children),
                     None)
    return {"bodies": bodies, "joints": joints, "root_link": root_link}


@lru_cache(maxsize=None)
def body_offset_of(path: str, variants: tuple = ()) -> tuple | None:
    """Pose of the one rigid body below a file's default prim at scale 1, or None (rigid_object.py:1004-1009, Newton :1066)."""
    stage, root = _open_default_prim(path)
    if not root or root.HasAPI(UsdPhysics.RigidBodyAPI):
        return None
    sets = root.GetVariantSets()
    # In the session layer: authoring on the shared root layer recomposes the live scene (PhysX loses body transforms).
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for name, choice in variants:
            if sets.HasVariantSet(name):
                sets.GetVariantSet(name).SetVariantSelection(choice)
    bodies = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1:
        return None
    offset = _relative_pose(bodies[0], root, UsdGeom.XformCache())
    if max(abs(v) for v in offset[0]) < 1e-9 and abs(abs(offset[1][3]) - 1.0) < 1e-9:
        return None
    return offset


def _usd_body_paths_factory(catalog):
    def paths(spec: ObjectSpec) -> list:
        if spec.kind != "usd":
            return []
        return [p.lstrip("/") for p in inspect_usd(usd_path_of(spec, catalog))["bodies"]]
    return paths


def _body_count_factory(catalog):
    def count(spec: ObjectSpec) -> int:
        if spec.kind == "primitive":
            return 1
        if spec.kind == "simready":
            return int(catalog.get(spec.asset).bodies)
        return max(1, len(inspect_usd(usd_path_of(spec, catalog))["bodies"]))
    return count


@lru_cache(maxsize=64)
def root_xform_of(path: str) -> tuple:
    """((tx, ty, tz), (qx, qy, qz, qw)) authored on a file's default prim, which Isaac Lab replaces (transforms.py:41)."""
    _, root = _open_default_prim(path)
    if not root or not root.IsA(UsdGeom.Xformable):
        return ((0.0, 0.0, 0.0), IDENTITY_XYZW)
    tf = Gf.Transform(UsdGeom.Xformable(root).GetLocalTransformation())
    return _pose_xyzw(tf.GetTranslation(), tf.GetRotation().GetQuat())


def effective_origin_offset(spec: ObjectSpec, catalog):
    """``spec.native_origin_offset`` (file frame) -> the spawned prim's frame at scale 1: R_root^-1 (c_file - t_root)."""
    if spec.native_origin_offset is None or spec.kind == "primitive":
        return spec.native_origin_offset
    t_root, q_root = root_xform_of(usd_path_of(spec, catalog))
    if np.allclose(t_root, 0.0) and np.allclose(q_root, IDENTITY_XYZW):
        return list(spec.native_origin_offset)
    local = Rotation.from_quat(q_root).inv().apply(np.asarray(spec.native_origin_offset, float) - np.asarray(t_root, float))
    return [float(v) for v in local]
