"""Measure a robot's visible volume from its USD: one box per rigid link in the link frame, plus
the joint tree that poses the links. Needs pxr (container); the result is host data.

    python -m tooling.robots.measure_occupancy [--out realm/robots/occupancy] [NAME ...]

The planners use the result (``realm.robots.occupancy``) to decide, before any simulation, whether
a camera is inside or behind the robot. Nothing is tuned by hand: every number is read from the
asset, and the file records the asset's hash. Re-run after changing a robot asset.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from tooling.common import write_json

ROOT = Path(__file__).resolve().parents[2]
#: Edge of the cubes that record where a link's surface is (link frame, metres).
CELL_M = 0.02


def sources():
    """{occupancy name: (usd path, variant selections)} for every registered robot."""
    from realm.robots.definition import load_definition
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()
    from realm.robots.occupancy import droid_occupancy_name, shared_occupancy_name

    out = {}
    for make in ROBOTS.values():
        robot = make()
        out[shared_occupancy_name(robot)] = (robot.usd_path, {})
    try:
        definition = load_definition("droid")
    except Exception as exc:              # the Nucleus asset pack is not installed
        print(f"skip droid: {exc}")
    else:
        out[droid_occupancy_name(definition)] = (definition.expanded_usd_path(), dict(definition.variants))
    return out


def fan(counts, indices):
    """Triangle vertex indices (T, 3) of a polygon mesh, each face fanned from its first vertex."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    out = []
    for size in np.unique(counts):
        if size < 3:
            continue
        first = starts[counts == size]
        for k in range(1, size - 1):
            out.append(np.stack([indices[first], indices[first + k], indices[first + k + 1]], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), int)


def box_triangles(lower, upper):
    corner = lambda i: np.where([(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1], upper, lower)  # noqa: E731
    quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return np.array([[corner(q[0]), corner(q[a]), corner(q[a + 1])] for q in quads for a in (1, 2)])


def triangle_points(triangles):
    """Points covering triangles (T, 3, 3) at no more than half a cell apart."""
    if not len(triangles):
        return np.zeros((0, 3))
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(axis=1)
    steps = np.maximum(1, np.ceil(edges / (CELL_M / 2)).astype(int))
    out = []
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        weights = np.stack([i[keep], j[keep], n - i[keep] - j[keep]], 1) / n
        out.append(np.einsum("wk,tkd->twd", weights, triangles[steps == n]).reshape(-1, 3))
    return np.concatenate(out)


def measure(usd_path, variants):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    for name, selection in variants.items():
        root.GetVariantSets().GetVariantSet(name).SetVariantSelection(selection)
    everything = Usd.PrimRange(root, Usd.TraverseInstanceProxies())
    bodies = [prim for prim in everything if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    names = [prim.GetName() for prim in bodies]
    assert len(set(names)) == len(names), f"{usd_path}: duplicate link names"
    body_paths = {prim.GetPath() for prim in bodies}
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                              useExtentsHint=False)
    transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    links = {}
    for body in bodies:
        lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
        surface = []
        iterator = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
        for prim in iterator:
            if prim != body and prim.GetPath() in body_paths:
                iterator.PruneChildren()          # a nested link owns its own geometry
                continue
            if not prim.IsA(UsdGeom.Gprim):
                continue
            imageable = UsdGeom.Imageable(prim)
            if (imageable.ComputeVisibility() == UsdGeom.Tokens.invisible
                    or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)):
                continue
            box = cache.ComputeRelativeBound(prim, body).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            lower, upper = np.minimum(lower, box.GetMin()), np.maximum(upper, box.GetMax())
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), float)
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
                matrix = np.asarray(transforms.ComputeRelativeTransform(prim, body)[0], float)   # row vectors
                surface.append(triangle_points((points @ matrix[:3, :3] + matrix[3, :3])[fan(counts, indices)]))
            else:                                  # an analytic shape: its bound's faces
                surface.append(triangle_points(box_triangles(np.asarray(box.GetMin()), np.asarray(box.GetMax()))))
        if not np.isfinite(lower).all():
            links[body.GetName()] = None
            continue
        cells = np.unique(np.floor(np.concatenate(surface) / CELL_M).astype(int), axis=0)
        links[body.GetName()] = dict(lower=[round(float(v), 5) for v in lower],
                                     upper=[round(float(v), 5) for v in upper],
                                     cells=cells.ravel().tolist())
    joints = []
    for prim in everything:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parents or not children or stage.GetPrimAtPath(parents[0]).GetName() not in links:
            continue
        kind = ("fixed" if prim.IsA(UsdPhysics.FixedJoint) else "revolute" if prim.IsA(UsdPhysics.RevoluteJoint)
                else "prismatic" if prim.IsA(UsdPhysics.PrismaticJoint) else None)
        assert kind, f"{prim.GetPath()}: unsupported joint type {prim.GetTypeName()}"
        if prim.GetAttribute("physics:excludeFromArticulation").Get():
            continue                               # a loop closure, not part of the tree
        rot0, rot1 = joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()
        joints.append(dict(
            name=prim.GetName(), path=str(prim.GetPath().MakeRelativePath(root.GetPath())), type=kind,
            axis=None if kind == "fixed" else str(prim.GetAttribute("physics:axis").Get()),
            parent=stage.GetPrimAtPath(parents[0]).GetName(), child=stage.GetPrimAtPath(children[0]).GetName(),
            pos0=[float(v) for v in joint.GetLocalPos0Attr().Get()],
            rot0=[*(float(v) for v in rot0.GetImaginary()), float(rot0.GetReal())],
            pos1=[float(v) for v in joint.GetLocalPos1Attr().Get()],
            rot1=[*(float(v) for v in rot1.GetImaginary()), float(rot1.GetReal())]))
    children = [joint["child"] for joint in joints]
    assert len(set(children)) == len(children), f"{usd_path}: a link has two parent joints"
    return dict(links=links, joints=joints)


def main():
    from realm.robots.occupancy import DIRECTORY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    for name, (usd_path, variants) in sorted(sources().items()):
        if args.names and name not in args.names:
            continue
        data = dict(asset=Path(usd_path).name, variants=variants, cell_m=CELL_M,
                    sha256=hashlib.sha256(Path(usd_path).read_bytes()).hexdigest(), **measure(usd_path, variants))
        write_json(args.out/f"{name}.json", data, indent=None, separators=(",", ":"))
        print(name, usd_path, len(data["links"]), "links", len(data["joints"]), "joints", flush=True)


if __name__ == "__main__":
    main()
