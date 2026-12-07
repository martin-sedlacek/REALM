"""Derive the shipped support colliders: ``realm/sim/colliders/derived/support_<key>.npz`` and ``supports.json``.

Every robot definition's ``support`` is composed as a build composes it (its SimReady physics variant, at the scale
``mounting_desk_spec`` gives it, ``support_frame``), decomposed from scratch (single-threaded CoACD in a child
process), fitted, and saved under its :func:`realm.sim.colliders.newton_coacd.support_key`. A build then loads the
file instead of decomposing (``support_hulls``). Rerun after changing a support rule, a support asset or the base
height, and commit the files. Container (pxr, coacd and the asset tree):

    ./scripts/run_apptainer.sh python tooling/physics/derive_support_colliders.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

from realm.robots.definition import list_definitions, load_definition
from realm.sim.colliders.ladder import precise_min_depth
from realm.sim.colliders.newton_coacd import (SUPPORT_DERIVED_DIR, geometry_digest, save_support, support_decomposition,
                                              support_frame, support_hash, support_key, support_params)

MANIFEST = os.path.join(SUPPORT_DERIVED_DIR, "supports.json")


def supports() -> dict:
    "{package: (rule, base height)} of every robot definition's support; one rule and height per package."
    out = {}
    for name in list_definitions():
        definition = load_definition(name)
        if definition.support is None:
            continue
        rule, height = definition.support, definition.base_height
        seen = out.setdefault(rule["package"], (rule, height))
        if seen != (rule, height):
            raise ValueError(f"{name}: support {rule['package']} with another rule or base height than {seen}")
    return out


def compose_support(package: str, base_height: float, catalog, engine: str):
    """(mesh in ``support_frame`` metres, frame scale, desk scale) of ``package``'s one mesh collider, composed with
    ``engine``'s SimReady variants at the scale ``mounting_desk_spec`` gives it (floor at 0)."""
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    from realm.environments.spec import RobotSpec
    from realm.sim.colliders import local_geometry, mesh_colliders
    from realm.sim.scene_plan import mounting_desk_spec
    from realm.sim.spawn_rules import SIMREADY_VARIANTS

    robot = RobotSpec("droid", position=[0.0, 0.0, 0.0], orientation=Rotation.identity().as_quat().tolist())
    spec = mounting_desk_spec(robot, base_height, catalog.get(package), package, 0.0)
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/Support", "Xform")
    prim.GetReferences().AddReference(catalog.resolve_usd(package))
    for name, value in SIMREADY_VARIANTS[engine].items():
        for p in Usd.PrimRange(prim):
            if name in p.GetVariantSets().GetNames():
                p.GetVariantSets().GetVariantSet(name).SetVariantSelection(value)
    UsdGeom.Xformable(prim).AddScaleOp().Set(tuple(float(s) for s in spec.scale))
    (part,) = list(mesh_colliders(prim))
    _, faces = local_geometry(part)
    points, scale = support_frame(UsdGeom.Mesh(part).GetPointsAttr().Get(), np.linalg.norm(
        np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(part))[:3, :3], axis=1))
    mesh = SimpleNamespace(vertices=points, indices=np.asarray(faces, int).reshape(-1))
    return mesh, scale, [float(s) for s in spec.scale]


def file_sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main() -> int:
    from realm.assets.catalog import Catalog
    from realm.sim.colliders.coacd_run import run_coacd

    catalog = Catalog.load()
    os.makedirs(SUPPORT_DERIVED_DIR, exist_ok=True)
    depth = precise_min_depth("newton")
    manifest = {}
    for package, (rule, height) in sorted(supports().items()):
        (mesh, scale, desk_scale), other = (compose_support(package, height, catalog, e) for e in ("physx", "newton"))
        if geometry_digest(mesh) != geometry_digest(other[0]) or list(scale) != list(other[1]):
            raise ValueError(f"{package}: the PhysX and Newton variants give different collider geometry")
        key = support_key(mesh, rule, depth, scale)
        groups = support_decomposition(run_coacd, mesh, rule, depth, scale)
        pieces = [piece for _, fitted in groups for piece in fitted]
        path = os.path.join(SUPPORT_DERIVED_DIR, f"support_{key}.npz")
        save_support(path, groups)
        usd = catalog.resolve_usd(package)
        manifest[package] = dict(
            key=key, geometry=geometry_digest(mesh), params=support_params(rule, depth, scale),
            desk_scale=desk_scale, source_pieces=len(groups), pieces=len(pieces),
            vertices=int(sum(len(v) for v, _ in pieces)), hash=support_hash(pieces), bytes=os.path.getsize(path),
            asset=dict(usd=os.path.relpath(usd, catalog.package_dir(package)), sha256=file_sha256(usd)))
        print(f"{package}: {len(groups)} pieces -> {len(pieces)} fitted, hash {support_hash(pieces)}, "
              f"{os.path.basename(path)} {os.path.getsize(path)} bytes", flush=True)
    keep = {f"support_{entry['key']}.npz" for entry in manifest.values()}
    for stale in glob.glob(os.path.join(SUPPORT_DERIVED_DIR, "support_*.npz")):
        if os.path.basename(stale) not in keep:
            os.remove(stale)
    with open(MANIFEST, "w") as handle:
        json.dump(manifest, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
