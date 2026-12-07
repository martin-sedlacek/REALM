"""Does one SimReady prop come to rest on a triangle-mesh slab in bare Newton + MuJoCo-Warp? GPU.

    ./scripts/run_apptainer.sh python -u tooling/physics/newton_rest_probe.py food_produce_lime_b01 \
        food_can_tunaFish_a01 --variants legacy,auto,auto_nomass

No Isaac Lab: the asset (Newton SimReady variants, optionally the spawn collider rules of
``realm/sim/colliders.py``) is flattened and imported with ``ModelBuilder.add_usd``, dropped 2 cm onto
a static 3.5 cm triangle-mesh slab (the DROID desk top is one) and stepped 2 s at 480 Hz with Newton's
collision pipeline feeding MuJoCo-Warp, as the DROID preset does. Variants:

    legacy        the asset's Newton collider as shipped
    auto          ``apply_collider_rules`` (REALM_COLLIDER_RULES=auto)
    auto_nomass   auto, and the collider's authored mass / inertia / centre of mass removed
                  (Newton derives them from the collider at the material density)
    auto_com0     auto, the authored centre of mass moved to the body origin (diagnostic only)

Prints ``REST {...}`` per asset and variant: the lowest collider point above the slab top at the
end (m), its minimum over the run, the largest height reached, and whether the state went non-finite.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))   # run as a script path inside the container

#: The static slab: a square of this half width and this thickness, its top at z = 0.
SLAB_HALF_M, SLAB_THICKNESS_M = 0.5, 0.035
#: y offset of the desk variant from the drop point.
DESK_OFFSET_Y_M = 0.3
#: MuJoCo-Warp buffers and contact model of the probe (contacts come from Newton's collision pipeline).
SOLVER_OPTIONS = dict(use_mujoco_contacts=False, njmax=2000, nconmax=1000, cone="elliptic", impratio=10,
                      integrator="implicitfast")


def prepared_usd(package: str, variant: str, static: bool = False) -> tuple:
    "(flattened USD path, collider points in the body frame) of ``package`` under ``variant``."
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from realm.assets.catalog import Catalog
    from realm.sim import colliders as C
    from realm.sim.spawn_normalize import select_simready_variants

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    obj = UsdGeom.Xform.Define(stage, "/obj")
    obj.GetPrim().GetReferences().AddReference(Catalog.load().resolve_usd(package))
    stage.SetDefaultPrim(obj.GetPrim())
    select_simready_variants(obj.GetPrim(), "newton")
    bodies = [p for p in Usd.PrimRange(obj.GetPrim()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if static:                     # scenery (the desk): no rigid body, colliders on the static world
        paths = [p.GetPath() for p in Usd.PrimRange(obj.GetPrim(), Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        C._editable(obj.GetPrim(), paths)
        for path in paths:
            stage.GetPrimAtPath(path).RemoveAppliedSchema("PhysicsRigidBodyAPI")
        bodies = []
    if len(bodies) > 1:            # DROID's one-body spawner: the welded parts become one body at the root
        for p in Usd.PrimRange(obj.GetPrim()):
            if p.IsA(UsdPhysics.Joint):
                p.SetActive(False)
            elif p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.RemoveAppliedSchema("PhysicsRigidBodyAPI")
        UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
    if variant.startswith(("approx=", "hv=")):        # diagnostics: one approximation / hull-vertex cap
        from pxr import Sdf

        key, _, value = variant.partition("=")
        for p in list(C.mesh_colliders(obj.GetPrim())):
            C._editable(obj.GetPrim(), [p.GetPath()])
            p = stage.GetPrimAtPath(p.GetPath())
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr().Set(value if key == "approx" else "convexHull")
            if key == "hv":
                p.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int, custom=False).Set(int(value))
        print(f"    rules: {variant}", flush=True)
    elif variant != "legacy":
        os.environ[C.RULES_ENV] = "auto"
        print(f"    rules: {C.apply_collider_rules(obj.GetPrim(), engine='newton', static=static or None)}", flush=True)
    else:
        print(f"    rules: {C.newton_full_hulls(obj.GetPrim())} full hulls", flush=True)
    body = next((p for p in Usd.PrimRange(obj.GetPrim(), Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
    for p in Usd.PrimRange(obj.GetPrim()):
        if not (p.HasAPI(UsdPhysics.MassAPI) and p.IsA(UsdGeom.Mesh)):
            continue
        api = UsdPhysics.MassAPI(p)
        if variant == "auto_nomass":
            api.GetMassAttr().Set(0.0)
            api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            api.GetCenterOfMassAttr().Set(Gf.Vec3f(-float("inf"), -float("inf"), -float("inf")))
        if variant == "auto_com0":
            api.GetCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    xc = UsdGeom.XformCache()
    inv = np.linalg.inv(np.asarray(xc.GetLocalToWorldTransform(body or obj.GetPrim())))
    pts = []
    for p in C.mesh_colliders(obj.GetPrim()):
        v = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        m = np.asarray(xc.GetLocalToWorldTransform(p)) @ inv
        pts.append(v @ m[:3, :3] + m[3, :3])
    path = Path(tempfile.mkdtemp()) / f"{package}_{variant}.usda"
    stage.Flatten().Export(str(path))
    return str(path), np.concatenate(pts)


def run(package: str, variant: str, seconds: float, substeps_hz: int, slab: str = "mesh", tilt: float = 0.0,
        drop: float = 0.02, solref: float = 0.0) -> dict:
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo
    from scipy.spatial.transform import Rotation

    path, pts = prepared_usd(package, variant)
    b = newton.ModelBuilder()
    v = np.array([[x, y, z] for x in (-SLAB_HALF_M, SLAB_HALF_M) for y in (-SLAB_HALF_M, SLAB_HALF_M)
                  for z in (-SLAB_THICKNESS_M, 0.0)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = np.array([t for a, bb, c, d in quads for t in ((a, bb, c), (a, c, d))], np.int32)
    if slab.startswith("desk"):        # the DROID desk (catalogue desk_a01) as static scenery, top at z = 0
        desk, dpts = prepared_usd("desk_a01", "legacy" if slab == "desk_legacy" else "auto", static=True)
        b.add_usd(desk, xform=wp.transform((0.0, DESK_OFFSET_Y_M, -float(dpts[:, 2].max())), wp.quat_identity()))
    elif slab == "box":
        b.add_shape_box(body=-1, xform=wp.transform((0.0, 0.0, -SLAB_THICKNESS_M/2), wp.quat_identity()),
                        hx=SLAB_HALF_M, hy=SLAB_HALF_M, hz=SLAB_THICKNESS_M/2,
                        cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    else:
        b.add_shape_mesh(body=-1, mesh=newton.Mesh(v, tri.ravel(), compute_inertia=False),
                         cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        if slab == "convex":
            b.shape_type[-1] = newton.GeoType.CONVEX_MESH
    rot = Rotation.from_euler("x", tilt, degrees=True)        # lying down: tilt 90
    z0 = drop - float(rot.apply(pts)[:, 2].min())
    b.add_usd(path, xform=wp.transform((0.0, 0.0, z0), wp.quat(*rot.as_quat())))
    model = b.finalize()
    solver = SolverMuJoCo(model, **SOLVER_OPTIONS)
    if solref:                                  # DROID's contact time constant (scene_builder.NEWTON_GEOM_SOLREF)
        from realm.sim.presets import NEWTON_GEOM_SOLIMP

        for name, value in (("geom_solref", (solref, 1.0)), ("geom_solimp", NEWTON_GEOM_SOLIMP)):
            arr = getattr(solver.mjw_model, name)
            rows = arr.numpy()
            rows[..., :] = np.asarray(value, rows.dtype)
            arr.assign(rows)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    s0, s1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    dt = 1.0 / substeps_hz
    lows, peak, finite = [], -1.0, True
    for _ in range(int(seconds * substeps_hz)):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
        q = s0.body_q.numpy()[0]
        if not np.isfinite(q).all() or np.linalg.norm(q[3:]) == 0:
            finite = False
            break
        low = float((Rotation.from_quat(q[3:7]).apply(pts)[:, 2] + q[2]).min())
        lows.append(low)
        peak = max(peak, low)
    return dict(asset=package, variant=variant, finite=finite, end=round(lows[-1], 4) if lows else None,
                min=round(min(lows), 4) if lows else None, peak=round(peak, 4),
                mass=round(float(model.body_mass.numpy()[0]), 4),
                com=np.round(model.body_com.numpy()[0], 4).tolist(),
                shapes=np.bincount(model.shape_type.numpy()[model.shape_body.numpy() == 0]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packages", nargs="+")
    parser.add_argument("--variants", default="legacy,auto,auto_nomass,auto_com0")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--hz", type=int, default=480)
    parser.add_argument("--tilt", type=float, default=0.0, help="initial rotation about x (deg)")
    parser.add_argument("--drop", type=float, default=0.02, help="drop height of the lowest collider point (m)")
    parser.add_argument("--solref", type=float, default=0.0, help="geom contact time constant (s); 0 keeps MuJoCo's")
    parser.add_argument("--slab", default="mesh", choices=("mesh", "convex", "box", "desk", "desk_legacy"),
                        help="the static slab's shape")
    args = parser.parse_args()
    import warp as wp

    wp.init()
    for package in args.packages:
        for variant in args.variants.split(","):
            print(f"[rest] {package} {variant}", flush=True)
            try:
                result = run(package, variant, args.seconds, args.hz, args.slab, args.tilt, args.drop, args.solref)
                print("REST " + json.dumps(dict(result, slab=args.slab, tilt=args.tilt, drop=args.drop)), flush=True)
            except Exception as exc:  # noqa: BLE001 - the verdict must be printed
                traceback.print_exc()
                print("REST " + json.dumps(dict(asset=package, variant=variant, error=f"{type(exc).__name__}: {exc}"[:300])),
                      flush=True)


if __name__ == "__main__":
    main()
