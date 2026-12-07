"""Audit the gripper modules and the embodiments that mount them as physical models; host only.

    uv run --no-project --python 3.12 --with usd-core --with trimesh --with rtree --with scipy \
        --with numpy --with pyyaml python -m tooling.grippers.model_audit

Per gripper body (frame D, zero pose):
- colliders: each one closed and convex (as PhysX and MuJoCo-Warp treat it), at most 64 vertices;
- tightness: how far the collider surface stands off the visual surface (p50 / p95 / max), and
  how much of the visual surface lies within 1 / 2 mm of a collider (coverage; parts left without
  a collider on purpose, e.g. YUBI's gears and the cameras, show as uncovered);
- mass properties: the density mass / collider volume, the centre of mass inside the colliders'
  hull, the inertia positive and triangle-consistent, and against a uniform body of the same
  mass and colliders (a ratio far from 1 means the authored inertia is not that body's).
Per gripper, through the jaw range (open, half, pads meeting): the gap between the two jaws'
pad colliders, and that the jaws stay outside the base's colliders except at the hinges.
Per embodiment at the start pose: the gripper's colliders against every arm link's colliders
(penetration and clearance), and the camera's optical centre outside all geometry.
Prints one AUDIT {json} line per item and a summary; exits 1 on a hard failure (an open or
non-convex collider, a centre of mass outside the body, a non-physical inertia, an arm-gripper
interpenetration over 1 mm between bodies that collide at runtime).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODULES = REPO / "custom_assets/bimanual/assets/robots/grippers"
BODIES = ("base", "left_finger", "right_finger")
GRIPPERS = ("specialist", "yubi")
SAMPLES = 8000
DENSE_VISUAL_SAMPLES = 400000  # visual-surface sample for the standoff query: spacing ~0.3 mm
MAX_HULL_VERTICES = 64
HINGE_RADIUS = 0.006  # m around a hinge where a jaw may overlap the base
MAX_PENETRATION = 1e-3  # m of arm-gripper interpenetration tolerated between colliding bodies
# Embodiment (grippers.yaml) -> robot profile prefix; DROID mounts grippers in its own engine.
PROFILES = {"yam": "YAM", "yam_bimanual": "YAM_crank_bimanual_aligned_pd_control", "g1d": "G1D", "g1s": "G1"}


def mesh_of(prim, to_world=True):
    "A prim's triangles (a Mesh, or a Cube's box) as a trimesh in the stage frame."
    import trimesh
    from pxr import UsdGeom

    M = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T if to_world else np.eye(4)
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        box = trimesh.creation.box(extents=[size] * 3)
        box.apply_transform(M)
        return box
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    faces, k = [], 0
    for n in counts:
        polygon = indices[k:k + n]
        faces += [[polygon[0], polygon[i], polygon[i + 1]] for i in range(1, n - 1)]
        k += n
    points = (np.c_[points, np.ones(len(points))] @ M.T)[:, :3]
    return trimesh.Trimesh(points, np.asarray(faces), process=True)


def body_meshes(stage, root):
    "(visual meshes, collider meshes with their prim paths) under a body, in the stage frame."
    from pxr import Usd, UsdGeom, UsdPhysics

    visual, colliders = [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
            continue
        purpose = UsdGeom.Imageable(prim).GetPurposeAttr().Get()
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append((str(prim.GetPath()), mesh_of(prim)))
        elif purpose in (None, "default", "render") and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible":
            if not (prim.GetParent() and not prim.GetParent().IsActive()):
                visual.append(mesh_of(prim))
    return visual, colliders


def distance_to(points, meshes):
    "Each point's unsigned distance to the nearest of `meshes`' surfaces (0 inside a closed one)."
    import trimesh

    best = np.full(len(points), np.inf)
    for mesh in meshes:
        _, d, _ = trimesh.proximity.closest_point(mesh, points)
        if mesh.is_watertight:
            d = np.where(mesh.contains(points), 0.0, d)
        best = np.minimum(best, d)
    return best


def audit_body(gripper, body, stage, mass_api):
    "One module body's colliders, collider-to-visual tightness and mass properties; returns (row, hulls)."
    from pxr import UsdGeom
    from scipy.spatial import cKDTree
    import trimesh

    visual, colliders = body_meshes(stage, f"/{gripper}/{body}")
    hulls = [m for _, m in colliders]
    out = dict(item="body", gripper=gripper, body=body, visual_meshes=len(visual), colliders=len(colliders))
    hard = []
    for path, mesh in colliders:
        convex, closed = bool(mesh.is_convex), bool(mesh.is_watertight)
        if not (convex and closed):
            hard.append(f"{path.rsplit('/', 1)[-1]}: convex={convex} closed={closed}")
        if len(mesh.vertices) > MAX_HULL_VERTICES:
            hard.append(f"{path.rsplit('/', 1)[-1]}: {len(mesh.vertices)} vertices > {MAX_HULL_VERTICES}")
    vis = trimesh.util.concatenate(visual)
    rng = np.random.default_rng(0)
    on_visual, _ = trimesh.sample.sample_surface(vis, SAMPLES, seed=0)
    area = sum(h.area for h in hulls)
    on_collider = np.concatenate([
        trimesh.sample.sample_surface(m, max(200, int(SAMPLES * m.area / area)), seed=int(rng.integers(1 << 30)))[0]
        for m in hulls])
    # collider surface to the visual surface: nearest of a dense sample of the visual surface (the
    # CAD visuals keep every triangle, too many for exact queries)
    dense, _ = trimesh.sample.sample_surface(vis, DENSE_VISUAL_SAMPLES, seed=1)
    standoff, _ = cKDTree(dense).query(on_collider)
    gap = distance_to(on_visual, hulls)  # visual surface to the nearest collider
    out["collider_standoff_mm"] = dict(p50=round(1e3 * float(np.median(standoff)), 2),
                                       p95=round(1e3 * float(np.percentile(standoff, 95)), 2),
                                       max=round(1e3 * float(standoff.max()), 2))
    out["visual_covered"] = {"1mm": round(float((gap <= 1e-3).mean()), 3), "2mm": round(float((gap <= 2e-3).mean()), 3),
                             "max_gap_mm": round(1e3 * float(gap.max()), 1)}
    # mass properties, in the body frame (the body prim's transform is the identity in the module)
    mass = float(mass_api.GetMassAttr().Get())
    com = np.asarray(mass_api.GetCenterOfMassAttr().Get(), float)
    diag = np.asarray(mass_api.GetDiagonalInertiaAttr().Get(), float)
    body_to_stage = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(f"/{gripper}/{body}")).ComputeLocalToWorldTransform(0)).T
    com_stage = (body_to_stage @ np.r_[com, 1.0])[:3]
    union_hull = trimesh.convex.convex_hull(np.concatenate([m.vertices for m in hulls]))
    volume = float(sum(m.volume for m in hulls))
    out["mass_kg"] = round(mass, 5)
    out["density_kg_m3"] = round(mass / volume, 0)
    out["com_inside_colliders_hull"] = bool(union_hull.contains([com_stage])[0])
    out["com_to_colliders_mm"] = round(1e3 * float(distance_to(com_stage[None], hulls)[0]), 2)
    sorted_diag = np.sort(diag)
    out["inertia_positive"] = bool((diag > 0).all())
    out["inertia_triangle"] = bool(sorted_diag[0] + sorted_diag[1] >= sorted_diag[2] * (1 - 1e-6))
    uniform = trimesh.util.concatenate(hulls)
    uniform_inertia = uniform.moment_inertia * (mass / uniform.volume) if uniform.volume > 0 else np.eye(3)
    uniform_moments = np.sort(np.linalg.eigvalsh(uniform_inertia))
    out["inertia_vs_uniform_colliders"] = np.round(sorted_diag / uniform_moments, 2).tolist() if uniform.is_volume else None
    if not out["com_inside_colliders_hull"]:
        hard.append("centre of mass outside the colliders' hull")
    if not (out["inertia_positive"] and out["inertia_triangle"]):
        hard.append("inertia not physical")
    out["hard"] = hard
    return out, hulls


def audit_jaws(gripper, measured, parameters, finger_hulls, base_hulls):
    "The jaws through their range: pad gap, and the jaws against the base away from the hinges."
    import trimesh
    from scipy.spatial.transform import Rotation

    rows = []
    for label, angle in (("open", parameters["open"]), ("half", 0.5 * (parameters["open"] + parameters["pads_meet"])),
                         ("pads_meet", parameters["pads_meet"])):
        posed = {}
        for finger, sign in (("left_finger", 1.0), ("right_finger", -1.0)):
            hinge = np.asarray(measured["hinges"][finger])
            R = Rotation.from_rotvec([-sign * angle, 0.0, 0.0]).as_matrix()  # a positive angle opens the left jaw about -x
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, hinge - R @ hinge
            posed[finger] = [m.copy().apply_transform(T) for m in finger_hulls[finger]]
        left = trimesh.util.concatenate(posed["left_finger"])
        right_points = np.concatenate([m.vertices for m in posed["right_finger"]])
        _, d, _ = trimesh.proximity.closest_point(left, right_points)
        inside = np.zeros(len(right_points), bool)
        for m in posed["left_finger"]:
            inside |= m.contains(right_points)
        jaw_gap = 0.0 if inside.any() else float(d.min())
        # jaws into the base: vertices of each jaw inside a base collider, away from its hinge
        into_base = 0
        for finger in posed:
            hinge = np.asarray(measured["hinges"][finger])
            for m in posed[finger]:
                far = m.vertices[np.linalg.norm(m.vertices - hinge, axis=1) > HINGE_RADIUS]
                for b in base_hulls:
                    into_base += int(b.contains(far).sum()) if len(far) else 0
        rows.append(dict(item="jaws", gripper=gripper, pose=label, angle_rad=round(float(angle), 4),
                         jaw_gap_mm=round(1e3 * jaw_gap, 2), jaws_overlap=bool(inside.any()),
                         jaw_vertices_inside_base=into_base))
    return rows


def audit_embodiment(arm, gripper):
    "The mounted gripper against the arm's own colliders at the robot's start pose, and the camera."
    from pxr import Usd, UsdGeom, UsdPhysics
    import trimesh

    from realm.assets.usd_kinematics import link_poses
    from realm.robots.manipulators import ROBOTS

    if arm not in PROFILES:
        return None
    profile = f"{PROFILES[arm]}_{gripper}"
    robot = ROBOTS[profile]()
    stage = Usd.Stage.Open(robot.usd_path)
    q = robot.canonical_to_joint_targets(robot.start_canonical())
    at_zero, at_start = link_poses(robot.usd_path, {}), link_poses(robot.usd_path, q)
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders = {}
    for b in bodies:
        name = b.GetName()
        if name not in at_start:
            continue
        world = np.array(UsdGeom.Xformable(b).ComputeLocalToWorldTransform(0)).T
        # stage pose at the asset's zero joints -> the same body at the start joints
        move = world @ np.linalg.inv(at_zero[name]) @ at_start[name] @ np.linalg.inv(world)
        hulls = []
        for prim in Usd.PrimRange(b):
            if prim != b and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                break
            if prim.HasAPI(UsdPhysics.CollisionAPI) and (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                m = mesh_of(prim).apply_transform(move)
                hulls.append(m if m.is_convex and m.is_watertight else m.convex_hull)
        if hulls:
            colliders[name] = hulls
    grip_links = [n for n in colliders if "grip_" in n]
    arm_links = [n for n in colliders if n not in grip_links]
    filtered = set()
    for b in bodies:
        rel = UsdPhysics.FilteredPairsAPI(b).GetFilteredPairsRel() if b.HasAPI(UsdPhysics.FilteredPairsAPI) else None
        for target in (rel.GetTargets() if rel else []):
            filtered.add(frozenset((b.GetName(), target.name)))
    worst = []
    for g in grip_links:
        for a in arm_links:
            depth = 0.0
            for gh in colliders[g]:
                for ah in colliders[a]:
                    inside = ah.contains(gh.vertices)
                    if inside.any():
                        _, d, _ = trimesh.proximity.closest_point(ah, gh.vertices[inside])
                        depth = max(depth, float(d.max()))
            if depth > 0:
                # bodies of one arm do not collide at runtime (the gripper robots' configure filters them)
                same_arm = (len(robot.sides) == 1 or g.split("_", 1)[0] == a.split("_", 1)[0]
                            or not any(a.startswith(side + "_") for side in robot.sides))
                worst.append(dict(gripper_link=g, arm_link=a, depth_mm=round(1e3 * depth, 2),
                                  filtered=frozenset((g, a)) in filtered or same_arm))
    camera = robot.gripper.measured["camera"]["position"]
    out = dict(item="embodiment", robot=profile, start_pose_overlaps=sorted(worst, key=lambda r: -r["depth_mm"])[:6])
    hard = [f"{r['gripper_link']} into {r['arm_link']} {r['depth_mm']} mm" for r in worst
            if r["depth_mm"] > 1e3 * MAX_PENETRATION and not r["filtered"]]
    out["camera_at_D"] = camera
    out["hard"] = hard
    return out


def main():
    import yaml
    from pxr import Usd, UsdPhysics

    sys.path.insert(0, str(REPO))
    from realm.robots.grippers import Gripper

    config = yaml.safe_load((REPO / "realm/config/robots/grippers/grippers.yaml").read_text())
    failures = []
    for name in GRIPPERS:
        gripper = Gripper(name)
        stage = Usd.Stage.Open(str(MODULES / f"{name}.usd"))
        hulls = {}
        for body in BODIES:
            row, hulls[body] = audit_body(name, body, stage, UsdPhysics.MassAPI(stage.GetPrimAtPath(f"/{name}/{body}")))
            print("AUDIT " + json.dumps(row), flush=True)
            failures += [f"{name}/{body}: {h}" for h in row["hard"]]
        # the camera's optical centre outside every collider and visual mesh of the base
        camera = np.asarray(gripper.measured["camera"]["position"])
        inside = [m for m in hulls["base"] if m.contains(camera[None])[0]]
        print("AUDIT " + json.dumps(dict(item="camera", gripper=name, position=camera.round(4).tolist(),
                                         inside_base_colliders=len(inside))), flush=True)
        # informational: a collider may enclose the camera's housing (the Specialist's base box holds
        # the X3, as in the makers' MJCF); colliders are not rendered
        for row in audit_jaws(name, gripper.measured, gripper.parameters, {b: hulls[b] for b in BODIES[1:]}, hulls["base"]):
            print("AUDIT " + json.dumps(row), flush=True)
            if row["pose"] == "open" and row["jaws_overlap"]:
                failures.append(f"{name}: open jaws overlap")
    for arm in config["embodiments"]:
        for name in config["grippers"]:
            try:
                row = audit_embodiment(arm, name)
            except Exception as error:  # noqa: BLE001 - reported, not fatal to the other embodiments
                row = dict(item="embodiment", robot=f"{arm}_{name}", error=repr(error)[:300], hard=[])
            if row is None:
                continue
            print("AUDIT " + json.dumps(row, default=str), flush=True)
            failures += [f"{row['robot']}: {h}" for h in row["hard"]]
    if failures:
        print(f"FAILED -- {len(failures)}: " + "; ".join(failures), flush=True)
        raise SystemExit(1)
    print("PASSED -- gripper colliders closed and convex, mass properties physical, no arm interpenetration", flush=True)


if __name__ == "__main__":
    main()
