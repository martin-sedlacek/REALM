"""Rebuild the stationary G1 assets with Isaac Lab's URDF converter.

Three stages: the sim URDF (locked joints welded, ``base_link`` root, eef frames, absolute mesh paths), Isaac
Lab's URDF import, and the REALM fix-ups on the imported USD (Dex1 masses and drives, arm dynamics, pad
friction, appearance, wrist cameras), flattened to realm/robots/g1/<robot>.usd and verified.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from realm.robots import g1_spec as g1
from tooling.common import ROOT

# The eef frames: negligible bodies welded to the gripper bases.
EEF_MASS = 1e-3
EEF_INERTIA = 1e-7
EEF_RPY = "0 1.5707963267948966 0"
PAD_FRICTION = 2.0  # Dex1 finger pads, combined with "max"
CAMERA_HORIZONTAL_APERTURE_MM = 20.955
CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT = 640, 480
CAMERA_CLIPPING_RANGE = (0.01, 1.0e7)
DEX1_FINGER_LINK = "{side}_dex1_finger_link_{i}"


def preprocess_urdf(robot, out_dir):
    "Write the sim URDF (welded joints, base_link root, eef frames, absolute mesh paths); return its path."
    src = g1.URDFS[robot]
    root = ET.parse(src).getroot()
    kin = g1.UrdfKinematics(src)
    old_root = kin.root
    for joint in root.findall("joint"):
        name = joint.get("name")
        if name in g1.LOCKED_JOINTS[robot]:
            value = g1.LOCKED_JOINTS[robot][name]
            assert value == 0.0, "non-zero lock values would have to be folded into the joint origin"
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics", "mimic"):
                for el in joint.findall(tag):
                    joint.remove(el)
        for tag in ("parent", "child"):
            el = joint.find(tag)
            if el.get("link") == old_root:
                el.set("link", "base_link")
    for link in root.findall("link"):
        if link.get("name") == old_root:
            link.set("name", "base_link")
        if link.get("name") in g1.VISUAL_ONLY_LINKS[robot]:
            for col in link.findall("collision"):
                link.remove(col)
        for mesh in link.iter("mesh"):
            mesh.set("filename", str((src.parent / mesh.get("filename")).resolve()))

    for side in g1.SIDES:
        eef = ET.SubElement(root, "link", name=f"{side}_eef_link")
        inertial = ET.SubElement(eef, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=str(EEF_MASS))
        ET.SubElement(inertial, "inertia", ixx=str(EEF_INERTIA), ixy="0", ixz="0", iyy=str(EEF_INERTIA), iyz="0",
                      izz=str(EEF_INERTIA))
        joint = ET.SubElement(root, "joint", name=f"{side}_eef_joint", type="fixed")
        ET.SubElement(joint, "parent", link=g1.DEX1_BASE_LINK.format(side=side))
        ET.SubElement(joint, "child", link=f"{side}_eef_link")
        ET.SubElement(joint, "origin", xyz=f"{g1.EEF_X} 0 0", rpy=EEF_RPY)

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{robot}.urdf"
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def import_urdf(robot, urdf_path):
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    # Isaac Lab 3.0.0: sim/converters/urdf_converter.py:57. VERIFY-IN-CONTAINER.
    return UrdfConverter(UrdfConverterCfg(
        asset_path=str(urdf_path), usd_dir=str(urdf_path.parent / "converted"), fix_base=True,
        merge_fixed_joints=False, make_instanceable=False, force_usd_conversion=True)).usd_path


def _set_xform(prim, pos, quat_xyzw):
    "Translate, orient and unit scale, in that op order (verify() checks the root's)."
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, pos)))
    x, y, z, w = map(float, quat_xyzw)
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))


def _rot_to_quat_xyzw(rot):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rot).as_quat()


def _preview_material(stage, path, rgb, roughness):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def author_appearance(stage, root, robot):
    "Bind G1_APPEARANCE materials to the links' visual geometry and add the wrist-camera housings."
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    rp = root.GetPath()
    looks = rp.AppendChild("Looks")
    materials = {name: _preview_material(stage, looks.AppendChild(f"g1_{name}"), rgb, rough)
                 for name, (rgb, rough) in g1.APPEARANCE_MATERIALS.items()}
    bound = {}
    for link_name, material_name in g1.appearance_by_link(robot).items():
        visuals = stage.GetPrimAtPath(rp.AppendPath(f"{link_name}/visuals"))
        if not visuals:
            continue
        for prim in Usd.PrimRange(visuals):
            if prim.IsA(UsdGeom.Gprim) and not prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[material_name],
                                                             UsdShade.Tokens.strongerThanDescendants)
                bound[material_name] = bound.get(material_name, 0) + 1
    w, d, h = g1.WRIST_CAMERA_HOUSING_SIZE
    x, y, z = g1.wrist_camera_spec(robot)["position"]
    for side in g1.SIDES:
        housing = rp.AppendPath(f"{g1.DEX1_BASE_LINK.format(side=side)}/visuals/wrist_camera_housing")
        cube = UsdGeom.Cube.Define(stage, housing)
        cube.CreateSizeAttr(1.0)
        _set_xform(cube.GetPrim(), (x - d / 2, y, z), (0.0, 0.0, 0.0, 1.0))
        UsdGeom.Xformable(cube).GetOrderedXformOps()[2].Set(Gf.Vec3d(d, w, h))  # scale op: unit cube -> housing
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(materials["black"],
                                                               UsdShade.Tokens.strongerThanDescendants)
    return bound


def postprocess(robot, src_usd, out_usd):
    "Fix up the converter's import for REALM and write a flattened single-file USD. Returns a report dict."
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(src_usd))
    root = stage.GetDefaultPrim()
    rp = root.GetPath()
    report = {}

    removed = []
    for link in root.GetChildren():
        group = link.GetChild("collisions")
        if group and not group.GetChildren():
            removed.append(link.GetName())
            stage.RemovePrim(group.GetPath())
    report["empty_collision_groups_removed"] = removed

    for side in g1.SIDES:
        for joint in g1.finger_joint_names(side):
            prim = stage.GetPrimAtPath(rp.AppendPath(f"joints/{joint}"))
            assert prim, f"missing finger joint {joint}"
            prim.GetAttribute("drive:linear:physics:maxForce").Set(g1.DEX1_FINGER_MAX_FORCE)
            prim.GetAttribute("physxJoint:maxJointVelocity").Set(g1.DEX1_FINGER_MAX_VELOCITY)
        # The gripper keeps its total mass: the base takes what the fingers do not, its inertia scaled with it.
        fingers = [stage.GetPrimAtPath(rp.AppendChild(DEX1_FINGER_LINK.format(side=side, i=i))) for i in (1, 2)]
        base = stage.GetPrimAtPath(rp.AppendChild(g1.DEX1_BASE_LINK.format(side=side)))
        finger_mass = sum(f.GetAttribute("physics:mass").Get() for f in fingers)
        old = base.GetAttribute("physics:mass").Get()
        new = g1.DEX1_TOTAL_MASS - finger_mass
        base.GetAttribute("physics:mass").Set(new)
        inertia = base.GetAttribute("physics:diagonalInertia")
        if inertia and inertia.Get() is not None:
            inertia.Set(Gf.Vec3f(*(float(v) for v in np.array(inertia.Get()) * new / old)))
        report[f"{side}_dex1_base_mass"] = (old, new)

    drive_types = 0
    for prim in Usd.PrimRange(root):
        for axis in ("angular", "linear"):
            attr = prim.GetAttribute(f"drive:{axis}:physics:type")
            if attr and attr.Get() is not None:
                attr.Set("force")
                drive_types += 1
    report["drives_set_to_force"] = drive_types

    rig = g1.robot_rig(robot)
    for side in g1.SIDES:
        for joint, armature, friction in zip(g1.arm_joint_names(side), rig["arm_armature"], rig["arm_friction"]):
            prim = stage.GetPrimAtPath(rp.AppendPath(f"joints/{joint}"))
            prim.AddAppliedSchema("PhysxJointAPI")
            prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(float(armature))
            if friction > 0:
                prim.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(float(friction))
    report["arm_dynamics"] = rig["dynamics_fit"] or "nominal"

    for link in root.GetChildren():
        if link.HasAPI(UsdPhysics.RigidBodyAPI):
            link.AddAppliedSchema("PhysxRigidBodyAPI")
            link.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)

    mat_path = rp.AppendPath("Looks/dex1_pad_physics")
    material = UsdShade.Material.Define(stage, mat_path)
    mat_prim = material.GetPrim()
    UsdPhysics.MaterialAPI.Apply(mat_prim)
    mat_prim.GetAttribute("physics:staticFriction").Set(PAD_FRICTION)
    mat_prim.GetAttribute("physics:dynamicFriction").Set(PAD_FRICTION)
    mat_prim.GetAttribute("physics:restitution").Set(0.0)
    mat_prim.AddAppliedSchema("PhysxMaterialAPI")
    mat_prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")
    for side in g1.SIDES:
        for i in (1, 2):
            link = stage.GetPrimAtPath(rp.AppendChild(DEX1_FINGER_LINK.format(side=side, i=i)))
            UsdShade.MaterialBindingAPI.Apply(link).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")

    report["materials"] = author_appearance(stage, root, robot)

    spec = g1.wrist_camera_spec(robot)
    rot_usd = g1.wrist_camera_rotation_opencv(spec["pitch_down_deg"], spec.get("yaw_left_deg", 0.0)) @ g1.CV_TO_USD
    quat = _rot_to_quat_xyzw(rot_usd)
    aperture = CAMERA_HORIZONTAL_APERTURE_MM
    for side in g1.SIDES:
        cam = UsdGeom.Camera.Define(stage, rp.AppendPath(f"{g1.DEX1_BASE_LINK.format(side=side)}/wrist_camera"))
        _set_xform(cam.GetPrim(), spec["position"], quat)
        width, _ = spec["image_size"]
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(aperture * CAMERA_IMAGE_HEIGHT / CAMERA_IMAGE_WIDTH)
        cam.CreateFocalLengthAttr(spec["fx"] * aperture / width)  # fx in pixels -> mm on this aperture
        cam.CreateClippingRangeAttr(Gf.Vec2f(*CAMERA_CLIPPING_RANGE))

    for path in ("/physicsScene", "/PhysicsScene"):
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    ops = [op.GetOpName() for op in UsdGeom.Xformable(root).GetOrderedXformOps()]
    assert ops == ["xformOp:translate", "xformOp:orient", "xformOp:scale"], ops

    out_usd.parent.mkdir(parents=True, exist_ok=True)
    stage.Flatten().Export(str(out_usd))
    return report


def verify(out_usd, robot="g1d"):
    "Re-open the export and check what the runtime's loader relies on; returns a list of problems."
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(out_usd))
    root = stage.GetDefaultPrim()
    problems = []
    if root.GetName() != robot:
        problems.append(f"default prim {root.GetName()} != {robot}")
    links = {c.GetName() for c in root.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)}
    for side in g1.SIDES:
        base = g1.DEX1_BASE_LINK.format(side=side)
        for name in [base, f"{side}_eef_link", *(j.replace("_joint", "_link") for j in g1.arm_joint_names(side))]:
            if name not in links:
                problems.append(f"link {name} is not a direct rigid child of the default prim")
        if not stage.GetPrimAtPath(root.GetPath().AppendPath(f"{base}/wrist_camera")):
            problems.append(f"{side} wrist camera missing")
        eef = stage.GetPrimAtPath(root.GetPath().AppendChild(f"{side}_eef_link"))
        if eef and eef.GetChildren():
            problems.append(f"{side}_eef_link has children {[c.GetName() for c in eef.GetChildren()]}")
    movable = []
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            movable.append(prim.GetName())
            drive = "angular" if prim.IsA(UsdPhysics.RevoluteJoint) else "linear"
            if not (prim.GetAttribute(f"drive:{drive}:physics:maxForce").Get() or 0) > 0:
                problems.append(f"{prim.GetName()}: drive maxForce is not positive")
            if prim.GetAttribute(f"drive:{drive}:physics:type").Get() != "force":
                problems.append(f"{prim.GetName()}: drive type is not 'force'")
    expected = {j for side in g1.SIDES for j in g1.arm_joint_names(side) + g1.finger_joint_names(side)}
    if set(movable) != expected:
        problems.append(f"movable joints {sorted(set(movable) ^ expected)} differ from the 18 arm/finger joints")
    roots = [p.GetName() for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if roots != ["base_link"]:
        problems.append(f"articulation root(s) {roots}, expected base_link")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=sorted(g1.URDFS), default="g1d")
    parser.add_argument("--work", type=Path, default=ROOT / "tmp" / "g1_build")
    parser.add_argument("--import-only", action="store_true", help="Stop after URDF conversion.")
    parser.add_argument("--postprocess-only", action="store_true",
                        help="Reuse the last import and redo only the fix-ups; host-side works too "
                        "(`uv run --with usd-core`), given --source.")
    parser.add_argument("--source", type=Path, help="The imported USD used by --postprocess-only.")
    parser.add_argument("--out", type=Path, help="Output USD (default: realm/robots/g1/<robot>.usd).")
    args = parser.parse_args()

    urdf = preprocess_urdf(args.robot, args.work / args.robot)
    print(f"[build_g1_usd] sim URDF: {urdf}")
    if not args.postprocess_only:
        usd_path = import_urdf(args.robot, urdf)
        print(f"[build_g1_usd] converted: {usd_path}")
        if args.import_only:
            return
    else:
        if args.source is None:
            parser.error("--postprocess-only requires --source")
        usd_path = args.source
    out = args.out or g1.ASSETS / f"{args.robot}.usd"
    report = postprocess(args.robot, usd_path, out)
    for key, value in report.items():
        print(f"[build_g1_usd] {key}: {value}")
    problems = verify(out, args.robot)
    print(f"[build_g1_usd] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if problems:
        print("[build_g1_usd] PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("[build_g1_usd] verify: OK")


if __name__ == "__main__":
    main()
