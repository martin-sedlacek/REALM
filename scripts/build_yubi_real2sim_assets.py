"""Port YUBI-Real2Sim's task objects (airoa-org/yubi-real2sim c1d5d41) to REALM USD assets.

YUBI-Real2Sim's cup, plate, box, tape, pen and LAN cable are TRELLIS.2 meshes made by AIRoA from its own
photographs (huggingface.co/datasets/airoa-org/yubi-real2sim-assets, ``assets/trellis_cup_plate`` and
``assets/trellis_office``, Apache-2.0), sized, weighted and given contact by the repository's MJCF files
(``robosuite_env/assets/<object>.xml``: mesh scale, per-part density, friction). Each MJCF is compiled with
MuJoCo, so the scale, the CoACD collision parts, the mass and the frictions are the ones YUBI-Real2Sim
simulates, and its ``object`` body is written by ``write_usd``: the
textured visual mesh, convex-hull colliders with the sliding friction, the body's mass.

The meshes must sit where the MJCF files find them, under the checkout's ``robosuite_env/assets``
(YUBI-Real2Sim's installer copies them there; links work for this script):

    uv run --with mujoco --with usd-core --with pillow python scripts/build_yubi_real2sim_assets.py \\
        --repo /path/to/yubi-real2sim

Writes ``custom_assets/yubi_real2sim/yubi_real2sim_<object>.usd`` with its texture and PROVENANCE, the
rows (``yubi_real2sim_<object>``, naming their own file) in the object list ``realm/config/objects/objects.yaml``
(``realm.assets.registry_text.merge_entries``), and prints each object's extent and mass for the task files (a task
object's ``asset.mass``).
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np

REALM = Path(__file__).resolve().parents[1]
OBJECTS = ("cup", "plate", "box", "tape", "pen", "lan")
OUT = REALM / "custom_assets/yubi_real2sim"


def rotation(q):
    import mujoco

    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def texture_png(model, tex, path):
    from PIL import Image

    h, w, c = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
    pixels = model.tex_data[model.tex_adr[tex] : model.tex_adr[tex] + h * w * c].reshape(h, w, c)
    Image.fromarray(np.ascontiguousarray(pixels[..., :3])).save(path)


def physics_material(stage, physics, friction):
    "The body's physics material of a sliding friction (one per value)."
    from pxr import UsdPhysics, UsdShade

    if friction not in physics:
        material = UsdShade.Material.Define(stage, f"/object/physics/friction_{len(physics)}")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(friction)
        api.CreateDynamicFrictionAttr(friction)
        api.CreateRestitutionAttr(0.0)
        physics[friction] = material
    return physics[friction]


def write_usd(model, body, path, out):
    """One object body as USD in its body frame; returns (extent min, extent max, colliders, mass)."""
    import mujoco
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/object")
    stage.SetDefaultPrim(root.GetPrim())
    # a rigid body with the MJCF's mass: Isaac Lab's UsdFileCfg modifies the rigid-body and mass APIs a file
    # authors, it does not add them (spawning without failed: "No contact sensors added to the prim")
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(model.body_mass[body]))
    looks, physics, points_all, colliders = {}, {}, [], 0
    for g in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"geom {g}: YUBI-Real2Sim's objects are meshes only")
        mesh = model.geom_dataid[g]
        R, t = rotation(model.geom_quat[g]), model.geom_pos[g]
        verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]] @ R.T + t
        faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        points_all.append(verts)
        visual = model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
        prim = UsdGeom.Mesh.Define(stage, f"/object/{'visual' if visual else 'collision'}_{g}")
        prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        if visual:
            mat = model.geom_matid[g]
            rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
            tex = int(model.mat_texid[mat][mujoco.mjtTextureRole.mjTEXROLE_RGB]) if mat >= 0 else -1
            if tex >= 0 and model.mesh_texcoordnum[mesh]:
                adr = model.mesh_texcoordadr[mesh]
                uv = model.mesh_texcoord[adr : adr + model.mesh_texcoordnum[mesh]]
                idx = model.mesh_facetexcoord[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
                st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
                st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
                st.SetIndices(Vt.IntArray.FromNumpy(idx.astype(np.int32).ravel()))
            key = (tex, tuple(np.round(rgba, 4)))
            if key not in looks:
                look = UsdShade.Material.Define(stage, f"/object/looks/look_{len(looks)}")
                shader = UsdShade.Shader.Define(stage, f"{look.GetPath()}/shader")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
                if tex >= 0:
                    png = f"{path.stem}_tex{tex}.png"
                    texture_png(model, tex, out / png)
                    reader = UsdShade.Shader.Define(stage, f"{look.GetPath()}/st")
                    reader.CreateIdAttr("UsdPrimvarReader_float2")
                    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                    image = UsdShade.Shader.Define(stage, f"{look.GetPath()}/texture")
                    image.CreateIdAttr("UsdUVTexture")
                    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{png}")
                    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                    image.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, rgba[:3]), 1.0))
                    image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
                else:
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgba[:3])))
                look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                looks[key] = look
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(looks[key])
        else:
            colliders += 1
            UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(
                physics_material(stage, physics, float(model.geom_friction[g][0])),
                UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    pts = np.concatenate(points_all)
    return pts.min(0), pts.max(0), colliders, float(model.body_mass[body])


def main():
    import mujoco

    from realm.assets.registry_text import merge_entries

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, required=True, help="the yubi-real2sim checkout")
    args = parser.parse_args()
    commit = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    lines, registry = [], {}
    for name in OBJECTS:
        xml = args.repo / "robosuite_env/assets" / f"{name}.xml"
        model = mujoco.MjModel.from_xml_path(str(xml))
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
        path = OUT / f"yubi_real2sim_{name}.usd"
        low, high, colliders, mass = write_usd(model, body, path, OUT)
        size = high - low
        registry[path.stem] = dict(
            usd=f"${{REALM_REPO}}/custom_assets/yubi_real2sim/{path.name}", native_extent=[round(float(v), 5) for v in size],
            centre_offset=[round(float(v), 5) for v in (low + high) / 2], colliders=colliders,
            category=dict(lan="lan_cable").get(name, name), domain="unlisted",
            approximation=["convex hulls of YUBI-Real2Sim's CoACD collision parts"],
            license="Apache-2.0 (AI Robot Association; airoa-org/yubi-real2sim-assets)",
            source=f"airoa-org/yubi-real2sim {commit} robosuite_env/assets/{name}.xml")
        print(f"OBJECT {name} size {np.round(size, 4).tolist()} centre {np.round((low + high) / 2, 4).tolist()} "
              f"base_z {low[2]:.4f} mass {mass:.4f} kg colliders {colliders}", flush=True)
        if name == "box":  # YUBI-Real2Sim's own cavity of the box (tasks/success/box_pack.py), for rubric.yubi.cavity
            import sys

            sys.path.insert(0, str(args.repo))
            from robosuite_env.tasks.success.box_pack import _derive_box_cavity

            (lo, hi), _ = _derive_box_cavity(model, body, floor_cut_m=0.05)
            print(f"BOX_CAVITY lo {np.round(lo, 5).tolist()} hi {np.round(hi, 5).tolist()} (box_pack_floor_cut_m 0.05)",
                  flush=True)
        if name == "plate":  # YUBI-Real2Sim's plate disc (cup_on_plate.py _compute_plate_bbox): radial reach, floor
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            R_body, p_body = data.xmat[body].reshape(3, 3), data.xpos[body]
            radial, z_min = 0.0, np.inf
            for g in range(model.ngeom):
                if model.geom_bodyid[g] != body or not model.geom_contype[g] or model.geom_dataid[g] < 0:
                    continue
                m = model.geom_dataid[g]
                pts = model.mesh_vert[model.mesh_vertadr[m]: model.mesh_vertadr[m] + model.mesh_vertnum[m]]
                local = (data.geom_xpos[g] + pts @ data.geom_xmat[g].reshape(3, 3).T - p_body) @ R_body
                radial, z_min = max(radial, float(np.hypot(local[:, 0], local[:, 1]).max())), min(z_min, float(local[:, 2].min()))
            print(f"PLATE_DISC radial {radial:.5f} z_min {z_min:.5f}", flush=True)
        lines.append(f"{path.name}: from {xml.relative_to(args.repo)} (sha256 "
                     f"{hashlib.sha256(xml.read_bytes()).hexdigest()[:16]}), {colliders} convex parts, {mass:.4f} kg, "
                     f"extent {np.round(size, 4).tolist()} m")
    merge_entries(REALM / "realm/config/objects/objects.yaml", registry)
    (OUT / "PROVENANCE").write_text(
        f"YUBI-Real2Sim task objects: airoa-org/yubi-real2sim {commit} (Apache-2.0) MJCF, meshes from\n"
        "huggingface.co/datasets/airoa-org/yubi-real2sim-assets assets/trellis_cup_plate and assets/trellis_office\n"
        "(Apache-2.0, AI Robot Association; TRELLIS.2 meshes from AIRoA's photographs, CoACD collision parts).\n"
        "Written by scripts/build_yubi_real2sim_assets.py.\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
