"""Port an ABC simulator task (amazon-far/abc, abc_sim) to REALM: its objects as USD, its layout as a task.

Runs in ABC's own environment, from the ABC checkout, with usd-core added:

    cd /path/to/abc && uv run --no-sync --with usd-core python /path/to/REALM_v2/scripts/build_abc_scene.py \
        --task put_plastic_bottles_in_bin [--seed K]

ABC's environment is reset with its own randomizer (``abc_sim.make_env``, ``reset(seed, randomize=True)``)
and its compiled MuJoCo model is read back, so the layout is the one ABC's evaluation draws for that seed (0: the
task; another seed: ``ABC/seeds/<task>_s<seed>``, outside the task catalog, its assets named for the seed, since the
randomizer rescales the same mesh from seed to seed). Each task object body is written in its body frame: visual geoms (contype = conaffinity = 0) as
meshes with their UVs and texture, collision geoms as convex-hull colliders with the geom's sliding
friction, all with ABC's mesh scale applied (MuJoCo stores scaled, re-centred vertices and the geom pose
that places them). REALM places an asset's root at its ``xy_torso`` / ``centre_z_above_table`` with its
``orientation_torso_xyzw``, so the body pose goes over as it is; REALM's torso is the YAM mount, ABC's
arm-base midpoint (0.2525, 0, 0.76) in ABC's world (realm/robots/yam.py ``torso_in_base``; the top camera
agrees to 1 cm), on REALM's shared table (the crank YAM's mount puts the arm bases at ABC's height over it). Writes ``custom_assets/abc/<task>/*.usd`` with PROVENANCE, their rows in the object list
``realm/config/objects/objects.yaml`` (rows naming their own file, ``usd``; ``realm.assets.registry_text.merge_entries``) and
``realm/config/tasks/ABC/<task>.yaml``.

Colours: abc_sim's rgba (and texels) are display values; the USD colours are their linear values (``usd_rgb``), the
textures read as sRGB. The task's table is the real cell's tabletop (``REAL_TABLE``), not abc_sim's white one.

The task scores with ABC's own evaluator (``abc_sim.task_eval``, the task spec's ``evaluator_name``): its
geometry, measured by the evaluator itself on this layout (the bin's cone, each bottle's mass centre and reach, the
rack's extent, the tree's hang band), is written as the task's ``rubric.success`` (``realm.environments.ladder.
TaskSuccess``) in REALM's object frames. ABC's evaluators read the free joint's body, REALM's object is the body under
it that carries the geoms, so each point, axis and region moves through that body's pose in its joint body.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REALM = Path(__file__).resolve().parents[1]
TORSO = (0.2525, 0.0, 0.76)  # ABC world: the midpoint of the two arm bases (yam_*_scene.xml)
TABLE_TOP, TABLE_X = 0.75, (0.3025, 0.8975)  # abc_sim's play table (world): its top, its front and back edges
# The ported tasks: the container the movers go into, abc_sim's fixed props, REALM's task type and nouns. REALM's
# ladders (realm/config/tasks/task_progressions.yaml) give their progress; their last stage is ABC's evaluator
# (success_block).
# table: the real cell's tabletop (linear RGB), versor-tech/versor-abc-sim's reconstruction of ABC-130k: the
# diffuseColor of /World/Looks/preusd_room_table, its most common value over the task's scenes (put_plastic_bottles_in_bin
# 96 of 200, load_plates_into_dish_rack 89 of 198, turn_mug_right_side_up 158 of 272; the rest within 0.05). Versor's
# colours are linear: its abc_sim bin is abc_sim's rgba 0.1 0.1 0.25 through the sRGB EOTF (0.0100 0.0100 0.0509).
# hang_mug_on_mug_rack has no versor scene and takes the mug cell's.
REAL_TABLE = {"put_plastic_bottles_in_bin": (0.3564, 0.3544, 0.2788), "load_plates_into_dish_rack": (0.3103, 0.308, 0.2407),
              "turn_mug_right_side_up": (0.3295, 0.3127, 0.2447)}
PORTS = {
    "put_plastic_bottles_in_bin": dict(target="bin_container", task_type="put_all", nouns=("plastic bottles", "bin", "Put"),
                                       table=REAL_TABLE["put_plastic_bottles_in_bin"]),
    "load_plates_into_dish_rack": dict(target="dish_rack_0", task_type="put_all", nouns=("plates", "dish rack", "Load"),
                                       table=REAL_TABLE["load_plates_into_dish_rack"]),
    "turn_mug_right_side_up": dict(fixed=["tray"], task_type="upright", nouns=("mug", "", "Turn"),
                                   table=REAL_TABLE["turn_mug_right_side_up"]),
    "hang_mug_on_mug_rack": dict(fixed=["mug_tree"], target="mug_tree", task_type="hang", nouns=("mug", "mug rack", "Hang"),
                                 table=REAL_TABLE["turn_mug_right_side_up"]),
}
RUBRICS = {
    "put_all": dict(place_check="inside", lift_requires_grasp=True),
    "upright": dict(lift_requires_grasp=True),
    "hang": dict(move_close_to="aabb", lift_requires_grasp=True),
}
#: Decimals of the success geometry (m): a micrometre, below abc_sim's float32 evaluation.
DECIMALS = 6


def _pose(pos, mat):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(mat, float).reshape(3, 3), np.asarray(pos, float)
    return T


def _qpos_pose(data, adr):
    "A free joint's world pose from qpos (position, then wxyz)."
    import mujoco

    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(data.qpos[adr + 3 : adr + 7], float))
    return _pose(data.qpos[adr : adr + 3], mat)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotation(q):
    import mujoco

    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def usd_rgb(rgba):
    """A MuJoCo rgba's RGB as a USD colour: MuJoCo shades with the values as given (display, sRGB values), a USD
    Color3f (displayColor, UsdPreviewSurface diffuseColor, a UsdUVTexture's scale) is linear, so the sRGB EOTF goes
    between. Alpha is a coverage, not a colour: it stays as given."""
    from realm.sim.camera_rules import srgb_to_linear

    return [float(v) for v in srgb_to_linear(np.clip(np.asarray(rgba[:3], float), 0.0, 1.0))]


def _r(values):
    return [round(float(v), DECIMALS) + 0.0 for v in np.ravel(values)]


def _in_body(data, body, ref):
    "Body ``ref``'s frame in body ``body``'s: (R, t), a point x_ref is R @ x_ref + t in ``body``'s frame."
    Rb, Rr = data.xmat[body].reshape(3, 3), data.xmat[ref].reshape(3, 3)
    return Rb.T @ Rr, Rb.T @ (data.xpos[ref] - data.xpos[body])


def _frame(data, body, ref):
    "Body ``ref``'s frame as a ``rubric.success`` region frame in body ``body``'s (empty when they coincide)."
    from scipy.spatial.transform import Rotation

    R, t = _in_body(data, body, ref)
    frame = {}
    if np.abs(t).max() > 10.0 ** -DECIMALS:
        frame["position"] = _r(t)
    if np.abs(R - np.eye(3)).max() > 1e-9:
        frame["orientation_xyzw"] = _r(Rotation.from_matrix(R).as_quat())
    return {"frame": frame} if frame else {}


def success_block(spec, evaluator, model, data, realm_names):
    """ABC's evaluator ``spec.evaluator_name`` as a ``rubric.success``, measured by the bound ``evaluator`` on this
    layout; ``realm_names``: an ABC root body's name -> (REALM object, its body: the root or the geom body under it)."""
    import mujoco

    def body(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

    def ref(abc_name):
        "(REALM object, its body, R and t of ABC's body ``abc_name`` in it)."
        realm, b = realm_names[abc_name]
        return realm, b, *_in_body(data, b, body(abc_name))

    entries, kind = [], spec.evaluator_name
    if kind == "put_bottles_in_bin":  # abc_sim/task_eval/bottles.py PutBottlesInBinEvaluator
        bin_name, bin_body, _, _ = ref("bin_container")
        (bottom, top), radius = _r([evaluator._bin_bottom_y, evaluator._bin_top_y]), _r(
            [evaluator._bin_radius_bottom, evaluator._bin_radius_top])
        for bottle, centre, reach in zip(evaluator.bottle_names, evaluator._bottle_center_offsets,
                                         evaluator._bottle_reaches):
            name, _, R, t = ref(bottle)  # the mass centre: in the joint body's frame, as the evaluator measures it
            entries.append(dict(object=name, point=_r(R @ centre + t), inside=dict(
                target=bin_name, **_frame(data, bin_body, body("bin_container")),
                frustum=dict(axis=1, bottom=bottom, top=top, radius=radius, above_top=_r([reach])[0]))))
    elif kind == "dishrack_plates_in_rack":  # abc_sim/task_eval/dishrack.py DishrackEvaluator
        rack, rack_body, _, _ = ref("dishrack")
        hx, hy = evaluator._rack_half_extents(data)
        m = evaluator.margin_m
        box = [_r([-hx - m, -hy - m, evaluator.height_min_m]), _r([hx + m, hy + m, evaluator.height_max_m])]
        for index in evaluator.plate_indices:
            plate = "plate" if index == 0 else f"plate_{index}"
            name, _, R, t = ref(plate)
            entries.append(dict(object=name, point=_r(t), inside=dict(
                target=rack, **_frame(data, rack_body, body("dishrack")), box=box),
                tilt=dict(axis=_r(R[:, 2]), abs_max=evaluator.upright_normal_z_max),
                target_contact=True, no_finger_contact=True))
    elif kind == "mug_flip_upright":  # abc_sim/task_eval/mugs.py MugFlipUprightEvaluator
        for mug in evaluator.mug_names:
            name, _, R, t = ref(mug)
            entries.append(dict(object=name, point=_r(t), tilt=dict(axis=_r(R[:, 2]), min=evaluator.upright_z_min),
                                rise=evaluator.max_lift_m))
    elif kind == "mug_on_rack":  # abc_sim/task_eval/mug_tree.py MugOnRackEvaluator
        tree, tree_body, R, t = ref(evaluator._tree_body_name)
        # the trunk axis: the mean collision vertex (any pose); the band: its world z extent over the tree's origin,
        # which a yaw leaves as it is
        origin_z = data.xpos[body(evaluator._tree_body_name)][2]
        cylinder = dict(axis=_r(R @ evaluator._tree_local_vertices.mean(axis=0) + t), radius=evaluator.hang_radius_m,
                        z=_r([evaluator._hang_z_lo - origin_z, evaluator._hang_z_hi - origin_z]))
        for mug in evaluator.mug_names:
            name, _, _, t = ref(mug)
            entries.append(dict(object=name, point=_r(t), inside=dict(target=tree, cylinder=cylinder)))
    else:
        raise SystemExit(f"{spec.name}: no REALM form of ABC's evaluator {kind!r}")
    return dict(source=f"abc_sim task_eval {kind}", all=entries)


def object_bodies(model, data):
    "The task's movable objects: bodies with geoms under a free joint, resting on or above the table."
    bodies = []
    for b in range(1, model.nbody):
        root = model.body_rootid[b]
        free = model.body_jntnum[root] and model.jnt_type[model.body_jntadr[root]] == 0
        on_table = data.xpos[b][2] > TABLE_TOP - 0.02 and TABLE_X[0] - 0.1 < data.xpos[b][0] < TABLE_X[1] + 0.1
        if free and model.body_geomnum[b] and on_table:
            bodies.append(b)
    return bodies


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


def primitive(stage, model, g, physics, index):
    """A box, sphere, capsule or cylinder geom as the matching USD shape at its geom pose: a collider, or
    with the geom's colour when visual. Returns its corner points for the extent."""
    import mujoco
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    kind, size = model.geom_type[g], model.geom_size[g]
    visual = model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
    path = f"/object/{'visual' if visual else 'collision'}_{g}"
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        prim, half = UsdGeom.Cube.Define(stage, path), size
        prim.CreateSizeAttr(2.0)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        prim, half = UsdGeom.Sphere.Define(stage, path), np.full(3, size[0])
        prim.CreateRadiusAttr(float(size[0]))
    elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        cls = UsdGeom.Capsule if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else UsdGeom.Cylinder
        prim = cls.Define(stage, path)
        prim.CreateRadiusAttr(float(size[0]))
        prim.CreateHeightAttr(float(2 * size[1]))
        prim.CreateAxisAttr("Z")
        half = np.array([size[0], size[0], size[1] + (size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
    else:
        raise ValueError(f"geom {g} of {model.body(model.geom_bodyid[g]).name}: unsupported type {kind}")
    xform = UsdGeom.XformCommonAPI(prim)
    w, x, y, z = model.geom_quat[g]
    xform.SetTranslate(Gf.Vec3d(*map(float, model.geom_pos[g])))
    rotation_op = prim.AddOrientOp()
    rotation_op.Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        prim.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if visual:
        rgba = model.mat_rgba[model.geom_matid[g]] if model.geom_matid[g] >= 0 else model.geom_rgba[g]
        prim.CreateDisplayColorAttr([Gf.Vec3f(*usd_rgb(rgba))])
    else:
        UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(
            physics_material(stage, physics, float(model.geom_friction[g][0])), UsdShade.Tokens.weakerThanDescendants, "physics")
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    from scipy.spatial.transform import Rotation

    return corners @ Rotation.from_quat([x, y, z, w]).as_matrix().T + model.geom_pos[g]


#: abc_sim body name fragments -> the object list's category (first match).
ABC_CATEGORIES = (("bin_container", "bin"), ("bottle", "plastic_bottle"), ("dish_rack", "dish_rack"), ("plate", "plate"),
                  ("mug_tree", "mug_tree"), ("tray", "tray"), ("mug", "mug"))


def abc_category(body):
    "The object-list category of abc_sim body ``body``."
    return next(c for fragment, c in ABC_CATEGORIES if fragment in body)


def write_usd(model, body, path, out):
    """One object body as USD in its body frame; returns (extent min, extent max, colliders, mass)."""
    import mujoco
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/object")
    stage.SetDefaultPrim(root.GetPrim())
    # a rigid body with ABC's mass: Isaac Lab's UsdFileCfg modifies the rigid-body and mass APIs a file
    # authors, it does not add them (spawning without failed: "No contact sensors added to the prim")
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(model.body_mass[body]))
    looks, physics, points_all, colliders = {}, {}, [], 0
    for g in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            points_all.append(primitive(stage, model, g, physics, colliders))
            colliders += int(model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)
            continue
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
                    # MuJoCo's texels are display values like its rgba: decoded as sRGB, scaled by the linear rgba
                    image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                    image.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*usd_rgb(rgba), 1.0))
                    image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
                else:
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*usd_rgb(rgba)))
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="put_plastic_bottles_in_bin")
    ap.add_argument("--seed", type=int, default=0, help="abc_sim's randomizer seed (module docstring)")
    ap.add_argument("--export", nargs="+", metavar="BODY",
                    help="only write these bodies' assets (fixed ones too, e.g. mug_tree), no task: for REALM tasks "
                         "that combine ABC props with REALM's own")
    args = ap.parse_args()

    import abc_sim
    import yaml

    sys.path.insert(0, str(REALM))
    from realm.assets.registry_text import merge_entries

    spec = abc_sim.get_task_spec(args.task)
    env = abc_sim.make_env(task=spec.env_task, render_cameras=False)
    env.reset(seed=args.seed, randomize=True)
    model, data = env.unwrapped.model, env.unwrapped.data
    abc_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = json.loads(Path("cache/abc_dit_xl_200k_model.json").read_text()) if Path("cache/abc_dit_xl_200k_model.json").exists() else {}
    prompt = meta.get("sim_prompt_map", {}).get(spec.name) or f"sim {spec.prompt}"

    out = REALM / "custom_assets/abc" / spec.name
    out.mkdir(parents=True, exist_ok=True)
    registry_path = REALM / "realm/config/objects/objects.yaml"
    registry = {}
    realm_names = {}  # ABC root body -> (REALM object, its body), for success_block
    objects, provenance = [], [f"{spec.name}: amazon-far/abc {abc_commit} abc_sim (Apache-2.0, as versor-tech/versor-abc-sim",
                                f"  redistributes them), layout of abc_sim.make_env(task={spec.env_task!r}).reset(seed={args.seed}, randomize=True)", ""]
    port = PORTS.get(spec.name, {})
    suffix = f"_s{args.seed}" if args.seed else ""
    if not args.export and not port:
        raise SystemExit(f"{spec.name}: not in PORTS (its target, fixed props and REALM task type); --export writes assets only")
    fixed = set(port.get("fixed", ()))
    bodies = ([model.body(name).id for name in args.export] if args.export
              else object_bodies(model, data) + [model.body(name).id for name in sorted(fixed)])
    for body in bodies:
        name = model.body(body).name.replace("_object", "")
        realm_names[model.body(model.body_rootid[body]).name] = (name, body)
        key = f"abc_{spec.name}{suffix}_{name}"
        usd_name = f"{key}.usd"
        lo, hi, colliders, mass = write_usd(model, body, out / usd_name, out)
        extent, centre = hi - lo, (hi + lo) / 2
        # one row per file (abc_sim's randomizer rescales a mesh per seed: the file names the source mesh's scene)
        registry[key] = dict(
            usd=f"${{REALM_REPO}}/custom_assets/abc/{spec.name}/{usd_name}", native_extent=[round(float(v), 5) for v in extent],
            centre_offset=[round(float(v), 5) for v in centre], colliders=colliders,
            approximation=["convex hulls of abc_sim's collision meshes"], category=abc_category(model.body(body).name),
            domain="unlisted", license="Apache-2.0 (amazon-far/abc abc_sim; redistributed in versor-tech/versor-abc-sim)",
            source=f"amazon-far/abc {abc_commit} abc_sim body {model.body(body).name} ({key})")
        p, (w, x, y, z) = data.xpos[body], data.xquat[body]
        objects.append(dict(name=name, role="main", **({"fixed_base": True} if model.body(body).name in fixed else {}),
                            asset=dict(source="registry", key=key, mass=round(mass, 4)),   # abc_sim's mass, authored
                            bounding_box=[round(float(v), 5) for v in extent],
                            xy_torso=[round(float(p[0] - TORSO[0]), 5), round(float(p[1] - TORSO[1]), 5)],
                            orientation_torso_xyzw=[round(float(v), 6) for v in (x, y, z, w)],
                            centre_z_above_table=round(float(p[2] - TABLE_TOP), 5)))
        digest = hashlib.sha256((out / usd_name).read_bytes()).hexdigest()
        provenance.append(f"{usd_name}: body {model.body(body).name}, {colliders} colliders, {mass:.4f} kg, sha256 {digest}")
    merge_entries(registry_path, registry)  # each entry at its sorted place, the rest of the file untouched
    (out / f"PROVENANCE{suffix}").write_text("\n".join(provenance) + "\n")
    if args.export:
        for o in objects:
            print(f"{o['name']}: xy_torso {o['xy_torso']} quat_xyzw {o['orientation_torso_xyzw']} "
                  f"centre_z_above_table {o['centre_z_above_table']} bounding_box {o['bounding_box']}")
        return
    target = port.get("target", "").replace("_object", "")
    # the container's body name carries its mesh on some seeds (dish_rack_0_dish_rack_7): the port names its prefix
    target = next((o["name"] for o in objects if target and (o["name"] == target or o["name"].startswith(target + "_"))),
                  target)
    props = [o for o in objects if o["name"] == target or o.get("fixed_base")]
    for o in props:
        o["role"] = "target" if o["name"] == target else "distractor"
    movers = [o for o in objects if o not in props]
    for o in movers[1:]:
        o["role"] = "distractor"
    rubric = dict(RUBRICS[port["task_type"]])
    if port["task_type"] == "put_all":  # every mover in the container
        rubric["placements"] = [[o["name"], target] for o in movers]
    rubric["success"] = success_block(spec, env.unwrapped._task_evaluator, model, data, realm_names)
    noun, place, verb = port["nouns"]
    task = dict(
        name=spec.name + suffix, suite="ABC",
        source=f"amazon-far/abc {abc_commit} abc_sim task {spec.name} (scene {spec.env_task}), seed {args.seed}",
        task_type=port["task_type"], prompt=prompt, nouns=dict(object=noun, target=place, verb=verb), rubric=rubric,
        objects=objects, prompt_variants={}, scene=dict(table_rgba=[*port["table"], 1.0]))
    task_path = REALM / "realm/config/tasks/ABC" / ("seeds/" if args.seed else "") / f"{spec.name}{suffix}.yaml"
    task_path.parent.mkdir(exist_ok=True)
    header = (f"# ABC's {spec.name} (amazon-far/abc {abc_commit}, abc_sim), written by scripts/build_abc_scene.py: its objects,\n"
              f"# the layout its randomizer draws for seed {args.seed}, relative to ABC's arm bases, and the prompt the ABC-DiT\n"
              f"# multi-task checkpoint trained this scene under. Run it on the crank YAM (ABC's arm and cell). The table\n"
              f"# top is the real cell's colour (versor-tech/versor-abc-sim; scripts/build_abc_scene.py REAL_TABLE).\n")

    class Plain(yaml.SafeDumper):  # no anchors for repeated values
        def ignore_aliases(self, data):
            return True

    task_path.write_text(header + yaml.dump(task, Dumper=Plain, sort_keys=False, width=110))
    print(f"wrote {len(objects)} objects to {out}, {task_path}")


if __name__ == "__main__":
    main()
