"""Build the swappable gripper modules and the embodiment layers that mount them; host only.

    uv run --no-project --python 3.12 --with usd-core --with mujoco==3.3.7 --with trimesh --with coacd \
        --with rtree --with networkx --with shapely --with mapbox-earcut \
        --with moms-apriltag --with scipy --with pyyaml --with numpy \
        python tooling/assets/build_gripper_usds.py --sources DIR

DIR holds the pinned source checkouts: ``spec/specialist_description`` (56985a8) and
``yubi/yubi-hw`` (dd8bd13) with its gripper STEP assembly converted to
``render/yubi_cad/YUBI_Gripper_Assy_Dynamixel_ver2.glb`` (cascadio, tol_linear 0.06 mm).

Outputs:
    custom_assets/bimanual/assets/robots/grippers/{specialist,yubi}.usd
        one gripper each: base and two finger bodies in frame D, hinges, masses, colliders and
        materials (realm/config/robots/grippers/grippers.yaml); PROVENANCE beside them records source
        commits and input hashes. They sit in the shared asset tree so that staging it
        (scripts/prepare_assets.sh) keeps the G1 layers' references valid.
    realm/robots/grippers/measured.json
        masses, hinges, grasp point, camera pose and file hashes
    <arm>_<gripper>.usda beside each arm USD
        a layer that references the arm, deactivates its stock gripper and attaches the module
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "realm/robots/grippers"
MODULES = REPO / "custom_assets/bimanual/assets/robots/grippers"
CONFIG = REPO / "realm/config/robots/grippers/grippers.yaml"
FINGERS = ("left_finger", "right_finger")

# Specialist base frame -> D (chiral tools/research/mount_render.py): fingers along base +x, the
# mount face is the back of `mount_simplified` (x = -0.0523 m) at the bolt pattern (z = -0.08 m).
SPECIALIST_MOUNT = (-0.0523, 0.0, -0.08)
SPECIALIST_GRASP = (0.1094, 0.0, -0.0155)  # in base, fingers shut (chiral PLAN 20.3)
# The X3 lens the Specialist looks through, seated on the base (specialist_sim 9a6a4d4
# camera/lens.py): position, quaternion wxyz of a frame with x right, y down, z forward.
# The Specialist's AprilTag stickers (specialist-docs, actuated manual): tagStandard41h12, an
# 18 mm tag (9 x 9 cells of 2 mm, inner square 10 mm) on a 20 mm sticker, at the description's tag
# frames: base, left finger, right finger. In a tag frame x points to the fingertips, y to the
# left and z out of the surface; the tag's image has its right along x and its top along y
# (read off detections in the makers' footage).
SPECIALIST_TAGS = {"left": (2000, 2001, 2002), "right": (2003, 2004, 2005)}
SPECIALIST_TAG_BODIES = ("base_tag", "left_finger_tag", "right_finger_tag")
TAG_CELL, TAG_STICKER, TAG_LIFT = 0.002, 0.020, 2e-4
SPECIALIST_HOUSING = ("x3_", "protector")  # what the lens looks out of (specialist_sim gripper.HOUSING)
SPECIALIST_LENS = ((-0.014537817405, -0.000731615839, 0.036328428298),
                   (-0.4290814654677777, 0.5837380175668424, -0.5669007222884379, 0.392125737370049))
# YUBI CAD frame (m) -> D: flange bottom centre; jaws along CAD +z, opening along CAD x.
YUBI_MOUNT = (0.8541, 0.8400, 1.2261)
YUBI_MASS = {"total": 0.5291, "base": 0.3383, "finger_a": 0.0968, "finger_b": 0.0940}  # chiral yubi_mass
YUBI_DENSITY = dict(PLA=1.24, A2024=2.78, S45C=7.85, SUS=7.93, BRASS=8.5, SCM=7.85, RUBBER=1.3)
YUBI_STRONG = {"CASE", "UPPER PLATE_CAMERA BKT", "FINGER_PAD_t20", "FINGER_PAD_t30_L", "FINGER_PAD_t30_R"}
YUBI_MOVING = {"FINGER_PAD_t20", "FINGER_PAD_t30_L", "FINGER_PAD_t30_R", "FINGER ATTACHMENT_L",
               "FINGER ATTACHMENT_R", "FLAP_L", "FLAP_R", "HYPER V RUBBER", "SPUR GEAR z30"}
# Surface looks (UsdPreviewSurface): linear colour, roughness, metallic, clearcoat. From the makers'
# photos and part lists (specialist-ai.github.io, yubi.airoa.io, a-0.airoa.io, yubi-hw BoM): matte
# black prints, fluorescent yellow TPU tips with black grip tape, bright screws and AprilTag stickers on
# the Specialist;
# red printed jaws lined with black rubber, black flaps and case, black-oxide screws and the bare
# aluminium UR flange and bracket on the YUBI.
LOOKS = {
    "print_black": ((0.022, 0.022, 0.025), 0.62, 0.0, 0.0),
    "print_grey": ((0.16, 0.16, 0.17), 0.62, 0.0, 0.0),
    "print_red": ((0.53, 0.018, 0.014), 0.55, 0.0, 0.0),
    "tpu_yellow": ((0.8, 0.8, 0.02), 0.5, 0.0, 0.0),  # fluorescent yellow TPU, as in the demo footage
    "grip_tape": ((0.012, 0.012, 0.012), 0.97, 0.0, 0.0),
    "rubber": ((0.02, 0.02, 0.022), 0.9, 0.0, 0.0),
    "nail": ((0.23, 0.25, 0.27), 0.5, 0.0, 0.0),
    "servo": ((0.025, 0.025, 0.03), 0.38, 0.0, 0.0),
    "camera_body": ((0.022, 0.022, 0.025), 0.5, 0.0, 0.0),
    "sticker_white": ((0.85, 0.85, 0.82), 1.0, 0.0, 0.0),
    "sticker_black": ((0.004, 0.004, 0.004), 1.0, 0.0, 0.0),
    "screen": ((0.01, 0.01, 0.012), 0.08, 0.0, 1.0),
    "lens": ((0.005, 0.005, 0.008), 0.03, 0.0, 1.0),
    "pcb": ((0.03, 0.1, 0.32), 0.45, 0.0, 0.3),
    "aluminium": ((0.78, 0.79, 0.81), 0.32, 1.0, 0.0),
    "steel": ((0.6, 0.62, 0.65), 0.3, 1.0, 0.0),
    "steel_dark": ((0.2, 0.2, 0.21), 0.42, 1.0, 0.0),
    "fastener": ((0.07, 0.07, 0.075), 0.4, 1.0, 0.0),
    "brass": ((0.72, 0.55, 0.2), 0.35, 1.0, 0.0),
}
SPECIALIST_LOOKS = (("hex_", "steel"), ("_tip_grip_tape", "grip_tape"), ("_tip", "tpu_yellow"), ("_nail", "nail"),
                    ("sts3215_metal_horn", "steel"), ("sts3215_body", "servo"), ("x3_lens", "lens"),
                    ("x3_screen", "screen"), ("x3_body", "camera_body"), ("", "print_black"))
YUBI_LOOKS = {"SPUR GEAR z30": "steel_dark", "HYPER V RUBBER": "rubber", "XM430-W350-R": "servo",
              "UR5e_FLANGE": "aluminium", "BRACKET_GRIPPER": "aluminium", "GEAR SHAFT": "aluminium",
              "SHAFT D8": "steel", "BEARING MTA05-13ZZ": "steel", "hardware": "fastener", "INSERT": "brass"}
CONCAVE = 1.1  # a jaw part whose convex hull is this much larger than itself is decomposed (CoACD)
HULL_VERTICES = 64  # MuJoCo-Warp's convex-hull size; larger hulls keep their 64 extreme points
HULL_ERROR = []  # metres a reduced hull lies inside its source, per reduced hull
CACHE = None  # --cache DIR: CoACD results by input hash
JAW_OVERSHOOT = []  # metres a jaw collider vertex lies off the CAD surface it was decomposed from


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform(rotation, translation):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, translation
    return out


def apply(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def quat_wxyz(rotation):
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return [float(w), float(x), float(y), float(z)]


def combine(bodies):
    "Mass, centre of mass and inertia about it of [(mass, com, inertia about own com)]."
    mass = sum(m for m, _, _ in bodies)
    com = sum(m * np.asarray(c) for m, c, _ in bodies) / mass
    inertia = np.zeros((3, 3))
    for m, c, i in bodies:
        d = np.asarray(c) - com
        inertia += i + m * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


def convex_hull(vertices):
    """Convex hull with at most HULL_VERTICES vertices.

    A larger hull is rebuilt from its extreme points along the axes, then the source vertex
    farthest outside is added until the hull is within 0.1 mm or full."""
    import trimesh

    hull = trimesh.convex.convex_hull(np.asarray(vertices))
    if len(hull.vertices) > HULL_VERTICES:
        source = np.asarray(hull.vertices)
        directions = np.concatenate([np.eye(3), -np.eye(3), [[1, 1, 1], [-1, -1, -1]]])
        chosen = list(np.unique(np.argmax(source @ directions.T, axis=0)))
        while True:
            hull = trimesh.convex.convex_hull(source[chosen])
            normals = np.asarray(hull.face_normals)
            offsets = np.einsum("ij,ij->i", normals, np.asarray(hull.triangles)[:, 0])
            outside = (source @ normals.T - offsets).max(axis=1)
            if outside.max() < 1e-4 or len(chosen) >= HULL_VERTICES:
                break
            chosen.append(int(np.argmax(outside)))
        HULL_ERROR.append(float(max(outside.max(), 0.0)))
    return np.asarray(hull.vertices), np.asarray(hull.faces)


def convex_pieces(vertices, faces, volume, decompose):
    "Convex colliders of one CAD part: its hull, or its CoACD pieces if `decompose` and it is concave."
    import coacd
    import trimesh

    if not decompose or trimesh.convex.convex_hull(np.asarray(vertices)).volume <= CONCAVE * volume:
        return [convex_hull(vertices)]
    # few enough pieces that two shut jaws stay within MuJoCo-Warp's contact budget (800 per world)
    settings = dict(threshold=0.05, max_convex_hull=6, preprocess_resolution=200, seed=0)
    key = hashlib.sha256(np.asarray(vertices, np.float64).tobytes() + np.asarray(faces, np.int64).tobytes()
                         + repr(settings).encode()).hexdigest()
    cached = CACHE / f"coacd_{key}.npz" if CACHE else None
    if cached and cached.exists():  # the decomposition is deterministic but slow (minutes per part)
        with np.load(cached) as stored:
            raw = [stored[name] for name in sorted(stored.files)]
    else:
        coacd.set_log_level("error")
        raw = [piece_vertices for piece_vertices, _ in coacd.run_coacd(
            coacd.Mesh(np.asarray(vertices), np.asarray(faces)), **settings)]
        if cached:
            np.savez(cached, **{f"piece_{index:03d}": piece for index, piece in enumerate(raw)})
    pieces = [convex_hull(piece_vertices) for piece_vertices in raw]
    source = trimesh.proximity.ProximityQuery(trimesh.Trimesh(np.asarray(vertices), np.asarray(faces), process=False))
    JAW_OVERSHOOT.extend(source.on_surface(np.concatenate([piece_vertices for piece_vertices, _ in pieces]))[1])
    return pieces


def shaded(groups):
    "{look: [(V, F)]} -> [(look, V, F, normals)]: the source triangles, welded, with creased normals."
    import trimesh

    merged = {rgb: trimesh.util.concatenate([trimesh.Trimesh(v, f, process=False) for v, f in parts])
              for rgb, parts in groups.items()}
    out = []
    for rgb, mesh in sorted(merged.items()):
        mesh.merge_vertices()
        mesh = trimesh.graph.smooth_shade(mesh, angle=np.radians(35))
        out.append((rgb, np.asarray(mesh.vertices), np.asarray(mesh.faces), np.asarray(mesh.vertex_normals)))
    return out


def fisheye_from_mei(mei, size):
    """OpenCV-fisheye intrinsics (r = f (t + k1 t^3 + k2 t^5 + k3 t^7 + k4 t^9)) fitted to a MEI lens.

    ``mei`` holds fx, cx, cy in image widths, k1..k3, xi and the kept disc's radius ``mask`` in
    widths; tangential terms (about 0.002) are dropped. Fitted over the disc at ``size`` pixels."""
    theta = np.linspace(0.0, np.radians(119.0), 4000)
    x = np.sin(theta) / (np.cos(theta) + mei["xi"])
    radius = size * mei["fx"] * x * (1 + mei["k1"] * x**2 + mei["k2"] * x**4 + mei["k3"] * x**6)
    inside = np.arange(len(theta)) <= np.argmax(radius >= mei["mask"] * size)
    theta, radius = theta[inside], radius[inside]
    basis = np.stack([theta ** power for power in (1, 3, 5, 7, 9)], axis=1)
    coefficients = np.linalg.lstsq(basis, radius, rcond=None)[0]
    focal = float(coefficients[0])
    return dict(fx=focal, fy=focal, cx=size * mei["cx"], cy=size * mei["cy"],
                k=[float(c / focal) for c in coefficients[1:]], max_fov=float(2 * theta[-1]),
                fit_error_px=float(np.abs(basis @ coefficients - radius).max()), **ftheta(radius, theta))


def ftheta(radius, theta):
    """The angle from the axis as a polynomial a..f of the pixel radius (the renderers' f-theta
    projection), fitted to a lens law sampled as (radius [px], theta [rad]); a = 0."""
    scale = radius[-1]
    basis = np.stack([(radius / scale) ** power for power in range(1, 6)], axis=1)
    coefficients = np.linalg.lstsq(basis, theta, rcond=None)[0]
    return dict(ftheta=[0.0] + [float(c / scale**power) for power, c in enumerate(coefficients, start=1)],
                ftheta_error_deg=float(np.degrees(np.abs(basis @ coefficients - theta).max())))


def trim_liner(liner, pads):
    """A jaw's rubber liner, ended where the jaw stops backing it.

    The CAD draws the liner as a flat strip to the very tip, while the jaw's gripping face
    turns away from it over its last stretch (the tip face). On the gripper the sheet is cut
    there: the liner ends at the plane across the jaw (CAD z) where the tip face begins."""
    import trimesh

    pads = trimesh.Trimesh(pads.vertices, pads.faces, process=True)
    inward = np.sign(liner.bounds.mean(0)[0] - pads.bounds.mean(0)[0])
    top = pads.bounds[1][2]
    tip_faces = [facet for facet, normal in zip(pads.facets, pads.facets_normal)
                 if normal[0] * inward > 0.9 and normal[2] > 0.05 and pads.triangles_center[facet][:, 2].mean() > top - 0.03]
    tip = max(tip_faces, key=lambda facet: pads.area_faces[facet].sum())
    start = pads.triangles[tip][:, :, 2].min()
    liner = trimesh.Trimesh(liner.vertices, liner.faces, process=True)
    return trimesh.intersections.slice_mesh_plane(liner, [0.0, 0.0, -1.0], [0.0, 0.0, start], cap=liner.is_watertight)


def clear_of_housing(position, optical, housing):
    """The lens position moved along its axis until the camera's own housing is out of view.

    The calibrated lens seat lies inside the camera body, which a real lens does not see and
    specialist_sim hides from its tracer (gripper.HOUSING). The renderers here cannot hide a mesh
    from one camera, so the view point advances in 0.5 mm steps until no ray of the 180 deg view
    meets the housing within 3 cm. Returns the position and the advance [m]."""
    import trimesh

    mesh = trimesh.util.concatenate([trimesh.Trimesh(v, f, process=False) for v, f in housing])
    index = np.arange(1500) + 0.5
    polar, azimuth = np.arccos(1 - index / 1500 * (1 - np.cos(np.radians(89.0)))), np.pi * (1 + 5**0.5) * index
    rays = np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1) @ optical.T
    forward = optical[:, 2]
    for step in range(81):
        origin = position + 0.0005 * step * forward
        hits, ray_ids, _ = mesh.ray.intersects_location(np.tile(origin, (len(rays), 1)), rays, multiple_hits=False)
        if not len(hits) or np.linalg.norm(hits - origin, axis=1).min() > 0.03:
            return origin, 0.0005 * step
    raise ValueError("the camera housing stays in view")


def new_link():
    return dict(bodies=[], visuals={}, hulls=[], boxes=[], tags={})


def specialist(sources, cfg):
    "The actuated Specialist from its MJCF, in frame D at joint angle zero."
    import mujoco

    root = sources / cfg["source_dir"]
    spec = mujoco.MjSpec.from_file(str(root / "mjcf/specialist_actuated.xml"))
    spec.meshdir = str(root / "mjcf") + "/"
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rotation = Rotation.from_euler("y", -90, degrees=True).as_matrix()
    to_d = transform(rotation, -rotation @ np.asarray(SPECIALIST_MOUNT))
    links = {name: new_link() for name in ("base", *FINGERS)}
    housing = []

    def owner(body):
        name = model.body(body).name
        return next((finger for finger in FINGERS if name.startswith(finger)), "base")

    for body in range(1, model.nbody):
        if model.body_mass[body] > 1e-6:
            # the camera weighs its published mass; the description's CAD value scales its inertia
            scale = cfg["camera"]["mass"] / model.body_mass[body] if model.body(body).name == "insta_360_x3" else 1.0
            orientation = data.ximat[body].reshape(3, 3)
            inertia = scale * orientation @ np.diag(model.body_inertia[body]) @ orientation.T
            links[owner(body)]["bodies"].append(
                (scale * float(model.body_mass[body]), apply(to_d, data.xipos[body]), rotation @ inertia @ rotation.T))
    for geom in range(model.ngeom):
        name, link = model.geom(geom).name, links[owner(model.geom_bodyid[geom])]
        pose = to_d @ transform(data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom])
        mesh = model.geom_dataid[geom]
        if mesh >= 0:
            vertices = apply(pose, model.mesh_vert[model.mesh_vertadr[mesh]:][: model.mesh_vertnum[mesh]])
            faces = model.mesh_face[model.mesh_faceadr[mesh]:][: model.mesh_facenum[mesh]]
        if model.geom_group[geom] == 1:
            if name.startswith(SPECIALIST_HOUSING):
                housing.append((vertices, faces))
            look = next(look for key, look in SPECIALIST_LOOKS if key in name)
            link["visuals"].setdefault(look, []).append((vertices, faces))
        elif mesh >= 0:
            link["hulls"].append((*convex_hull(vertices), "_tip_0" in name))  # upstream CoACD pieces, unchanged
        else:
            assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX, name
            link["boxes"].append((pose, model.geom_size[geom].copy(), False))
    from moms_apriltag import TagGenerator3

    generator = TagGenerator3("tagStandard41h12")
    for hand, ids in SPECIALIST_TAGS.items():
        for body, tag in zip(SPECIALIST_TAG_BODIES, ids):
            frame = to_d @ transform(data.xmat[model.body(body).id].reshape(3, 3), data.xpos[model.body(body).id])
            pattern = generator.generate(tag, scale=1)  # 9 x 9, row 0 the top of the tag's image
            half = TAG_STICKER / 2
            quads = {"sticker_white": [[[-half, half, TAG_LIFT], [half, half, TAG_LIFT], [half, -half, TAG_LIFT], [-half, -half, TAG_LIFT]]],
                     "sticker_black": []}
            for row, col in np.ndindex(pattern.shape):
                if not pattern[row, col]:
                    x, y = (col - 4.5) * TAG_CELL, (4.5 - row) * TAG_CELL
                    quads["sticker_black"].append([[x, y, 2 * TAG_LIFT], [x + TAG_CELL, y, 2 * TAG_LIFT],
                                                   [x + TAG_CELL, y - TAG_CELL, 2 * TAG_LIFT], [x, y - TAG_CELL, 2 * TAG_LIFT]])
            for look, corners in quads.items():
                faces = np.asarray([[4 * k + i for i in tri] for k in range(len(corners)) for tri in ((0, 2, 1), (0, 3, 2))])
                links[owner(model.body(body).id)]["tags"].setdefault(hand, []).append(
                    (look, apply(frame, np.asarray(corners).reshape(-1, 3)), faces))
    hinges = {}
    for finger in FINGERS:
        joint = model.joint(finger).id
        np.testing.assert_allclose(rotation @ data.xaxis[joint], [-1, 0, 0], atol=1e-6)
        hinges[finger] = apply(to_d, data.xanchor[joint])
    lens = fisheye_from_mei(cfg["camera"]["mei"], cfg["camera"]["size"][0])
    position, (w, x, y, z) = SPECIALIST_LENS
    optical = rotation @ Rotation.from_quat([x, y, z, w]).as_matrix()
    position, advance = clear_of_housing(apply(to_d, position), optical, housing)
    return dict(links=links, hinges=hinges, tcp=apply(to_d, SPECIALIST_GRASP),
                camera=(position, optical), lens_advance=advance,
                lens=lens,
                inputs=[root / "mjcf/specialist_actuated.xml", root / "cad/joint_properties.json"])


def yubi_parts(sources, cfg):
    "The CAD assembly's nodes with part, material, mass and link (chiral tools/research/yubi_mass.py)."
    import trimesh

    hardware = sources / cfg["source_dir"]
    stl = {}
    for path in sorted((hardware / "STL/gripper").glob("*.stl")):
        mesh = trimesh.load(path)
        stl[path.stem] = (mesh.volume / 1e3, mesh.area / 1e2)  # cm^3, cm^2
    scene = trimesh.load(sources / cfg["cad"], force="scene")
    nodes = []
    for node in scene.graph.nodes_geometry:
        pose, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(pose)
        colour = np.asarray(mesh.visual.material.baseColorFactor[:3], float)
        colour = colour / 255 if colour.max() > 1 else colour
        nodes.append(dict(volume=abs(mesh.volume) * 1e6, rgb=tuple(float(c) for c in np.round(colour, 2)), mesh=mesh))

    def printed(volume):
        best = min(stl, key=lambda key: abs(stl[key][0] - volume))
        return best if abs(stl[best][0] - volume) / volume < 0.01 else None

    used = set()
    for node in nodes:
        volume, rgb = node["volume"], node["rgb"]
        part = printed(volume) if volume > 2 else None
        if part and not (part in used and not part.startswith(("FINGER ATTACHMENT", "FLAP"))):
            used.add(part)
            node.update(part=part, material="A2024" if part == "GEAR SHAFT" else "PLA")
        elif rgb == (0.32, 0.29, 0.52) and volume > 40:
            node.update(part="XM430-W350-R", material="DATASHEET", mass=0.082)
        elif rgb == (1.0, 1.0, 0.22):
            node.update(part="UR5e_FLANGE", material="A2024")
        elif rgb == (0.93, 0.93, 0.93) and 14 < volume < 15:
            node.update(part="BRACKET_GRIPPER", material="A2024")
        elif rgb == (0.53, 0.55, 0.53):
            node.update(part="SPUR GEAR z30", material="S45C")
        elif rgb == (0.93, 0.93, 0.93) and 2.4 < volume < 2.5:
            node.update(part="GEAR SHAFT", material="A2024")
        elif rgb == (0.64, 0.64, 1.0) and 1.1 < volume < 1.2:
            node.update(part="SHAFT D8", material="SUS")
        elif rgb == (0.22, 0.22, 0.22) and 2.0 < volume < 3.1 and node["mesh"].extents.min() * 1e3 < 8:
            node.update(part="HYPER V RUBBER", material="RUBBER")
        elif rgb == (0.0, 0.16, 0.66) or (rgb == (0.22, 0.22, 0.22) and 3.1 < volume < 3.3):
            node.update(part="ELP CAMERA", material="DATASHEET")
        elif rgb == (1.0, 1.0, 1.0) and 0.5 < volume < 0.55:
            node.update(part="BEARING MTA05-13ZZ", material="SUS")
        elif rgb == (0.65, 0.4, 0.02):
            node.update(part="INSERT", material="BRASS")
        else:
            node.update(part="hardware", material="SCM")
    cameras = [node for node in nodes if node["part"] == "ELP CAMERA"]
    for node in cameras:  # ELP module about 30 g, split by volume
        node["mass"] = 0.030 * node["volume"] / sum(n["volume"] for n in cameras)
    for node in nodes:
        if "mass" in node:
            continue
        density = YUBI_DENSITY.get(node["material"], 7.85)
        if node["material"] == "PLA":  # print sheet: 3 walls and >= 50 % infill, else 2 walls and 15 %
            volume, area = stl[node["part"]]
            walls, infill = (3, 0.5) if node["part"] in YUBI_STRONG else (2, 0.15)
            shell = min(volume, area * walls * 0.042)
            density *= (shell + infill * (volume - shell)) / volume
        node["mass"] = density * node["volume"] / 1000.0
    gears = [node for node in nodes if node["part"] == "SPUR GEAR z30"]
    axes = [gear["mesh"].bounds.mean(0) for gear in gears]
    assert int(np.argmin(gears[0]["mesh"].extents)) == 1, "hinge axes are parallel to CAD y"
    middle = float(np.mean([axis[0] for axis in axes]))
    boxes = [node["mesh"].bounds for node in nodes if node["part"] in YUBI_MOVING - {"SPUR GEAR z30"}]
    for node in nodes:
        centre = node["mesh"].bounds.mean(0)
        inside = any(np.all(centre > box[0] - 0.002) and np.all(centre < box[1] + 0.002) for box in boxes)
        moving = node["part"] in YUBI_MOVING or (node["part"] in ("hardware", "INSERT") and inside)
        node["link"] = ("finger_a" if centre[0] < middle else "finger_b") if moving else "base"
    return nodes, {("finger_a" if axis[0] < middle else "finger_b"): axis for axis in axes}


def yubi_flange_nodes(sources, cfg, flange):
    """An arm's flange parts (grippers.yaml yubi.flanges.<mount>) as CAD-frame nodes on the base: yubi-hw
    STLs (mm) placed by their `rotation` and `offset_mm` in the CAD axes at D, printed PLA (strong)."""
    import trimesh

    nodes = []
    for part in flange["parts"]:
        mesh = trimesh.load(sources / cfg["source_dir"] / "STL/flange" / f"{part['stl']}.STL")
        volume, area = mesh.volume / 1e3, mesh.area / 1e2  # cm^3, cm^2
        shell = min(volume, area * 3 * 0.042)
        mass = YUBI_DENSITY["PLA"] * (shell + 0.5 * (volume - shell)) / 1000.0
        place = transform(np.asarray(part["rotation"], float), np.asarray(part["offset_mm"], float))
        mesh.apply_transform(place)
        mesh.apply_scale(1e-3)
        mesh.apply_translation(YUBI_MOUNT)
        nodes.append(dict(part=part["stl"], material="PLA", mass=mass, volume=volume, rgb=(0.0, 0.0, 0.0), mesh=mesh, link="base"))
    return nodes


def yubi(sources, cfg, flange=None):
    """The stock YUBI Dynamixel gripper from Toyota's CAD, in frame D with the pads just touching. With
    `flange` (grippers.yaml yubi.flanges.<mount>) its UR5e_FLANGE gives way to that arm's parts."""
    import trimesh

    nodes, cad_hinges = yubi_parts(sources, cfg)
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    to_d = transform(rotation, -rotation @ np.asarray(YUBI_MOUNT))
    names = {"finger_b": "left_finger", "finger_a": "right_finger", "base": "base"}  # finger_b is at D +y
    sign = {"left_finger": 1.0, "right_finger": -1.0}
    hinges = {names[key]: apply(to_d, axis) for key, axis in cad_hinges.items()}

    def node_body(node):
        mesh = node["mesh"]
        com = mesh.center_mass if mesh.is_watertight else mesh.bounds.mean(0)
        box = mesh.bounding_box_oriented
        axes, (a, b, c) = box.primitive.transform[:3, :3], box.primitive.extents
        inertia = axes @ (node["mass"] / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])) @ axes.T
        return node["mass"], apply(to_d, com), rotation @ inertia @ rotation.T

    total = sum(node["mass"] for node in nodes)
    assert abs(total - YUBI_MASS["total"]) < 5e-4, total
    for key in ("base", "finger_a", "finger_b"):
        mass = sum(node["mass"] for node in nodes if node["link"] == key)
        assert abs(mass - YUBI_MASS[key]) < 5e-4, (key, mass)
    for node in nodes:
        if node["part"] == "HYPER V RUBBER":
            trimmed = trim_liner(node["mesh"], trimesh.util.concatenate(
                [other["mesh"] for other in nodes if other["link"] == node["link"] and other["part"].startswith("FINGER_PAD")]))
            kept = trimmed.area / node["mesh"].area
            node.update(mesh=trimmed, mass=node["mass"] * kept, volume=node["volume"] * kept)
    if flange:  # the UR5e_FLANGE and its screws and pins (all below BRACKET_GRIPPER's underside) go
        under = YUBI_MOUNT[2] + 0.0165
        nodes = [node for node in nodes if node["part"] != "UR5e_FLANGE"
                 and not (node["part"] in ("hardware", "INSERT") and node["mesh"].bounds.mean(0)[2] < under)]
        nodes += yubi_flange_nodes(sources, cfg, flange)

    def swing(finger, angle):  # opening by `angle` about the hinge, which is parallel to -x in D
        turn = Rotation.from_rotvec([-sign[finger] * angle, 0, 0]).as_matrix()
        return transform(turn, hinges[finger] - turn @ hinges[finger])

    pads = {finger: apply(to_d, np.concatenate([
        trimesh.sample.sample_surface_even(node["mesh"], 20000, seed=0)[0]
        for node in nodes if node["part"] == "HYPER V RUBBER" and names[node["link"]] == finger]))
        for finger in FINGERS}

    def gap(angle):
        return cKDTree(apply(swing("left_finger", angle), pads["left_finger"])).query(
            apply(swing("right_finger", angle), pads["right_finger"]))[0].min()

    # closing rotation from the CAD pose at which the rubber pads first meet
    high = 0.0
    while gap(high - 0.005) > 3e-4:
        high -= 0.005
        assert high > -0.9, "the pads never meet"
    low = high - 0.005
    for _ in range(30):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if gap(middle) < 3e-4 else (low, middle)
    cad_angle = -high

    links = {name: new_link() for name in ("base", *FINGERS)}
    for node in nodes:
        name = names[node["link"]]
        move = swing(name, -cad_angle) if name in sign else np.eye(4)
        mass, com, inertia = node_body(node)
        links[name]["bodies"].append((mass, apply(move, com), move[:3, :3] @ inertia @ move[:3, :3].T))
        vertices = apply(move @ to_d, node["mesh"].vertices)
        look = YUBI_LOOKS.get(node["part"])
        if node["part"] == "ELP CAMERA":  # blue board, black lens barrel
            look = "pcb" if node["rgb"] == (0.0, 0.16, 0.66) else "lens"
        elif look is None:  # printed parts: the CAD marks the jaws red, everything else is black
            look = "print_red" if node["rgb"] == (1.0, 0.0, 0.0) else "print_black"
        links[name]["visuals"].setdefault(look, []).append((vertices, np.asarray(node["mesh"].faces)))
        # gears mesh with each other across the two fingers: no collider
        solid = node["part"] in YUBI_MOVING - {"SPUR GEAR z30"} or (node["part"] != "hardware" and node["volume"] > 1.5)
        if solid and node["part"] != "SPUR GEAR z30":
            links[name]["hulls"] += [(*piece, node["part"] == "HYPER V RUBBER") for piece in convex_pieces(
                vertices, node["mesh"].faces, node["volume"] * 1e-6, decompose=name in sign)]
    closed = {finger: apply(swing(finger, -cad_angle), pads[finger]) for finger in FINGERS}
    # The ELP module: its board's normal is the optical axis, the lens barrel's far end the lens.
    board = next(node["mesh"] for node in nodes if node["part"] == "ELP CAMERA" and node["rgb"] == (0.0, 0.16, 0.66))
    barrel = np.concatenate([apply(to_d, node["mesh"].vertices) for node in nodes
                             if node["part"] == "ELP CAMERA" and node["rgb"] != (0.0, 0.16, 0.66)])
    box = board.bounding_box_oriented.primitive
    forward = rotation @ box.transform[:3, :3][:, int(np.argmin(box.extents))]
    centre = apply(to_d, box.transform[:3, 3])
    target = 0.5 * (closed["left_finger"].mean(0) + closed["right_finger"].mean(0))
    forward *= np.sign(forward @ (target - centre))
    camera = cfg["camera"]
    seat = centre + forward * (((barrel - centre) @ forward).max() - camera["setback"])
    right = np.cross([1.0, 0.0, 0.0], forward)  # image down is towards D +x, as far as the tilt allows
    right /= np.linalg.norm(right)
    optical = np.stack([right, np.cross(forward, right), forward], axis=1)
    # yubi-real2sim's view point lies inside the lens barrel, which its renderer culls
    position, advance = clear_of_housing(seat, optical, [
        (apply(to_d, node["mesh"].vertices), np.asarray(node["mesh"].faces)) for node in nodes if node["part"] == "ELP CAMERA"])
    kb4 = camera["kb4"]
    theta = np.linspace(0.0, np.radians(0.5 * camera["max_fov_deg"]), 4000)
    radius = kb4["fx"] * theta * (1 + sum(k * theta ** (2 * i + 2) for i, k in enumerate(kb4["k"])))
    assert (np.diff(radius) > 0).all(), "the lens law folds back inside its field of view"
    return dict(links=links, hinges=hinges, tcp=0.5 * (closed["left_finger"].mean(0) + closed["right_finger"].mean(0)),
                camera=(position, optical), cad_angle=cad_angle, lens_advance=advance,
                lens=dict(fx=kb4["fx"], fy=kb4["fy"], cx=kb4["cx"], cy=kb4["cy"], k=list(kb4["k"]),
                          max_fov=float(np.radians(camera["max_fov_deg"])), fit_error_px=0.0, **ftheta(radius, theta)),
                inputs=[sources / cfg["cad"], sources / cfg["source_dir"] / "STEP/gripper/YUBI Gripper Assy_Dynamixel_ver2.STEP",
                        *(sources / cfg["source_dir"] / "STL/flange" / f"{part['stl']}.STL" for part in (flange or {}).get("parts", []))])


def write_module(name, gripper, cfg):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    path = MODULES / f"{name}.usd"
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    masses = {}
    for link_name, link in gripper["links"].items():
        origin = gripper["hinges"].get(link_name, np.zeros(3))
        prim = UsdGeom.Xform.Define(stage, f"/{name}/{link_name}")
        prim.AddTranslateOp().Set(Gf.Vec3d(*map(float, origin)))
        prim.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        prim.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        mass, com, inertia = combine(link["bodies"])
        moments, axes = np.linalg.eigh(inertia)
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        w, x, y, z = quat_wxyz(axes)
        api = UsdPhysics.MassAPI.Apply(prim.GetPrim())
        api.CreateMassAttr(float(mass))
        api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com - origin)))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, moments)))
        api.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
        masses[link_name] = round(float(mass), 5)

        materials = {}
        import sys

        sys.path.insert(0, str(REPO))
        from realm.robots.pad_materials import pad_mu  # realm/config/robots/grippers/pad_materials.yaml
        for label, friction in (("Body", cfg["body_friction"]), ("Grip", pad_mu(name))):
            # not named "pad": the shared engine's pad_combine rewrite (friction 2.0) stays off these
            material = UsdShade.Material.Define(stage, f"{prim.GetPath()}/materials/{label}")
            physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physics.CreateStaticFrictionAttr(float(friction))
            physics.CreateDynamicFrictionAttr(float(friction))
            physics.CreateRestitutionAttr(0.0)
            if label == "Grip":  # torsional friction of the pads, as Newton's two resolvers read it
                for attribute in ("newton:torsionalFriction", "mjc:torsionalfriction"):
                    material.GetPrim().CreateAttribute(attribute, Sdf.ValueTypeNames.Float).Set(float(cfg["pad_torsion"]))
            materials[label] = material

        def mesh_prim(path, vertices, faces):
            mesh = UsdGeom.Mesh.Define(stage, path)
            local = np.asarray(vertices) - origin
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).ravel()))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([local.min(0), local.max(0)]).astype(np.float32)))
            return mesh

        def collider(geometry, pad):
            UsdPhysics.CollisionAPI.Apply(geometry.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(
                materials["Grip" if pad else "Body"], UsdShade.Tokens.weakerThanDescendants, "physics")
            if pad:  # a contact with a pad carries a torsional row (MuJoCo condim 4; PhysX patch friction)
                geometry.GetPrim().CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(4)
                geometry.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
                for attribute in ("physxCollision:torsionalPatchRadius", "physxCollision:minTorsionalPatchRadius"):
                    geometry.GetPrim().CreateAttribute(attribute, Sdf.ValueTypeNames.Float).Set(float(cfg["pad_torsion"]))

        UsdGeom.Xform.Define(stage, f"{prim.GetPath()}/visuals")
        def surface_material(look):
            rgb, roughness, metallic, clearcoat = LOOKS[look]
            surface = UsdShade.Material.Define(stage, f"{prim.GetPath()}/materials/{look}")
            shader = UsdShade.Shader.Define(stage, f"{surface.GetPath()}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
            shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.03)
            if look.startswith("sticker"):  # printed paper: no highlight washing out the tag's cells
                shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
                shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
            surface.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return surface

        for look, vertices, faces, normals in shaded(link["visuals"]):
            rgb = LOOKS[look][0]
            surface = surface_material(look)
            mesh = mesh_prim(f"{prim.GetPath()}/visuals/{look}", vertices, faces)
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*rgb)])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface)
        for hand, stickers in link["tags"].items():
            # one sticker set per hand; the left-hand one shows unless a layer selects the other
            group = UsdGeom.Xform.Define(stage, f"{prim.GetPath()}/visuals/tags_{hand}")
            for look, vertices, faces in stickers:
                surface_material(look)
                mesh = mesh_prim(f"{group.GetPath()}/{look}", vertices, faces)
                mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*LOOKS[look][0])])
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(
                    f"{prim.GetPath()}/materials/{look}")))
            group.GetPrim().SetActive(hand == "left")
        collisions = UsdGeom.Xform.Define(stage, f"{prim.GetPath()}/collisions")
        collisions.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        for index, (vertices, faces, pad) in enumerate(link["hulls"]):
            mesh = mesh_prim(f"{collisions.GetPath()}/hull_{index}", vertices, faces)
            collider(mesh, pad)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        for index, (pose, half, pad) in enumerate(link["boxes"]):
            box = UsdGeom.Cube.Define(stage, f"{collisions.GetPath()}/box_{index}")
            box.CreateSizeAttr(1.0)
            box.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
            w, x, y, z = quat_wxyz(pose[:3, :3])
            box.AddTranslateOp().Set(Gf.Vec3d(*map(float, pose[:3, 3] - origin)))
            box.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
            box.AddScaleOp().Set(Gf.Vec3f(*map(float, 2 * half)))
            collider(box, pad)

    UsdGeom.Scope.Define(stage, f"/{name}/joints")
    for finger, sign in zip(FINGERS, (1.0, -1.0)):
        author_hinge(stage, f"/{name}/joints/{finger}_joint", Sdf.Path(f"/{name}/base"), Sdf.Path(f"/{name}/{finger}"),
                     gripper["hinges"][finger], sign, cfg)
    stage.GetRootLayer().Save()
    return path, masses


def author_hinge(stage, path, base, finger, position, sign, cfg):
    "A revolute joint about -x of frame D (joint X turned half a turn about z); positive opens the left finger."
    from pxr import Gf, UsdPhysics

    joint = UsdPhysics.RevoluteJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([base])
    joint.CreateBody1Rel().SetTargets([finger])
    joint.CreateAxisAttr("X")
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, position)))
    joint.CreateLocalRot0Attr(Gf.Quatf(0.0, 0.0, 0.0, 1.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(0.0, 0.0, 0.0, 1.0))
    low, high = sorted(float(np.degrees(sign * limit)) for limit in cfg["limits"])
    joint.CreateLowerLimitAttr(low)
    joint.CreateUpperLimitAttr(high)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateMaxForceAttr(0.5 * cfg["servo"]["effort"])
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(0.0)
    return joint


def link_pose(prim, root):
    "4x4 pose of `prim` in the frame of `root` (USD matrices are row-vector)."
    from pxr import Usd, UsdGeom

    time = Usd.TimeCode.Default()
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time) * \
        UsdGeom.Xformable(root).ComputeLocalToWorldTransform(time).GetInverse()
    pose = np.array(matrix).T
    pose[:3, :3] = Rotation.from_matrix(pose[:3, :3]).as_matrix()  # drop float32 drift
    return pose


def set_pose(prim, pose):
    from pxr import Gf, Sdf

    w, x, y, z = quat_wxyz(pose[:3, :3])
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, pose[:3, 3])))
    orient = prim.GetAttribute("xformOp:orient")
    orient.Set(Gf.Quatd(w, x, y, z) if orient.GetTypeName() == Sdf.ValueTypeNames.Quatd else Gf.Quatf(w, x, y, z))


def write_embodiment(arm_key, gripper_name, config, measured):
    "A layer beside the arm USD: the arm by reference, its stock gripper deactivated, the module attached."
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    embodiment, cfg = config["embodiments"][arm_key], config["grippers"][gripper_name]
    mount = config["mounts"][embodiment["mount"]]
    arm_path = REPO / embodiment["arm"]
    path = arm_path.with_name(f"{arm_path.stem}_{gripper_name}.usda")
    path.unlink(missing_ok=True)
    arm_stage = Usd.Stage.Open(str(arm_path))
    arm_root = arm_stage.GetDefaultPrim()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = stage.DefinePrim(f"/{arm_root.GetName()}", arm_root.GetTypeName())
    root.GetReferences().AddReference(f"./{arm_path.name}")
    stage.SetDefaultPrim(root)
    # an arm with its own flange carries the module built with it (grippers.yaml <gripper>.flanges)
    module_name = gripper_name + (f"_{embodiment['mount']}" if embodiment["mount"] in (cfg.get("flanges") or {}) else "")
    module = os.path.relpath(MODULES / f"{module_name}.usd", path.parent)
    bodies = {prim.GetName(): prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = [prim for prim in Usd.PrimRange(root) if prim.IsA(UsdPhysics.Joint)]

    def pick(value):
        return value.get(gripper_name) if isinstance(value, dict) and set(value) <= set(config["grippers"]) else value

    position = np.asarray(pick(mount["position"]), float)
    w, x, y, z = mount["quat_wxyz"]
    in_flange = transform(Rotation.from_quat([x, y, z, w]).as_matrix(), position)
    adapter = pick(mount.get("adapter"))
    UsdGeom.Scope.Define(stage, f"{root.GetPath()}/grip_joints")
    for prefix in embodiment["prefixes"]:
        side = prefix.rstrip("_")
        flange = bodies[mount["link"].format(side=side) if "{side}" in mount["link"] else prefix + mount["link"]]
        flange_pose = link_pose(flange, root)
        eef = mount.get("eef")
        eef = bodies[eef.format(side=side) if "{side}" in eef else prefix + eef] if eef else None
        # a mount lists every stock gripper link of its arm family; an arm without one (ABC's crank YAM
        # has no camera_mount) has nothing to remove there
        removed = [bodies[key].GetPath()
                   for key in (name.format(side=side) if "{side}" in name else prefix + name for name in mount["remove_links"])
                   if key in bodies]
        for joint in joints:
            api = UsdPhysics.Joint(joint)
            targets = [*api.GetBody0Rel().GetTargets(), *api.GetBody1Rel().GetTargets()]
            if eef is not None and eef.GetPath() in targets:
                # the stock tool frame keeps its orientation on the flange and moves to the grasp point
                in_d = np.linalg.inv(in_flange)[:3, :3] @ (np.linalg.inv(flange_pose) @ link_pose(eef, root))[:3, :3]
                frame = transform(in_d, measured["tcp"])
                api.GetBody0Rel().SetTargets([root.GetPath().AppendChild(f"{prefix}grip_base")])
                api.GetLocalPos0Attr().Set(Gf.Vec3f(*map(float, frame[:3, 3])))
                api.GetLocalRot0Attr().Set(Gf.Quatf(*quat_wxyz(frame[:3, :3])))
                set_pose(eef, flange_pose @ in_flange @ frame)
            elif any(target.HasPrefix(link) for target in targets for link in removed):
                joint.SetActive(False)
        for link in removed:
            stage.GetPrimAtPath(link).SetActive(False)
        if mount.get("strip_link"):
            for child in flange.GetChildren():
                child.SetActive(False)
        if adapter and "span" in adapter:
            low, high = adapter["span"]
            radius, height = float(adapter["radius"]), float(high - low)
            cylinder = UsdGeom.Cylinder.Define(stage, flange.GetPath().AppendChild("grip_adapter"))
            cylinder.CreateAxisAttr(adapter["axis"].upper())
            cylinder.CreateRadiusAttr(radius)
            cylinder.CreateHeightAttr(height)
            cylinder.CreateExtentAttr([Gf.Vec3f(-radius, -radius, -height / 2), Gf.Vec3f(radius, radius, height / 2)])
            cylinder.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5 * (low + high)))
            cylinder.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*adapter["rgb"])])
            UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
            if mount.get("strip_link"):  # the stripped link is now only this adapter
                mass = float(adapter["mass"])
                api = UsdPhysics.MassAPI(flange)
                api.GetMassAttr().Set(mass)
                api.GetCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.5 * (low + high)))
                across = mass * (3 * radius**2 + height**2) / 12
                api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(across, across, 0.5 * mass * radius**2))
                api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        for link in ("base", *FINGERS):
            prim = stage.DefinePrim(f"{root.GetPath()}/{prefix}grip_{link}", "Xform")
            prim.GetReferences().AddReference(module, f"/{module_name}/{link}")
            origin = np.asarray(measured["hinges"].get(link, [0.0, 0.0, 0.0]))
            set_pose(prim, flange_pose @ in_flange @ transform(np.eye(3), origin))
            # a right arm and a single arm carry the right-hand sticker set, as in the makers' footage
            if prefix != "left_" and prim.GetPrimAtPath("visuals/tags_right"):
                prim.GetPrimAtPath("visuals/tags_left").SetActive(False)
                stage.OverridePrim(f"{prim.GetPath()}/visuals/tags_right").SetActive(True)
        # hinged neighbours overlap at the hinge and do not collide (the Specialist's MJCF excludes them)
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root.GetPath()}/{prefix}grip_base")) \
            .CreateFilteredPairsRel().SetTargets([f"{root.GetPath()}/{prefix}grip_{finger}" for finger in FINGERS])
        fixed = UsdPhysics.FixedJoint.Define(stage, f"{root.GetPath()}/grip_joints/{prefix}grip_mount_joint")
        fixed.CreateBody0Rel().SetTargets([flange.GetPath()])
        fixed.CreateBody1Rel().SetTargets([root.GetPath().AppendChild(f"{prefix}grip_base")])
        fixed.CreateLocalPos0Attr(Gf.Vec3f(*map(float, position)))
        fixed.CreateLocalRot0Attr(Gf.Quatf(*map(float, mount["quat_wxyz"])))
        fixed.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        for finger, sign in zip(FINGERS, (1.0, -1.0)):
            author_hinge(stage, f"{root.GetPath()}/grip_joints/{prefix}grip_{finger}_joint",
                         Sdf.Path(f"{root.GetPath()}/{prefix}grip_base"), Sdf.Path(f"{root.GetPath()}/{prefix}grip_{finger}"),
                         measured["hinges"][finger], sign, cfg)
    stage.GetRootLayer().Save()
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.Joint):
            api = UsdPhysics.Joint(prim)
            for target in [*api.GetBody0Rel().GetTargets(), *api.GetBody1Rel().GetTargets()]:
                assert stage.GetPrimAtPath(target).IsActive(), f"{path.name}: {prim.GetPath()} -> {target}"
    return path


def commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--only", choices=("modules", "embodiments"))
    parser.add_argument("--cache", type=Path, help="directory that keeps convex decompositions between builds")
    args = parser.parse_args()
    global CACHE
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
        CACHE = args.cache
    config = yaml.safe_load(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    MODULES.mkdir(parents=True, exist_ok=True)
    measured_path = OUT / "measured.json"
    if args.only != "embodiments":
        measured, provenance = {}, []
        for name, build in (("specialist", specialist), ("yubi", yubi)):
            cfg = config["grippers"][name]
            gripper = build(args.sources, cfg)
            path, masses = write_module(name, gripper, cfg)
            position, optical = gripper["camera"]
            measured[name] = dict(
                sha256=sha256(path), mass=dict(masses, total=round(sum(masses.values()), 5)),
                hinges={finger: np.round(gripper["hinges"][finger], 6).tolist() for finger in FINGERS},
                tcp=np.round(gripper["tcp"], 6).tolist(),
                camera=dict(position=np.round(position, 6).tolist(), quat_wxyz=np.round(quat_wxyz(optical), 8).tolist(),
                            **{key: ([float(f"{v:.9g}") for v in value] if key in ("k", "ftheta") else round(value, 4))
                               for key, value in gripper["lens"].items()}),
                **({"cad_angle": round(float(gripper["cad_angle"]), 5)} if "cad_angle" in gripper else {}),
                **({"lens_advance": round(float(gripper["lens_advance"]), 4)} if "lens_advance" in gripper else {}))
            source = args.sources / cfg["source_dir"]
            provenance += [f"{name}.usd", f"  source: {cfg['source_dir']} @ {commit(source)} ({cfg['license']})",
                           *(f"  input sha256: {sha256(item)}  {item.relative_to(args.sources)}" for item in gripper["inputs"]),
                           f"  output sha256: {measured[name]['sha256']}", ""]
            print(f"GRIPPER {name} {json.dumps(measured[name])}", flush=True)
            print(f"HULLS {name} reduced {len(HULL_ERROR)}, largest inset {1e3 * max(HULL_ERROR, default=0):.2f} mm", flush=True)
            HULL_ERROR.clear()
            if JAW_OVERSHOOT:
                measured[name]["jaw_collider_overshoot_mm"] = dict(
                    max=round(1e3 * float(np.max(JAW_OVERSHOOT)), 2), mean=round(1e3 * float(np.mean(JAW_OVERSHOOT)), 3))
                print(f"JAWS {name} {json.dumps(measured[name]['jaw_collider_overshoot_mm'])}", flush=True)
                JAW_OVERSHOOT.clear()
            # the same gripper on an arm with its own flange (yubi-hw STL/flange): one module per mount
            for mount, flange in (cfg.get("flanges") or {}).items():
                variant = build(args.sources, cfg, flange=flange)
                path, masses = write_module(f"{name}_{mount}", variant, cfg)
                measured[name].setdefault("flanges", {})[mount] = dict(
                    sha256=sha256(path), mass=dict(masses, total=round(sum(masses.values()), 5)))
                provenance += [f"{name}_{mount}.usd", f"  source: {cfg['source_dir']} @ {commit(source)} ({cfg['license']})",
                               *(f"  input sha256: {sha256(item)}  {item.relative_to(args.sources)}" for item in variant["inputs"]),
                               f"  output sha256: {sha256(path)}", ""]
                print(f"GRIPPER {name}_{mount} {json.dumps(measured[name]['flanges'][mount])}", flush=True)
                HULL_ERROR.clear()
                JAW_OVERSHOOT.clear()
        measured_path.write_text(json.dumps(measured, indent=2) + "\n")
        (MODULES / "PROVENANCE").write_text(
            "Swappable robot grippers, built by scripts/build_gripper_usds.py\n"
            "Parameters and their sources: realm/config/robots/grippers/grippers.yaml; operator notes: wiki/Grippers.md\n\n"
            + "\n".join(provenance))
    if args.only != "modules":
        measured = json.loads(measured_path.read_text())
        for arm in config["embodiments"]:
            for name in config["grippers"]:
                path = write_embodiment(arm, name, config, measured[name])
                print(f"EMBODIMENT {path.relative_to(REPO)} {sha256(path)}", flush=True)


if __name__ == "__main__":
    main()
