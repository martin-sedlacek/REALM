"""Parametric furniture for the REALM10 twin stages: tables, chairs, counters, cabinets, carpets, walls.

SimReady (and the other CC-BY libraries on SimReady Central) have almost no residential furniture, so the
pieces that stood around the 1.x robots are rebuilt here from their 1.x bounding boxes and dressed
in SimReady's tileable PBR materials (``t_<material>_tile_{alb,nor,orm}``), copied next to the USD so each
asset is self-contained. The texture files a tile name resolves to are passed in (``tiles``: the pinned SimReady
files of ``tooling/twins/sources.yaml``, fetched by ``tooling.twins.prepare``). Each piece is a static scenery asset:

  /obj                    Xform, default prim (no rigid body: the stage spawns it with ``fixed_base``)
    /visual/<part>        Mesh boxes / cylinders with UVs in metres / tile size, bound to a UsdPreviewSurface
    /collision/<part>     invisible colliders with UsdPhysics.CollisionAPI: a box part collides as a Cube gprim, a
                          cylinder part as the convex hull of the regular ``PRISM_SIDES``-sided prism around it
                          (``prism_mesh``), so what collides is what is drawn: the top of a round table is round.
                          Not a ``UsdGeom.Cylinder``: on PhysX the SimReady SDF props do not collide with one at
                          all (a banana fell through a round table's top). Not the cylinder's bounding box either:
                          its corners hold objects up in mid-air beside the drawn top.

``write_piece`` reports the top's shape (``top_shape``: ``disc`` for a round top) and the twin builder writes
it into the stage entry, where the planner's support rule reads it (``realm.placement.Top``); for a support
turned off the env axes it writes the top's own extent (``top_extent``) and the yaw there (``top_rectangle``).

The origin is the AABB centre, so ``native_extent`` is the piece's size and the stage places it by its
1.x bbox centre. Units metres, Z up.

    python tooling/twins/furniture.py --demo /tmp/furniture_demo [--asset-root DIR]   # writes one of each
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Material:
    """A tile material name (``t_wood_walnutPanelling_a02``) with a world tile size, or a flat colour."""
    tile: str | None = None
    tile_m: float = 0.6                 # metres per texture repeat
    rgb: tuple = (0.6, 0.6, 0.6)        # flat colour, and the tint multiplied onto the albedo
    roughness: float = 0.6
    metallic: float = 0.0


@dataclass
class Part:
    name: str
    shape: str                          # "box" | "cylinder"
    centre: tuple                       # in the piece frame (AABB centre at the origin)
    size: tuple                         # box: (x, y, z); cylinder: (diameter, diameter, height)
    material: str = "main"
    collide: bool = True


@dataclass
class Piece:
    kind: str
    size: tuple
    parts: list = field(default_factory=list)
    materials: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------

#: Sides of the prism a cylinder part collides as. 2 x 24 vertices stay under the 64-vertex hull limit of
#: PhysX's GPU pipeline and of Newton's default, so neither engine cuts the hull down.
PRISM_SIDES = 24


def prism_mesh(diameter, height, sides=PRISM_SIDES):
    """The regular prism circumscribed about a cylinder: its flats touch the cylinder, so the whole disc
    lies on it and its corners stand ``r / cos(pi / sides) - r`` past the rim (3 mm on a 75 cm top).
    Returns (points, face vertex counts, face vertex indices), triangles only (every mesh reader of both
    engines takes them): the two caps as fans, two triangles per side."""
    r, h = diameter / 2 / math.cos(math.pi / sides), height / 2
    ring = [(r * math.cos(2 * math.pi * j / sides), r * math.sin(2 * math.pi * j / sides)) for j in range(sides)]
    points = [(x, y, -h) for x, y in ring] + [(x, y, h) for x, y in ring]
    idx = []
    for j in range(1, sides - 1):
        idx += [0, j + 1, j]                           # bottom cap, facing down
        idx += [sides, sides + j, sides + j + 1]       # top cap, facing up
    for j in range(sides):
        k = (j + 1) % sides
        idx += [j, k, sides + k, j, sides + k, sides + j]
    counts = [3] * (len(idx) // 3)
    return points, counts, idx


def box_mesh(size, tile_m):
    "8 corners x 3 faces -> 24 vertices with per-face UVs in metres / tile_m."
    sx, sy, sz = (s / 2 for s in size)
    faces = [  # (normal axis, sign, the two in-plane axes)
        ((0, 0, 1), [(-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)], (0, 1)),
        ((0, 0, -1), [(-sx, sy, -sz), (sx, sy, -sz), (sx, -sy, -sz), (-sx, -sy, -sz)], (0, 1)),
        ((1, 0, 0), [(sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz), (sx, -sy, sz)], (1, 2)),
        ((-1, 0, 0), [(-sx, sy, -sz), (-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz)], (1, 2)),
        ((0, 1, 0), [(sx, sy, -sz), (-sx, sy, -sz), (-sx, sy, sz), (sx, sy, sz)], (0, 2)),
        ((0, -1, 0), [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz)], (0, 2)),
    ]
    points, uvs, counts, idx = [], [], [], []
    for _n, quad, (a, b) in faces:
        base = len(points)
        for p in quad:
            points.append(p)
            uvs.append((p[a] / tile_m, p[b] / tile_m))
        counts.append(4)
        idx.extend(range(base, base + 4))
    return points, uvs, counts, idx


def cylinder_mesh(diameter, height, tile_m, segments=48):
    r, h = diameter / 2, height / 2
    points, uvs, counts, idx = [], [], [], []
    for j in range(segments):  # side quads
        a0, a1 = 2 * math.pi * j / segments, 2 * math.pi * (j + 1) / segments
        base = len(points)
        for a, z in ((a0, -h), (a1, -h), (a1, h), (a0, h)):
            points.append((r * math.cos(a), r * math.sin(a), z))
            uvs.append((a * r / tile_m, z / tile_m))
        counts.append(4)
        idx.extend(range(base, base + 4))
    for z, sign in ((h, 1), (-h, -1)):  # caps (fans), planar UVs
        centre = len(points)
        points.append((0.0, 0.0, z))
        uvs.append((0.0, 0.0))
        ring = []
        for j in range(segments):
            a = 2 * math.pi * j / segments
            ring.append(len(points))
            points.append((r * math.cos(a), r * math.sin(a), z))
            uvs.append((r * math.cos(a) / tile_m, r * math.sin(a) / tile_m))
        for j in range(segments):
            a, b = ring[j], ring[(j + 1) % segments]
            counts.append(3)
            idx.extend([centre, a, b] if sign > 0 else [centre, b, a])
    return points, uvs, counts, idx


# ----------------------------------------------------------------------------------------------
# pieces (all sizes are the full AABB; z from -h/2 to +h/2, the floor at -h/2)
# ----------------------------------------------------------------------------------------------

def table_rect(size, top_t=0.035, leg=0.05, inset=0.03, apron=0.07, legs="four"):
    x, y, z = size
    zb, zt = -z / 2, z / 2
    parts = [Part("top", "box", (0, 0, zt - top_t / 2), (x, y, top_t))]
    lz = z - top_t
    if legs == "trestle":
        for sx in (-1, 1):
            cx = sx * (x / 2 - inset - 0.06)
            side = "a" if sx < 0 else "b"
            parts += [Part(f"trestle_{side}", "box", (cx, 0, zb + lz / 2), (0.06, y - 2 * inset - 0.2, lz), "legs"),
                      Part(f"foot_{side}", "box", (cx, 0, zb + 0.025), (0.09, y - 2 * inset, 0.05), "legs")]
        parts.append(Part("stretcher", "box", (0, 0, zb + 0.25), (x - 2 * inset - 0.2, 0.05, 0.05), "legs"))
        return Piece("table", size, parts)
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        parts.append(Part(f"leg_{i}", "box", (sx * (x / 2 - inset - leg / 2), sy * (y / 2 - inset - leg / 2), zb + lz / 2),
                          (leg, leg, lz), "legs"))
    az = zt - top_t - apron / 2
    parts += [Part("apron_x0", "box", (0, -(y / 2 - inset - leg / 2), az), (x - 2 * inset - 2 * leg, 0.02, apron), "legs"),
              Part("apron_x1", "box", (0, y / 2 - inset - leg / 2, az), (x - 2 * inset - 2 * leg, 0.02, apron), "legs"),
              Part("apron_y0", "box", (-(x / 2 - inset - leg / 2), 0, az), (0.02, y - 2 * inset - 2 * leg, apron), "legs"),
              Part("apron_y1", "box", (x / 2 - inset - leg / 2, 0, az), (0.02, y - 2 * inset - 2 * leg, apron), "legs")]
    return Piece("table", size, parts)


def table_round(size, top_t=0.03, column=0.08, base=0.5):
    d, _, z = size
    zb, zt = -z / 2, z / 2
    lz = z - top_t
    return Piece("table", size, [Part("top", "cylinder", (0, 0, zt - top_t / 2), (d, d, top_t)),
                                 Part("column", "cylinder", (0, 0, zb + lz / 2), (column, column, lz), "legs"),
                                 Part("base", "cylinder", (0, 0, zb + 0.012), (min(base, d * 0.7),) * 2 + (0.024,), "legs")])


def chair(size, style="wood", seat_h=0.46, seat_t=0.04, leg=0.035):
    "Chair facing -x (its back at +x), like a 1.x chair at yaw 0 seen from the robot."
    x, y, z = size
    zb = -z / 2
    parts = []
    thick = 0.07 if style == "upholstered" else seat_t
    parts.append(Part("seat", "box", (-0.02, 0, zb + seat_h - thick / 2), (x - 0.04, y, thick), "seat"))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        h = seat_h - thick if sx < 0 else z
        parts.append(Part(f"leg_{i}", "box", (sx * (x / 2 - leg / 2), sy * (y / 2 - leg / 2), zb + h / 2), (leg, leg, h), "frame"))
    back_z0, back_h = zb + seat_h + 0.05, z - seat_h - 0.05
    if style == "upholstered":
        parts.append(Part("back", "box", (x / 2 - 0.05, 0, back_z0 + back_h / 2), (0.06, y - 0.02, back_h), "seat"))
    elif style == "metal":
        for k, frac in enumerate((0.45, 0.95)):
            parts.append(Part(f"rail_{k}", "box", (x / 2 - leg / 2, 0, back_z0 + back_h * frac), (leg, y - 2 * leg, 0.035), "frame"))
    else:  # wooden slats
        parts.append(Part("rail_top", "box", (x / 2 - leg / 2, 0, zb + z - 0.04), (leg, y - 2 * leg, 0.08), "frame"))
        for k in range(4):
            yy = -y / 2 + leg + (k + 0.5) * (y - 2 * leg) / 4
            parts.append(Part(f"slat_{k}", "box", (x / 2 - leg / 2, yy, back_z0 + (back_h - 0.08) / 2), (0.02, 0.035, back_h - 0.08), "frame"))
    return Piece("chair", size, parts)


def counter(size, top_t=0.03, overhang=0.02, kick=0.09):
    x, y, z = size
    zb, zt = -z / 2, z / 2
    body_h = z - top_t
    parts = [Part("countertop", "box", (0, 0, zt - top_t / 2), (x, y, top_t), "top"),
             Part("kick", "box", (0.04, 0, zb + kick / 2), (x - overhang - 0.08, y - 2 * overhang, kick), "trim"),
             Part("carcass", "box", (-overhang / 2, 0, zb + kick + (body_h - kick) / 2), (x - overhang, y - 2 * overhang, body_h - kick), "main")]
    return Piece("counter", size, parts)


def cabinet(size):
    return Piece("cabinet", size, [Part("body", "box", (0, 0, 0), size, "main")])


def carpet(size):
    return Piece("carpet", size, [Part("rug", "box", (0, 0, 0), size, "main")])


def slab(size):
    "A plain box: walls, counter tops, shelves."
    return Piece("slab", size, [Part("slab", "box", (0, 0, 0), size, "main")])


BUILDERS = {"table_rect": table_rect, "table_round": table_round, "chair": chair, "counter": counter,
            "cabinet": cabinet, "carpet": carpet, "slab": slab}


# ----------------------------------------------------------------------------------------------
# USD writer
# ----------------------------------------------------------------------------------------------

def _material(stage, path, mat: Material, tex_dir: Path, out_dir: Path, tiles: dict):
    from pxr import Sdf, UsdShade

    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    files = tiles.get(mat.tile) if mat.tile else None
    if files and "alb" in files:
        reader = UsdShade.Shader.Define(stage, f"{path}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        def texture(channel, colour_space):
            src = Path(files[channel])
            dst = tex_dir / src.name
            tint = tuple(float(c) for c in mat.rgb)
            if channel == "alb" and any(abs(c - 1.0) > 1e-3 for c in tint):
                # OVRTX ignores UsdUVTexture `scale`, so a tint is baked into a copy of the albedo
                dst = tex_dir / f"{src.stem}__tint_{'_'.join(f'{c:.2f}' for c in tint)}.png"
                if not dst.exists():
                    import numpy as np
                    from PIL import Image

                    img = np.asarray(Image.open(src).convert("RGB"), np.float32) * np.asarray(tint, np.float32)
                    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(dst)
            elif not dst.exists():
                shutil.copy2(src, dst)
            t = UsdShade.Shader.Define(stage, f"{path}/{channel}")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(dst, out_dir))
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colour_space)
            t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
            return t

        alb = texture("alb", "sRGB")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(alb.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        if "nor" in files:
            nor = texture("nor", "raw")
            nor.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0, 2.0, 2.0, 1.0))
            nor.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1.0, -1.0, -1.0, 0.0))
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(nor.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        if "orm" in files:
            orm = texture("orm", "raw")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(orm.CreateOutput("g", Sdf.ValueTypeNames.Float))
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(orm.CreateOutput("b", Sdf.ValueTypeNames.Float))
        else:
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(mat.roughness)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(mat.metallic)
    else:  # flat colours are given in sRGB like the textures; UsdPreviewSurface wants linear
        lin = tuple(float(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in mat.rgb)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(lin)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(mat.roughness)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(mat.metallic)
    m.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return m, bool(files and "alb" in files)


def _material_of(materials: dict, key: str) -> Material:
    "A slot's material, else the piece's main one, else the default grey."
    return materials.get(key) or materials.get("main") or Material()


def _define_mesh(stage, path: str, points, counts, indices, centre):
    "A Mesh prim at ``path`` translated to ``centre``, no subdivision."
    from pxr import Gf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*centre))
    return mesh


def write_piece(piece: Piece, materials: dict, out: Path, tiles: dict) -> dict:
    """Write ``piece`` to ``out`` (a .usda); textures are copied to ``out.parent / 'textures'``. ``tiles``: tile
    name -> {"alb" | "nor" | "orm": file}; a material whose tile is not in it is a flat colour.
    Returns {"usd": out, "native_extent": size, "textured": {material: bool}, "top_shape": "box" | "disc"}."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tex_dir = out.parent / "textures"
    tex_dir.mkdir(exist_ok=True)
    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/obj")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/obj/visual")
    UsdGeom.Scope.Define(stage, "/obj/collision")
    UsdGeom.Scope.Define(stage, "/obj/Looks")
    bound, textured = {}, {}
    for key in sorted({p.material for p in piece.parts}):   # a stable order: rebuilt files diff clean
        bound[key], textured[key] = _material(stage, f"/obj/Looks/{key}", _material_of(materials, key), tex_dir, out.parent,
                                              tiles)
    for part in piece.parts:
        tile_m = _material_of(materials, part.material).tile_m
        if part.shape == "box":
            pts, uvs, counts, idx = box_mesh(part.size, tile_m)
        else:
            pts, uvs, counts, idx = cylinder_mesh(part.size[0], part.size[2], tile_m)
        mesh = _define_mesh(stage, f"/obj/visual/{part.name}", pts, counts, idx, part.centre)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
            Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in uvs]))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bound[part.material])
        if not part.collide:
            continue
        if part.shape == "box":
            c = UsdGeom.Cube.Define(stage, f"/obj/collision/{part.name}")
            c.CreateSizeAttr(1.0)
            c.AddTranslateOp().Set(Gf.Vec3d(*part.centre))
            c.AddScaleOp().Set(Gf.Vec3f(*part.size))
        else:   # a cylinder collides as its prism's hull (module docstring: not a Cylinder, not its box)
            c = _define_mesh(stage, f"/obj/collision/{part.name}", *prism_mesh(part.size[0], part.size[2]), part.centre)
            UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        c.CreatePurposeAttr(UsdGeom.Tokens.guide)   # never rendered
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        # SimReady's Newton variant authors no contact gap; a default gap left props resting into a support
        # (tooling/sand3d_import.md).
        c.GetPrim().CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    half = [s / 2 for s in piece.size]
    root.GetPrim().CreateAttribute("realm:native_extent", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*piece.size))
    UsdGeom.ModelAPI(root).SetExtentsHint(Vt.Vec3fArray([Gf.Vec3f(*[-h for h in half]), Gf.Vec3f(*half)]))
    stage.GetRootLayer().Save()
    return {"usd": str(out), **piece_info(piece), "textured": textured}


def piece_info(piece: Piece) -> dict:
    "What a stage entry reads of a piece, without writing it: its ``native_extent`` and ``top_shape``."
    return {"native_extent": [round(float(s), 4) for s in piece.size], "top_shape": top_shape(piece)}


def _top_part(piece: Piece) -> Part:
    "The highest colliding part: what an object on the piece rests on."
    return max((p for p in piece.parts if p.collide), key=lambda p: p.centre[2] + p.size[2] / 2)


def top_extent(piece: Piece) -> list:
    """The ``[x, y]`` extent of the piece's top in its own frame, measured from its highest colliding part.
    The twin builder writes it, with the piece's yaw, into the stage entry of a support turned off the env
    axes (``top_rectangle``), where the planner's support rule reads it: the top is that rectangle, not the
    turned piece's bounding box. A top that is not centred on the piece has no such description yet and
    is refused."""
    top = _top_part(piece)
    if max(abs(top.centre[0]), abs(top.centre[1])) > 1e-3:
        raise ValueError(f"{piece.kind}: the top {top.name!r} (centre {top.centre[:2]}) is not centred on the piece")
    return [round(float(top.size[0]), 4), round(float(top.size[1]), 4)]


def top_shape(piece: Piece) -> str:
    """What the piece's top is, measured from its highest colliding part: ``"disc"`` when that part is a
    cylinder (the top is the disc inscribed in the piece's extent; the corners of a round table's
    bounding box are not table), ``"box"`` otherwise. The twin builder writes it into the stage entry
    (``top_shape``) and the planner's support rule reads it there. A round top that is not centred on
    the piece or narrower than it has no such description yet and is refused."""
    top = _top_part(piece)
    if top.shape != "cylinder":
        return "box"
    if max(abs(top.centre[0]), abs(top.centre[1]), abs(top.size[0] - piece.size[0]), abs(top.size[0] - piece.size[1])) > 1e-3:
        raise ValueError(f"{piece.kind}: the round top {top.name!r} (diameter {top.size[0]}, centre {top.centre[:2]}) is "
                         f"not the disc inscribed in the piece's extent {piece.size[:2]}")
    return "disc"


def build(kind: str, size, materials: dict, out: Path, tiles: dict, **options) -> dict:
    return write_piece(BUILDERS[kind](tuple(float(s) for s in size), **options), materials, out, tiles)


def main():
    from tooling.twins.prepare import fetch_tiles, load_sources

    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True, help="output folder for one piece of each kind")
    ap.add_argument("--asset-root", default=None, help="where the pinned tiles are fetched (default $REALM_ASSET_ROOT)")
    a = ap.parse_args()
    from realm.assets.catalog import asset_root

    tiles = fetch_tiles(Path(a.asset_root or asset_root()), load_sources(), ["t_wood_walnutPanelling_a02", "t_metal_painted_a03"])
    wood = Material("t_wood_walnutPanelling_a02", 0.8)
    metal = Material("t_metal_painted_a03", 0.3, rgb=(0.15, 0.15, 0.15))
    out = Path(a.demo)
    print(build("table_rect", (0.84, 0.79, 0.78), {"main": wood, "legs": wood}, out / "table.usda", tiles))
    print(build("table_round", (0.75, 0.75, 0.45), {"main": Material(rgb=(0.92, 0.92, 0.9), roughness=0.3)}, out / "round.usda", tiles))
    print(build("chair", (0.46, 0.41, 0.83), {"seat": wood, "frame": metal}, out / "chair.usda", tiles, style="metal"))
    print(build("counter", (0.6, 1.2, 0.9), {"top": wood, "main": Material(rgb=(0.85, 0.82, 0.75)), "trim": metal}, out / "counter.usda", tiles))


if __name__ == "__main__":
    main()
