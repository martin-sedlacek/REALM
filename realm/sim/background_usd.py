"""The USD of the visual backgrounds (container pxr or usd-core; no Isaac Lab): panorama sphere and room lights."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from realm.sim.background_plan import PANORAMA_SPHERE_RADIUS, room_ray_depth


def panorama_sphere_usd(texture, radius=PANORAMA_SPHERE_RADIUS, rings=48, segments=96, room=None, out=None):
    """Write once and return an inward unlit UV sphere USD next to ``texture`` (with ``room``: pushed out to its walls)."""
    texture = Path(texture)
    out = Path(out) if out else texture.with_suffix(f".sphere{radius:g}.usda")
    if out.exists() and out.stat().st_mtime >= texture.stat().st_mtime and room is None:
        return out

    stage = Usd.Stage.CreateNew(str(out)) if not out.exists() else Usd.Stage.Open(str(out))
    if out.exists():
        stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Panorama")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Panorama/sphere")
    points, st = [], []
    for i in range(rings + 1):
        theta = math.pi * i / rings  # 0 at the top (+z)
        for j in range(segments + 1):
            phi = 2 * math.pi * j / segments
            d = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))
            r = radius if room is None else room_ray_depth(d, room)
            points.append(Gf.Vec3f(r * d[0], r * d[1], r * d[2]))
            # Equirectangular: u around z, v from the top; room panoramas look ahead (+x) at u = 0.5, u falls turning left.
            u0 = 0.5 if room is not None else 1.0
            st.append(Gf.Vec2f(u0 - j / segments, 1.0 - i / rings))
    counts, indices = [], []
    for i in range(rings):
        for j in range(segments):
            a, b = i * (segments + 1) + j, (i + 1) * (segments + 1) + j
            counts.append(4)
            indices.extend([a, b, b + 1, a + 1])  # wound to face inward
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(mesh)
    pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray(st))
    pv.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    pv.CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    material = UsdShade.Material.Define(stage, "/Panorama/Looks/panorama")
    shader = UsdShade.Shader.Define(stage, "/Panorama/Looks/panorama/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, "/Panorama/Looks/panorama/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, "/Panorama/Looks/panorama/texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(texture, out.parent))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    return out


def room_local_lights(stage):
    """Every local light of a room stage that is on, as :func:`light_irradiance` keyword arguments in stage metres."""
    kinds = {"RectLight": "rect", "DiskLight": "disk", "SphereLight": "sphere", "CylinderLight": "cylinder"}
    metres = UsdGeom.GetStageMetersPerUnit(stage)
    xforms = UsdGeom.XformCache()
    out = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        kind = kinds.get(prim.GetTypeName())
        if kind is None or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue

        def value(name, default):
            # the UsdLux inputs: names; these rooms also author the legacy un-prefixed names
            for attr in (prim.GetAttribute("inputs:" + name), prim.GetAttribute(name)):
                if attr and attr.HasAuthoredValue():
                    return attr.Get()
            return default

        m = xforms.GetLocalToWorldTransform(prim)
        scale = [Gf.Vec3d(*m.GetRow3(i)).GetLength() * metres for i in range(3)]
        size = dict(width=float(value("width", 1.0)) * scale[0], height=float(value("height", 1.0)) * scale[1],
                    radius=float(value("radius", 0.5)) * scale[0], length=float(value("length", 1.0)) * scale[0])
        area = {"rect": size["width"] * size["height"], "disk": np.pi * size["radius"] ** 2,
                "sphere": 4 * np.pi * size["radius"] ** 2,
                "cylinder": 2 * np.pi * size["radius"] * size["length"]}[kind]
        radiance = float(value("intensity", 1.0)) * 2.0 ** float(value("exposure", 0.0))
        if value("normalize", False):
            radiance /= max(area, 1e-9)
        out.append(dict(kind=kind, radiance=radiance, position=tuple(np.array(m.ExtractTranslation()) * metres),
                        axis=tuple(-np.array(m.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized())), **size))
    return out
