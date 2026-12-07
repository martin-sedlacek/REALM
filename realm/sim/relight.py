"""A light draw on a kept scene (V-LIGHT in place): the build's light values written to the stage and the renderer.

Kit RTX renders the USD stage as it is at each render: a light attribute set on the stage reaches the next frame.
OVRTX does not. ``OVRTXRenderer.prepare_stage`` exports the stage to a string once, at build
(isaaclab_ov/renderers/ovrtx_renderer.py:478-508), ``open_usd_from_string`` loads it into OVRTX's own stage
(:567-606), and from then on only what isaaclab_ov writes through ``ovrtx.Renderer.write_attribute`` / bindings
reaches it (transforms, geometry, cameras: :630-640, :696, :1494-1558). A USD edit after the build never reaches
OVRTX: the reset-time V-LIGHT edit before c2 rendered Default on Newton (c2 tier 2, A43.5). So on OVRTX the light
values are written into OVRTX's stage with the same public call isaaclab_ov uses after the load
(``ovrtx/_src/renderer.py:2789`` ``Renderer.write_attribute``; no renderer rebind, no product recreated), and so is
the ambient term REALM authors on every RenderProduct (``render_cfg.ovrtx_ambient``). Then the renderer's history
is restarted as on any DROID rebind (``render_products.reset_render_history``).
"""
from __future__ import annotations

import numpy as np
from pxr import Gf

from realm.geometry import quat_to_matrix_wxyz
from realm.sim.lights import LightWrite
from realm.sim.render_cfg import OVRTX_AMBIENT_COLOR_ATTR, OVRTX_AMBIENT_INTENSITY, note_ovrtx_draw, ovrtx_ambient_value
from realm.sim.render_products import PINNED_VERSIONS, RebindRefused, installed_versions

#: UsdLux attribute names Isaac Lab's ``spawn_light`` authors (isaaclab/sim/spawners/lights/lights.py:66).
INTENSITY, COLOR, ORIENT = "inputs:intensity", "inputs:color", "xformOp:orient"
ENV_ROOT = "/World/envs/"
#: Renderers that render a copy of the stage taken at build: a light reaches them only written into that copy.
OWN_STAGE_RENDERERS = ("ovrtx",)


def _quat(attribute, rot_xyzw):
    "A USD quaternion of the type ``attribute`` holds (Isaac Lab authors ``xformOp:orient`` as quatd)."
    x, y, z, w = rot_xyzw
    return (Gf.Quatf if attribute.GetTypeName() == "quatf" else Gf.Quatd)(w, x, y, z)


def write_stage(stage, writes: list) -> int:
    """Each write's intensity, colour and turn on its prim of the USD ``stage`` (Kit RTX renders these); prims the
    stage does not hold are skipped (Newton keeps only env_0 in USD). The count of prims written."""
    # VERIFY-IN-CONTAINER: Kit RTX picks the attribute changes up at the next render (no Fabric-only copy of lights).
    count = 0
    for write in writes:
        prim = stage.GetPrimAtPath(write.path)
        if not prim or not prim.IsValid():
            continue
        prim.GetAttribute(INTENSITY).Set(write.intensity)
        prim.GetAttribute(COLOR).Set(write.color)
        if write.rot is not None:
            orient = prim.GetAttribute(ORIENT)
            orient.Set(_quat(orient, write.rot))
        count += 1
    return count


def light_matrix(write: LightWrite) -> np.ndarray:
    """OVRTX's ``omni:xform`` of a turned global light: rotation transposed, translation in the last row, as
    isaaclab_ov builds its camera transforms (ovrtx_renderer_kernels.py:17-58)."""
    x, y, z, w = write.rot
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(quat_to_matrix_wxyz((w, x, y, z)), float).T
    matrix[3, :3] = write.pos
    return matrix


def ovrtx_backends(sim, cameras: dict) -> list:
    "The OVRTX renderers ``cameras`` render through (one per renderer config, as ``reset_render_history``)."
    backends = {}
    for camera in cameras.values():
        backend = sim.get_or_create_backend(camera.cfg.renderer_cfg)
        backends[id(backend)] = backend
    return list(backends.values())


def write_ovrtx(backend, writes: list, light) -> int:
    """The light writes and the ambient term of ``light`` into one OVRTX renderer's own stage (``backend``: an
    isaaclab_ov ``OVRTXRenderer``); the count of render products whose ambient term was written."""
    from ovrtx import PrimMode, Semantic

    renderer = backend.backend.renderer
    paths = [write.path for write in writes]
    # VERIFY-IN-CONTAINER: ovrtx re-reads a light's inputs:* written after open_usd_from_string (renderer.py:2789).
    if paths:
        renderer.write_attribute(paths, INTENSITY, np.array([w.intensity for w in writes], np.float32),
                                 prim_mode=PrimMode.EXISTING_ONLY)
        renderer.write_attribute(paths, COLOR, np.array([w.color for w in writes], np.float32),
                                 prim_mode=PrimMode.EXISTING_ONLY)
    turned = [write for write in writes if write.rot is not None]
    if turned:
        renderer.write_attribute([w.path for w in turned], "omni:xform",
                                 np.stack([light_matrix(w) for w in turned]), semantic=Semantic.XFORM_MAT4x4,
                                 prim_mode=PrimMode.EXISTING_ONLY)
        renderer.write_attribute([w.path for w in turned], "omni:resetXformStack",
                                 np.full(len(turned), True, dtype=np.bool_), prim_mode=PrimMode.EXISTING_ONLY)
    # isaaclab_ov keeps its products' paths (ovrtx_renderer.py:603 / :921); REALM authored the ambient term there.
    products = list(backend._render_product_paths)
    intensity, color = ovrtx_ambient_value(light)
    # VERIFY-IN-CONTAINER: a RenderProduct's omni:rtx:* setting written after the load is read at the next step.
    renderer.write_attribute(products, OVRTX_AMBIENT_INTENSITY, np.full(len(products), intensity, np.float32))
    renderer.write_attribute(products, OVRTX_AMBIENT_COLOR_ATTR, np.tile(np.asarray(color, np.float32),
                                                                         (len(products), 1)))
    return len(products)


def relight(sim, stage, cameras: dict, renderer: str, writes: list, light, kit_ambient=None) -> dict:
    """Turn a kept scene's lights into the draw ``light``'s: ``writes`` (``lights.light_writes``) on the USD stage,
    Kit's ambient term (``kit_ambient(light)``, DROID's ``apply_ambient_light``), and on OVRTX the same values in
    its own stage plus every product's ambient term. What was written, for the log and the tests."""
    done = dict(stage=write_stage(stage, writes), ovrtx_products=0)
    if kit_ambient is not None:
        kit_ambient(light)
    if renderer in OWN_STAGE_RENDERERS and cameras:
        versions = installed_versions()
        if versions != PINNED_VERSIONS:
            raise RebindRefused(f"lights are written into OVRTX only with {PINNED_VERSIONS}, found {versions}")
        if any(write.rot is not None and write.path.startswith(ENV_ROOT) for write in writes):
            raise RebindRefused("a turned per-env light: its OVRTX transform needs the env origin")
        try:
            for backend in ovrtx_backends(sim, cameras):
                done["ovrtx_products"] += write_ovrtx(backend, writes, light)
        except Exception as exc:
            raise RebindRefused(f"light write into OVRTX failed: {type(exc).__name__}: {exc}") from exc
        note_ovrtx_draw(light)
    print(f"[realm.sim.relight] {renderer}: light {light} written in place to {done['stage']} prim(s), "
          f"{len(writes)} write(s), {done['ovrtx_products']} OVRTX product(s)", flush=True)
    return done
