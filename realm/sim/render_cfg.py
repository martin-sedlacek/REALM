"""Camera renderer configuration of both engines; host-importable: only the builders import the renderers.

Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab_physx/renderers/isaac_rtx_renderer_cfg.py:50  IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(...))
  isaaclab_ov/renderers/ovrtx_renderer_cfg.py:21          OVRTXRendererCfg(enable_shadows=...)
  isaaclab_newton/renderers/newton_warp_renderer_cfg.py:10 NewtonWarpRendererCfg(enable_shadows=..., enable_textures=...)
"""
from __future__ import annotations

from realm.config.knobs import BimanualKnobs
from realm.config.engine import EngineSettings, settings_or_env
from realm.sim.lights import light_draw

#: Extra OVRTX RenderProduct settings (probe knob), e.g. ``token omni:rtx:post:dlss:execMode=rtxaa``; generatedSchema.usda.
OVRTX_SETTINGS_ENV = "REALM_OVRTX_SETTINGS"


def ovrtx_product_settings(raw: str | None = None, settings: EngineSettings | None = None) -> list[str]:
    """``REALM_OVRTX_SETTINGS`` (``raw``, else ``settings.ovrtx_settings``) as USD attribute lines (``type name = value``);
    the item ``legacy_look`` stands for :data:`OVRTX_LEGACY_LOOK` (OVRTX 0.5's look on 0.7)."""
    raw = settings_or_env(settings).ovrtx_settings if raw is None else raw
    lines = []
    items = (part.strip() for part in raw.split(";"))
    for item in filter(None, (sub for part in items for sub in
                              (OVRTX_LEGACY_LOOK.split(";") if part == "legacy_look" else [part]))):
        decl, _, value = item.partition("=")
        kind, _, name = decl.strip().partition(" ")
        if not name or not value:
            raise ValueError(f"{OVRTX_SETTINGS_ENV}: expected 'type name=value', got {item!r}")
        value = value.strip()
        lines.append(f'{kind} {name.strip()} = "{value}"' if kind in ("token", "string") else f"{kind} {name.strip()} = {value}")
    return lines


#: isaaclab_ov 3.0.0 (OVRTX 0.5) authors OVRTX's ambient term on every RenderProduct (ovrtx_usd.py:265); it renders as
#: Kit RTX's nominal. Isaac Lab main (OVRTX 0.7) authors none, nor 0.5's ``ecoMode`` off: its own look, REALM's on 1.9.
#: OVRTX_LEGACY_LOOK through ``REALM_OVRTX_SETTINGS`` re-authors both (the A/B arm against the 1.6.1 numbers).
OVRTX_AMBIENT_LINE = "float omni:rtx:rt:ambientLight:intensity = 1.0"
OVRTX_AMBIENT_COLOR = (0.1, 0.1, 0.1)
OVRTX_LEGACY_LOOK = "float omni:rtx:rt:ambientLight:intensity=1.0;bool omni:rtx:rt:ecoMode:enabled=false"
_ovrtx_draw = None        # the light draw of the scene being built (None: nominal ambient)
_ovrtx_authored = None    # (intensity, colour) last written into a render product, for read-back


#: The RenderProduct attributes of OVRTX's ambient term (what :func:`ovrtx_ambient` authors).
OVRTX_AMBIENT_INTENSITY, OVRTX_AMBIENT_COLOR_ATTR = "omni:rtx:rt:ambientLight:intensity", "omni:rtx:rt:ambientLight:color"


def ovrtx_ambient_value(light) -> tuple:
    "(intensity, colour) of OVRTX's ambient term under the light draw ``light``: Kit RTX's nominal, scaled and tinted."
    intensity, tint = light_draw(light)
    return intensity, tuple(c * t for c, t in zip(OVRTX_AMBIENT_COLOR, tint))


def note_ovrtx_draw(light) -> None:
    """A kept scene's render products now carry the draw ``light`` (written in place, ``realm.sim.relight``): what
    :func:`ovrtx_ambient_authored` reads back and what a camera product built later in this scene authors."""
    global _ovrtx_draw, _ovrtx_authored
    _ovrtx_draw = light or None
    _ovrtx_authored = ovrtx_ambient_value(light) if light else None


def ovrtx_ambient(text: str, light, required: bool = True) -> str:
    """The render-scope USD ``text`` with OVRTX's ambient term scaled and tinted by the light draw ``light``, as on Kit
    RTX; a product without the term (OVRTX 0.7, not ``required``) has none to follow and is returned as it is."""
    global _ovrtx_authored
    _ovrtx_authored = None
    if not light:
        return text
    if OVRTX_AMBIENT_LINE not in text:
        if required:
            raise RuntimeError("OVRTX render product no longer authors its ambient term where REALM scales it")
        return text
    intensity, color = _ovrtx_authored = ovrtx_ambient_value(light)
    return text.replace(OVRTX_AMBIENT_LINE,
                        f"float omni:rtx:rt:ambientLight:intensity = {intensity!r}\n"
                        f"        color3f omni:rtx:rt:ambientLight:color = ({color[0]!r}, {color[1]!r}, {color[2]!r})")


def ovrtx_ambient_authored():
    "(intensity, colour) the last render product was built with under a light draw, else None."
    return _ovrtx_authored


def with_product_settings(text: str, lines) -> str:
    "The render product ``text`` with the settings ``lines`` authored before its ordered vars."
    anchor = "        rel orderedVars"
    if anchor not in text:
        raise RuntimeError("OVRTX render product layout changed; cannot apply REALM_OVRTX_SETTINGS")
    return text.replace(anchor, "".join(f"        {line}\n" for line in lines) + anchor, 1)


def install_ovrtx_product_settings(full_res: bool, light=None, settings: EngineSettings | None = None):
    """Hook isaaclab_ov's per-camera RenderProduct: append ``REALM_OVRTX_SETTINGS``, follow the light draw; see ``full_res``.

    isaaclab_ov 3.0.0 builds it in ``ovrtx_usd.build_render_scope_usd``; Isaac Lab main in
    ``build_render_product_as_string``, which ``ovrtx_renderer`` imports by name (both bindings are wrapped)."""
    global _ovrtx_draw
    _ovrtx_draw = light or None
    lines = ovrtx_product_settings(settings=settings)
    if not full_res and not any("dlss:execMode" in line for line in lines):
        # DLSS auto upscales from a fraction of the output, losing detail twice at reduced size; native AA stays in noise.
        lines.append('token omni:rtx:post:dlss:execMode = "rtxaa"')
    import sys

    from isaaclab_ov.renderers import ovrtx_usd

    legacy = hasattr(ovrtx_usd, "build_render_scope_usd")
    name = "build_render_scope_usd" if legacy else "build_render_product_as_string"
    current = getattr(ovrtx_usd, name)
    base = getattr(current, "__wrapped__", current)

    def build(*args, **kwargs):
        text = base(*args, **kwargs)
        if legacy:   # 0.5 authors the ambient term itself
            return with_product_settings(ovrtx_ambient(text, _ovrtx_draw), lines)
        return ovrtx_ambient(with_product_settings(text, lines), _ovrtx_draw, required=False)

    build.__wrapped__ = base
    setattr(ovrtx_usd, name, build)
    renderer = sys.modules.get("isaaclab_ov.renderers.ovrtx_renderer")
    if renderer is not None and getattr(renderer, name, None) in (current, base):
        setattr(renderer, name, build)
    print(f"ovrtx: render product settings {lines} ({OVRTX_SETTINGS_ENV}); ambient follows {_ovrtx_draw}", flush=True)


#: Kit RTX global settings per 1.x render mode; ``quality`` / ``fast`` are built by :func:`render_preset`.
RTX_RENDER_MODES = {
    # 1.x sim_config.set_rendering_mode("pt"): interactive path tracing, 8 spp, denoised.
    "pt": dict(carb_settings={
        "/rtx/rendermode": "PathTracing",
        "/rtx/pathtracing/spp": 8,
        "/rtx/pathtracing/totalSpp": 8,
        "/rtx/pathtracing/useDirectLightingCache": False,
        "/rtx/pathtracing/optixDenoiser/enabled": True,
    }),
    # 1.x "r": raytraced lighting with reflections / GI / shadows / AO / DLSS off.
    "r": dict(
        enable_translucency=True,
        enable_reflections=False,
        enable_global_illumination=False,
        antialiasing_mode="Off",
        enable_dlssg=False,
        enable_direct_lighting=True,
        samples_per_pixel=1,
        enable_shadows=False,
        enable_ambient_occlusion=False,
        ambient_light_intensity=1.0,
    ),
    # Isaac Lab 3.0.0: isaaclab_physx/renderers/isaac_rtx_renderer_cfg.py:50.
    "rt": dict(antialiasing_mode="DLAA"),
}


def rtx_render_mode_settings(render_mode: str) -> dict:
    "The Kit RTX global-settings fields of a render mode (``rt`` for any mode without its own entry)."
    return dict(RTX_RENDER_MODES.get(render_mode, RTX_RENDER_MODES["rt"]))


def render_preset(name, knobs):
    'Camera renderer settings: "quality" (GI, reflections, AO, translucency) or "fast"; ``knobs``: BimanualKnobs.'
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from isaaclab_physx.renderers import IsaacRtxRendererGlobalSettingsCfg as G

    on = name == "quality"
    carb = {"/rtx/rendermode": knobs.rendermode} if knobs.rendermode else None
    return IsaacRtxRendererCfg(
        colorize_semantic_segmentation=False,
        global_settings=G(
            enable_translucency=on,
            enable_reflections=on,
            enable_global_illumination=on,
            enable_ambient_occlusion=on,
            enable_shadows=True,
            antialiasing_mode=knobs.aa or ("DLAA" if on else "DLSS"),
            carb_settings=carb,
        )
    )


def build_renderer_cfg(preset, full_res: bool, light=None):
    """The camera ``RendererCfg`` for the preset (every REALM camera); OVRTX's ambient term follows the light draw ``light``."""
    if preset.renderer == "ovrtx":
        from isaaclab_ov.renderers import OVRTXRendererCfg

        install_ovrtx_product_settings(full_res, light)

        # Mode ``r`` drops shadows; OVRTX has no path-tracing, GI or reflection switch (ovrtx_renderer_cfg.py:21-61),
        # so ``quality`` and ``fast`` both keep shadows, like ``rt``.
        return OVRTXRendererCfg(enable_shadows=preset.render_mode != "r", colorize_semantic_segmentation=False)
    if preset.renderer == "newton_warp":
        from isaaclab_newton.renderers import NewtonWarpRendererCfg

        return NewtonWarpRendererCfg(enable_shadows=False, enable_textures=True,
                                     colorize_semantic_segmentation=False)
    if preset.renderer == "isaacsim_rtx":
        if preset.render_mode in ("quality", "fast"):
            return render_preset(preset.render_mode, BimanualKnobs())
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import (
            IsaacRtxRendererGlobalSettingsCfg,
        )

        settings = IsaacRtxRendererGlobalSettingsCfg(**rtx_render_mode_settings(preset.render_mode))
        return IsaacRtxRendererCfg(global_settings=settings, colorize_semantic_segmentation=False)
    raise ValueError(f"unhandled renderer {preset.renderer!r}")
