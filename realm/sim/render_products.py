"""Renderer history on a rebound DROID wave: renderers that keep it across ``Camera.reset`` restart it.

OVRTX keeps each render product's temporal history and clock through ``Camera.reset``, so a rebound wave's first
frames would depend on what was rendered before; ``Renderer.reset(time)`` restores a fresh build's state. A rebind
that cannot do this safely raises :class:`RebindRefused` and the caller builds the wave fresh.
"""
from __future__ import annotations

import importlib.metadata

#: Package versions the reset path was verified with (it reaches into isaaclab_ov and ovrtx internals).
PINNED_VERSIONS = {"isaaclab": "28.0.0", "isaaclab_ov": "5.1.5", "ovrtx": "0.5.1.385782"}
#: Renderers that keep history across ``Camera.reset``; a rebind resets them.
HISTORY_RENDERERS = ("ovrtx",)


class RebindRefused(RuntimeError):
    "A rebind that cannot be done safely; the caller builds the wave fresh."


def installed_versions() -> dict:
    "{package: installed version or None} for every package in :data:`PINNED_VERSIONS`."
    versions = {}
    for name in PINNED_VERSIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def reset_render_history(sim, cameras: dict, renderer: str, versions: dict) -> int:
    """Restart the history of every renderer backend ``cameras`` use when ``renderer`` keeps it; returns the count.

    Raises :class:`RebindRefused` when ``versions`` are not the pinned ones (before any reset) or a reset raises.
    """
    if renderer not in HISTORY_RENDERERS or not cameras:
        return 0
    if versions != PINNED_VERSIONS:
        raise RebindRefused(f"renderer history is reset only with {PINNED_VERSIONS}, found {versions}")
    backends = {}
    for camera in cameras.values():
        backend = sim.get_or_create_backend(camera.cfg.renderer_cfg)
        backends[id(backend)] = backend
    for backend in backends.values():
        try:
            # VERIFY-IN-CONTAINER: ovrtx/_src/renderer.py:1135 Renderer.reset; isaaclab_ov ovrtx_renderer.py:303.
            backend.backend.renderer.reset(0.0)
        except Exception as exc:
            raise RebindRefused(f"renderer history reset failed: {type(exc).__name__}: {exc}") from exc
    return len(backends)
