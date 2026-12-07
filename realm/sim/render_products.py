"""Renderer history on a rebound DROID wave: renderers that keep it across ``Camera.reset`` restart it.

OVRTX keeps each render product's temporal history and its own simulation clock through ``Camera.reset`` (its
reset only drains pending captures), so a rebound wave's first frames depended on what was rendered before.
ovrtx's public ``Renderer.reset(time)`` clears that history and re-bases the clock, the state a fresh build
starts in. A rebind that cannot do this safely is refused (:class:`RebindRefused`) and the caller builds the
wave fresh.
"""
from __future__ import annotations

import importlib.metadata

#: Installed package versions the reset path was verified with (Isaac Lab's backend registry, isaaclab_ov's
#: ``OVRTXRenderer.backend.renderer`` and ovrtx's ``Renderer.reset``).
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
    """Restart the history of every renderer ``cameras`` render through when ``renderer`` keeps it; the count reset.

    Each camera's backend is the one ``sim.get_or_create_backend(camera.cfg.renderer_cfg)`` returns (Isaac Lab
    3.0.0 SimulationContext; one per renderer config, shared by its cameras). Raises :class:`RebindRefused` when
    ``versions`` are not the pinned ones (before any reset) or when a reset raises.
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
