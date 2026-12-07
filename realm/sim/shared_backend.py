"""Physics backend and camera renderer of the shared engine (host-importable selection)."""
# Isaac Lab 3.0.0: isaaclab_physx/physics/physx_manager_cfg.py:33 (PhysxCfg), isaaclab_newton/physics/
# newton_manager_cfg.py (NewtonCfg), mjwarp_manager_cfg.py, isaaclab_ov/renderers/ovrtx_renderer_cfg.py:21.


from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from realm.config.engine import SharedEngineSettings
from realm.sim import presets, solvers
from realm.sim.newton_setup import reset_hooks
from realm.sim.presets import (DEFAULT_PRESET, RENDERERS, SHARED_PHYSICS_ALIASES, needs_kit, physics_family,
                               resolve_shared, shared_preset_parts, slews_targets, validate_combination)
from realm.sim.render_cfg import render_preset

#: The physics the shared engine runs: Isaac Sim PhysX, MuJoCo-Warp and each solver the registry's presets add.
PHYSICS = ("isaacsim_physx", "newton_mjwarp", *presets.SOLVER_PHYSICS)


@dataclass(frozen=True)
class Backend:
    physics: str = "isaacsim_physx"
    renderer: str = "isaacsim_rtx"
    deterministic: bool = False

    def __post_init__(self):
        if self.physics not in PHYSICS:
            raise ValueError(f"the shared engine supports physics {PHYSICS}, not {self.physics!r}")
        if self.renderer not in RENDERERS:
            raise ValueError(f"the shared engine supports renderers {RENDERERS}, not {self.renderer!r}")
        validate_combination(self.physics, self.renderer)

    @property
    def family(self) -> str:
        return physics_family(self.physics)

    @property
    def is_historical(self) -> bool:
        "Isaac Sim PhysX + RTX, the engine every pre-backend plan and report was produced with."
        return (self.physics, self.renderer) == ("isaacsim_physx", "isaacsim_rtx")

    @property
    def needs_kit(self) -> bool:
        return needs_kit(self.physics, self.renderer)

    @property
    def reset_hooks(self):
        "What this backend's physics needs around ``sim.reset()`` (:func:`realm.sim.newton_setup.reset_hooks`)."
        return reset_hooks(self.family)

    @property
    def light_in_place(self) -> bool:
        "Whether a kept scene takes the next V-LIGHT draw in place (:func:`realm.sim.presets.light_in_place`)."
        return presets.light_in_place(self.physics, self.renderer)

    @property
    def slews_targets(self) -> bool:
        "Whether joint position targets are slewed per substep (:func:`realm.sim.presets.slews_targets`)."
        return slews_targets(self.family)

    def journal(self) -> dict:
        "The plan-journal / resume-identity entries; empty for the historical PhysX + RTX engine."
        return {} if self.is_historical else dict(physics=self.physics, renderer=self.renderer)


_PHYSICS_ALIASES = SHARED_PHYSICS_ALIASES


def preset_backend(sim_preset: str) -> Backend:
    "The backend and renderer of a ``realm.sim.presets`` preset name (its 15 Hz DROID timing is not taken)."
    return Backend(*shared_preset_parts(sim_preset))


DEFAULT = preset_backend(DEFAULT_PRESET)


def resolve(sim_preset=None, physics=None, renderer=None, deterministic=False) -> Backend:
    """``--sim_preset`` (+ ``--physics`` / ``--renderer``) -> Backend; nothing given -> ``DEFAULT``."""
    return Backend(*resolve_shared(sim_preset, physics, renderer), bool(deterministic))


def resolve_from_args(args) -> Backend:
    ns = args if isinstance(args, dict) else vars(args)
    return resolve(ns.get("sim_preset"), ns.get("physics"), ns.get("renderer"), ns.get("deterministic", False))


# isaaclab cfg builders (container only)

def physics_cfg(backend: Backend, knobs, num_envs: int = 1, newton_substeps=None, *, physics_hz: float | None,
                settings: SharedEngineSettings | None = None):
    """SimulationCfg ``physics``; ``physics_hz`` (Hz) sets Newton's contact refresh, None only for the launch probe."""
    if backend.family == "physx":
        return presets.physx_cfg(presets.shared_physx(knobs), backend.deterministic)
    # Newton's mesh-contact reducer is one buffer for all worlds; an overflow leaves worlds NaN from the first step.
    override = (settings or SharedEngineSettings.from_env()).newton_substeps
    substeps = presets.newton_substeps(newton_substeps, override)
    # A solver the registry adds builds its own config (container only), at its own substeps.
    solver = solvers.builder(backend.physics) if backend.physics in presets.SOLVER_PHYSICS else None
    if solver is not None:
        substeps = solver.physics_substeps()
    fields = dict(num_substeps=substeps, max_triangle_pairs=presets.newton_triangle_pairs(num_envs),
                  collision_decimation=0 if physics_hz is None
                  else presets.newton_collision_decimation(physics_hz, substeps))
    if solver is not None:
        return solver.newton_cfg(backend.deterministic, **fields)
    return presets.newton_mjwarp_cfg(backend.deterministic, njmax=presets.MJWARP_NJMAX,
                                     nconmax=presets.MJWARP_NCONMAX, **fields)


def renderer_cfg(backend: Backend, render, knobs, full_res: bool, light=None):
    """Camera renderer: the shared engine's RTX settings, or the DROID builders for OVRTX / Warp."""
    if backend.renderer == "isaacsim_rtx":
        return render_preset(render, knobs)
    # OVRTX 3.0.0 has no GI / reflection switch: "quality" and "fast" both keep shadows.
    return presets.build_renderer_cfg(SimpleNamespace(renderer=backend.renderer, render_mode="rt"), full_res, light)


#: Spawned prim paths that Newton's USD import skips (:func:`newton_visual_only`).
_NEWTON_VISUAL_ONLY: set = set()


def newton_visual_only(spawn):
    """A purely visual USD payload's spawn config on Newton: kept on the stage, left out of the model."""
    # V-BG room colliders inside instance proxies cannot be disabled; their negative-scale meshes fail Newton's export.
    from isaaclab.sim.utils import clone

    newton_import_filter()
    base = spawn.func

    def spawn_fn(prim_path, spawn_cfg, *args, **kwargs):
        from isaaclab.sim.utils.queries import find_matching_prim_paths

        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        _NEWTON_VISUAL_ONLY.update(find_matching_prim_paths(str(prim_path)) or [str(prim.GetPath())])
        return prim

    return spawn.replace(func=clone(spawn_fn) if not hasattr(base, "__wrapped__") else spawn_fn)


def newton_import_filter():
    """Make Newton's USD import skip the :func:`newton_visual_only` prims; installed once per process."""
    # Isaac Lab has no per-asset exclusion (isaaclab_newton cloner/newton_clone_utils.py build_source_builders).
    import newton

    add_usd = newton.ModelBuilder.add_usd
    if getattr(add_usd, "_realm_filtered", False):
        return

    def add_usd_filtered(self, source, *args, ignore_paths=None, **kwargs):
        root = str(kwargs.get("root_path") or "/").rstrip("/") + "/"
        skipped = sorted(p for p in _NEWTON_VISUAL_ONLY if (p + "/").startswith(root))
        if skipped:
            ignore_paths = [*(ignore_paths or ()), *skipped]
        return add_usd(self, source, *args, ignore_paths=ignore_paths, **kwargs)

    add_usd_filtered._realm_filtered = True
    newton.ModelBuilder.add_usd = add_usd_filtered
