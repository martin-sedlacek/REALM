"""Simulation presets: physics backend + renderer + physics dt + decimation, as one object.

Host-importable: only the ``build_*`` functions import isaaclab. ``decimation * physics_dt == 1 / CONTROL_HZ``.
Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab/app/sim_launcher.py:108   _make_physics_cfg -- the physics selector names
  isaaclab/sim/simulation_cfg.py:37  SimulationCfg(dt, device, render_interval, physics, ...)
  isaaclab_physx/physics/physx_manager_cfg.py:33 PhysxCfg(bounce_threshold_velocity, friction_correlation_distance)
  isaaclab/physics/physics_manager_cfg.py:38     PhysxAutoCfg(isaacsim_physx=, ovphysx=)
  isaaclab_ov/physics/ovphysx_manager_cfg.py     OvPhysxCfg
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from realm.config.engine import EngineSettings, settings_or_env
from realm.config.shared import CONTROL_HZ
from realm.robots import registry
from realm.sim import solvers
from realm.sim.newton_setup import reset_hooks

# Re-exported: callers and tests import the Newton and renderer builders from here (``presets.newton_mjwarp_cfg``
# is looked up here by build_physics_cfg, so a test may replace it on this module).
from realm.sim.newton_cfg import (  # noqa: F401
    DROID_TRIANGLE_PAIRS_PER_WORLD,
    MJWARP_NCONMAX,
    MJWARP_NJMAX,
    NEWTON_COLLIDE_HZ,
    NEWTON_CONTACT_GAP,
    NEWTON_GEOM_SOLIMP,
    NEWTON_IMPRATIO,
    NEWTON_TRIANGLE_PAIRS_DEFAULT,
    droid_newton_fields,
    mjwarp_overrides,
    mjwarp_solver_fields,
    newton_collision_decimation,
    newton_mjwarp_cfg,
    newton_substeps,
    newton_triangle_pairs,
    set_mjwarp_model_rows,
    set_newton_contact_gap,
    tune_newton_contacts,
)
from realm.sim.render_cfg import (  # noqa: F401
    OVRTX_AMBIENT_COLOR,
    OVRTX_AMBIENT_LINE,
    OVRTX_SETTINGS_ENV,
    build_renderer_cfg,
    install_ovrtx_product_settings,
    ovrtx_ambient,
    ovrtx_ambient_authored,
    ovrtx_product_settings,
)

#: Isaac Lab physics selectors (sim_launcher._make_physics_cfg) by family; Newton's include the solvers the engine
#: registry's presets add (``realm.sim.solvers``).
SOLVER_PHYSICS = solvers.physics()
NEWTON_PHYSICS = ("newton_mjwarp", "newton_vbd", *SOLVER_PHYSICS)
PHYSX_PHYSICS = ("physx", "isaacsim_physx", "ovphysx")
PHYSICS_BACKENDS = NEWTON_PHYSICS + PHYSX_PHYSICS
RENDERERS = ("ovrtx", "isaacsim_rtx", "newton_warp")
RENDER_MODES = ("rt", "pt", "r", "quality")

#: DROID's physics tick and ticks per control step, one setting for both engines (decimation * dt == 1 / CONTROL_HZ).
#: The impedance law updates once per tick (every 8.3 ms); Newton solves each tick in ``NEWTON_SUBSTEPS`` steps.
DROID_PHYSICS_DT, DROID_DECIMATION = 1.0 / 120.0, 8


@dataclass(frozen=True)
class SimPreset:
    name: str
    physics: str                 # one of PHYSICS_BACKENDS
    renderer: str                # one of RENDERERS
    physics_dt: float
    decimation: int
    render_mode: str = "rt"      # 1.x quality knob rt | pt | r, or quality (GI, reflections, AO)
    device: str = "cuda:0"
    #: Whether a kept scene takes the next V-LIGHT draw in place (light writes, ``realm.sim.relight``) instead of a
    #: fresh build per wave. Measured per physics + renderer pair; see each preset's value in ``PRESETS``.
    light_in_place: bool = False

    def __post_init__(self):
        if self.physics not in PHYSICS_BACKENDS:
            raise ValueError(f"preset {self.name}: physics {self.physics!r} not in {PHYSICS_BACKENDS}")
        if self.renderer not in RENDERERS:
            raise ValueError(f"preset {self.name}: renderer {self.renderer!r} not in {RENDERERS}")
        if self.render_mode not in RENDER_MODES:
            raise ValueError(f"preset {self.name}: render_mode {self.render_mode!r} not in {RENDER_MODES}")
        if self.decimation < 1:
            raise ValueError(f"preset {self.name}: decimation must be >= 1")
        if abs(self.decimation * self.physics_dt - 1.0 / CONTROL_HZ) > 1e-9:
            raise ValueError(
                f"preset {self.name}: decimation ({self.decimation}) * physics_dt ({self.physics_dt}) "
                f"must equal 1/CONTROL_HZ = {1.0 / CONTROL_HZ}")
        validate_combination(self.physics, self.renderer, self.name)

    @property
    def physics_family(self) -> str:
        return physics_family(self.physics)

    @property
    def reset_hooks(self):
        "What this preset's physics needs around ``sim.reset()`` (:func:`realm.sim.newton_setup.reset_hooks`)."
        return reset_hooks(self.physics_family)

    @property
    def control_dt(self) -> float:
        return self.decimation * self.physics_dt

    @property
    def needs_kit(self) -> bool:
        """Whether the Isaac Sim / Kit runtime is required (Kit renderer or Isaac Sim PhysX)."""
        return needs_kit(self.physics, self.renderer)

    @property
    def slews_targets(self) -> bool:
        "Whether joint position targets are slewed per substep (:func:`slews_targets`)."
        return slews_targets(self.physics_family)


def physics_family(physics: str) -> str:
    "``newton`` or ``physx`` (both engines)."
    return "newton" if physics in NEWTON_PHYSICS else "physx"


def slews_targets(family: str) -> bool:
    """Whether the env moves joint position targets toward their goal per physics substep (both engines): MuJoCo-Warp
    has no joint velocity limit, so Newton does (``realm.sim.arrays.slew_step``); PhysX applies its own."""
    return family == "newton"


def needs_kit(physics: str, renderer: str) -> bool:
    "Whether a physics + renderer pair needs the Isaac Sim / Kit runtime (both engines)."
    return renderer == "isaacsim_rtx" or physics == "isaacsim_physx"


def validate_combination(physics: str, renderer: str, name: str = "") -> None:
    """The process-boundary rules of sim_launcher._validate_runtime (3.0.0, lines 503-538), both engines."""
    where = f"preset {name}: " if name else ""
    if renderer == "ovrtx" and physics == "isaacsim_physx":
        raise ValueError(f"{where}OVRTX is kitless and cannot run with Isaac Sim PhysX "
                         "(use isaacsim_rtx, or physics=ovphysx / newton_mjwarp)")
    if physics == "ovphysx" and renderer == "isaacsim_rtx":
        raise ValueError(f"{where}OvPhysX is kitless and cannot run with the Kit renderer")


#: The presets whose physics Isaac Lab builds; :data:`DEFINED_PRESETS` adds the registry's solver presets.
BUILT_IN_PRESETS = {
    # light_in_place: on OVRTX the in-place frames equal a fresh build's (V-LIGHT GPU gate G2: pass).
    "newton": SimPreset("newton", "newton_mjwarp", "ovrtx", DROID_PHYSICS_DT, DROID_DECIMATION, light_in_place=True),
    # Pinned to Isaac Sim PhysX: PhysxAutoCfg would resolve a --no_render run to kitless OvPhysX, another solver.
    # light_in_place False: on Kit RTX the in-place frames were 2-5 grey levels brighter than a fresh build's on
    # 5-14% of pixels (V-LIGHT GPU gate G1: fail), so each V-LIGHT wave builds fresh (maintainer decision D2).
    "physx": SimPreset("physx", "isaacsim_physx", "isaacsim_rtx", DROID_PHYSICS_DT, DROID_DECIMATION,
                       light_in_place=False),
    # light_in_place False: the Warp renderer was not measured in place.
    "smoke": SimPreset("smoke", "newton_mjwarp", "newton_warp", DROID_PHYSICS_DT, DROID_DECIMATION),
}
#: Every preset REALM defines: the built-in ones and each solver preset of the engine registry (its physics and
#: renderer at DROID's tick; light_in_place not measured). :data:`PRESETS` holds the ones this tree carries.
DEFINED_PRESETS = {**BUILT_IN_PRESETS, **{
    name: SimPreset(name, entry["physics"], entry["renderer"], DROID_PHYSICS_DT, DROID_DECIMATION)
    for name, entry in registry.solver_presets().items()}}


def carried(listed) -> dict:
    "The defined presets ``listed`` names (the engine registry's ``presets``), in definition order."
    return {name: preset for name, preset in DEFINED_PRESETS.items() if name in listed}


PRESETS = carried(registry.presets())
PRESET_NAMES = tuple(PRESETS)

#: The default preset of every entry point (PhysX + Kit RTX), named only here; tests/test_cluster_launchers.py pins it.
DEFAULT_PRESET = "physx"
assert DEFAULT_PRESET in PRESETS


def light_in_place(physics: str, renderer: str) -> bool:
    """``light_in_place`` of the preset that runs ``physics`` + ``renderer`` (both engines: the shared engine's backend
    names the same pairs); False for a pair no preset measured, which builds every V-LIGHT wave fresh."""
    return any(p.light_in_place for p in PRESETS.values() if (p.physics, p.renderer) == (physics, renderer))


def resolve_preset(name, physics=None, renderer=None, render_mode=None, device=None) -> SimPreset:
    """``--sim_preset`` (+ ``--physics`` / ``--renderer``) -> SimPreset; every physics keeps DROID's one tick."""
    if name is None:
        name = DEFAULT_PRESET
    if isinstance(name, SimPreset):
        preset = name
    else:
        if name not in PRESETS:
            raise ValueError(f"unknown sim preset {name!r}; choose from {PRESET_NAMES}")
        preset = PRESETS[name]
    changes = {}
    if physics is not None and physics != preset.physics:
        if physics not in PHYSICS_BACKENDS:
            raise ValueError(f"unknown physics backend {physics!r}; choose from {PHYSICS_BACKENDS}")
        changes["physics"] = physics
    if renderer is not None and renderer != preset.renderer:
        if renderer not in RENDERERS:
            raise ValueError(f"unknown renderer {renderer!r}; choose from {RENDERERS}")
        changes["renderer"] = renderer
    if render_mode is not None:
        changes["render_mode"] = render_mode
    if device is not None:
        changes["device"] = device
    if changes:
        changes["name"] = preset.name + "+" + ",".join(f"{k}={v}" for k, v in changes.items())
        if "physics" in changes or "renderer" in changes:
            # Another physics or renderer takes that pair's measured value, not the base preset's.
            changes["light_in_place"] = light_in_place(changes.get("physics", preset.physics),
                                                       changes.get("renderer", preset.renderer))
        preset = dataclasses.replace(preset, **changes)
    return preset


def resolve_preset_from_args(args) -> SimPreset:
    """``resolve_preset`` from a parsed namespace (``sim_preset``, ``physics``, ``renderer``, ``rendering_mode``)."""
    ns = vars(args) if not isinstance(args, dict) else args
    return resolve_preset(ns.get("sim_preset") or DEFAULT_PRESET, physics=ns.get("physics"),
                          renderer=ns.get("renderer"), render_mode=ns.get("rendering_mode"),
                          device=ns.get("device"))


# The shared engine's selection (realm.sim.shared_backend.resolve builds its Backend from these parts).

#: The shared engine's selector aliases: every PhysX name means Isaac Sim PhysX there (never kitless OvPhysX); a
#: solver preset's name and its physics selector both mean its physics.
SHARED_PHYSICS_ALIASES = {"physx": "isaacsim_physx", "isaacsim_physx": "isaacsim_physx",
                          "newton": "newton_mjwarp", "newton_mjwarp": "newton_mjwarp",
                          **{alias: entry["physics"] for name, entry in registry.solver_presets().items()
                             for alias in (name, entry["physics"])}}
#: The shared engine's renderer of a Newton selection that names none (``--physics newton_mjwarp`` alone).
SHARED_NEWTON_RENDERER = "ovrtx"


def shared_preset_parts(sim_preset: str) -> tuple:
    "(physics, renderer) of a preset name for the shared engine (its 15 Hz DROID timing is not taken)."
    if sim_preset not in PRESETS:
        raise ValueError(f"unknown sim preset {sim_preset!r}; choose from {tuple(PRESETS)}")
    preset = PRESETS[sim_preset]
    return SHARED_PHYSICS_ALIASES.get(preset.physics, preset.physics), preset.renderer


def resolve_shared(sim_preset=None, physics=None, renderer=None) -> tuple:
    """The shared engine's ``--sim_preset`` (+ overrides) -> (physics, renderer); Newton physics alone renders with OVRTX."""
    base_physics, base_renderer = shared_preset_parts(DEFAULT_PRESET if sim_preset is None else sim_preset)
    if physics is not None:
        if physics not in SHARED_PHYSICS_ALIASES:
            raise ValueError(f"the shared engine supports --physics {tuple(SHARED_PHYSICS_ALIASES)}, not {physics!r}")
        physics = SHARED_PHYSICS_ALIASES[physics]
    physics = physics or base_physics
    if renderer is None:
        # PhysX needs Kit: an explicit isaacsim_physx keeps RTX; Newton without a Newton preset renders with kitless OVRTX.
        renderer = ("isaacsim_rtx" if physics == "isaacsim_physx"
                    else base_renderer if physics_family(base_physics) == "newton" else SHARED_NEWTON_RENDERER)
    return physics, renderer



#: Isaac Sim PhysX scene settings per engine (isaaclab_physx/physics/physx_manager_cfg.py:33); DROID's fixed here.
DROID_PHYSX = dict(bounce_threshold_velocity=0.01, friction_correlation_distance=0.00625)


def shared_physx(knobs) -> dict:
    "The shared engine's PhysX settings for a robot's ``BimanualKnobs``."
    return dict(enable_ccd=True, friction_correlation_distance=knobs.friction_corr,
                bounce_threshold_velocity=knobs.bounce, solve_articulation_contact_last=knobs.contact_last)


def physx_cfg(settings: dict, deterministic: bool = False):
    """``PhysxCfg`` of one engine's settings; ``deterministic``: PhysicsCfg flag (physics_manager_cfg.py:40, physx_manager.py:860)."""
    from isaaclab_physx.physics import PhysxCfg

    return PhysxCfg(**settings, deterministic=deterministic)


def build_physics_cfg(preset: SimPreset, deterministic: bool = False, num_envs: int = 1,
                      settings: EngineSettings | None = None):
    """The preset's ``PhysicsCfg``; ``deterministic``: Newton RUN_TO_RUN (newton_manager.py:1359/1483), PhysX (physx_manager.py:860)."""
    if preset.physics == "newton_mjwarp":
        settings = settings_or_env(settings)
        return newton_mjwarp_cfg(deterministic, **droid_newton_fields(preset.physics_dt, num_envs, settings),
                                 settings=settings)
    if preset.physics in SOLVER_PHYSICS:
        # A solver the registry adds: its builder module (container only) builds the config, on DROID's fields.
        return solvers.builder(preset.physics).droid_physics_cfg(preset, deterministic, num_envs,
                                                                 settings_or_env(settings))
    if preset.physics == "newton_vbd":
        from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg

        return NewtonCfg(solver_cfg=VBDSolverCfg(), num_substeps=1, deterministic=deterministic)
    if preset.physics == "isaacsim_physx":
        return physx_cfg(DROID_PHYSX, deterministic)
    if preset.physics == "ovphysx":
        from isaaclab_ov.physics import OvPhysxCfg

        return OvPhysxCfg(deterministic=deterministic)
    if preset.physics == "physx":
        # "physx" is automatic: Isaac Sim PhysX when Kit runs (the Kit renderer), OvPhysX when kitless.
        from isaaclab.physics import PhysxAutoCfg
        from isaaclab_ov.physics import OvPhysxCfg

        return PhysxAutoCfg(
            isaacsim_physx=physx_cfg(DROID_PHYSX, deterministic),
            ovphysx=OvPhysxCfg(deterministic=deterministic),
            deterministic=deterministic,
        )
    raise ValueError(f"unhandled physics backend {preset.physics!r}")


def build_simulation_cfg(preset: SimPreset, deterministic: bool = False, num_envs: int = 1,
                         settings: EngineSettings | None = None):
    """``isaaclab.sim.SimulationCfg`` for the preset (render_interval = decimation); ``num_envs`` sizes Newton's shared buffers."""
    from isaaclab.sim import SimulationCfg

    return SimulationCfg(
        dt=preset.physics_dt,
        device=preset.device,
        render_interval=preset.decimation,
        physics=build_physics_cfg(preset, deterministic, num_envs, settings),
    )
