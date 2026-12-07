"""Opening the Isaac Lab 3.0 runtime, once per process, for a DROID preset or a shared-engine backend (host-importable).

3.0.0 isaaclab/app/sim_launcher.py: ``launch_simulation`` (:595) starts the runtimes the configs found by ``scan``
(:321) name; a camera renderer counts only on a ``CameraCfg`` (``_is_kit_camera``, :144); ``enable_cameras`` :659.
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import tempfile
import traceback
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from realm.config.engine import EngineSettings, SharedEngineSettings
from realm.config.knobs import BimanualKnobs
from realm.config.shared import DEFAULT_SEED
from realm.sim.shared_backend import DEFAULT, Backend, physics_cfg, renderer_cfg, resolve_from_args
from realm.sim.presets import (
    SimPreset,
    build_renderer_cfg,
    build_simulation_cfg,
    physics_family,
    resolve_preset,
)

logger = logging.getLogger("realm.sim")

#: ``--deterministic`` of the active :func:`launch`, read by every wave's :func:`make_simulation_context`.
_deterministic_physics = False
#: The shared engine's launched backend and settings (``active_backend`` / ``active_settings``), set by :func:`launch`.
_BACKEND = None
_SETTINGS = None
#: The launch context :func:`start` entered, held for the life of the process (a dropped one closes Kit at once).
_LAUNCH = None


#: (flag names, kwargs) mirrored from isaaclab_physx.app.KitLauncher.add_launcher_args (3.0.0), host only.
HOST_LAUNCHER_FLAGS = [
    (("--device",), dict(type=str, default="cuda:0",
                         help='Simulation device: "cpu", "cuda" or "cuda:N".')),
    (("--visualizer", "--viz"), dict(type=str, default=None,
                                     help="Visualizer backends as CSV, or 'none' (headless).")),
    (("--livestream",), dict(type=int, default=-1, choices=(0, 1, 2))),
    (("--experience",), dict(type=str, default="")),
    (("--kit_args",), dict(type=str, default="")),
    (("--deterministic",), dict(action="store_true", default=False)),
    (("--verbose",), dict(action="store_true", default=False)),
    (("--info",), dict(action="store_true", default=False)),
]


#: Carb crash-reporter settings every launch hands Kit: breakpad writes the minidump and keeps it in Kit's dump directory
#: (``/crashreporter/dumpDir``), uncompressed, and uploads nothing (startup also skips re-uploading old dumps). Kit's
#: defaults zip the dump, upload it to services.nvidia.com and delete it; two startup crashes hung forever in the zip
#: step ("compressing N files ... for upload") and held their job step until scancel.
OFFLINE_CRASH_REPORTER = (
    "--/crashreporter/url=",
    "--/crashreporter/compressDumpFiles=false",
    "--/crashreporter/preserveDump=true",
    "--/crashreporter/skipOldDumpUpload=true",
)


def offline_crash_kit_args(kit_args: str | None) -> str:
    "``kit_args`` plus each :data:`OFFLINE_CRASH_REPORTER` setting it does not set itself (a caller's value wins)."
    given = (kit_args or "").split()
    named = {arg.partition("=")[0] for arg in given}
    return " ".join(given + [arg for arg in OFFLINE_CRASH_REPORTER if arg.partition("=")[0] not in named])


def add_realm_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Isaac Lab's launcher flags (``--device``, ``--viz``, ``--kit_args``, ``--deterministic``, ...); REALM's are the CLI's."""
    from isaaclab.app import add_launcher_args

    add_launcher_args(parser)


def add_launcher_flags(parser: argparse.ArgumentParser) -> bool:
    """Isaac Lab's launcher flags, from the real launcher when isaaclab is importable, else ``HOST_LAUNCHER_FLAGS``."""
    try:
        add_realm_launcher_args(parser)
    except ImportError:
        group = parser.add_argument_group(
            "launcher arguments (host fallback)",
            description="isaaclab is not importable here; these mirror Isaac Lab's launcher flags.")
        for flags, kwargs in HOST_LAUNCHER_FLAGS:
            group.add_argument(*flags, **kwargs)
        return False
    return True


def add_args(parser: argparse.ArgumentParser) -> None:
    "Shared-engine tooling: the launcher flags, plus ``--sim_preset`` / ``--physics`` / ``--renderer`` when absent."
    add_launcher_flags(parser)
    if "--physics" not in parser._option_string_actions:
        from realm.sim.presets import DEFAULT_PRESET, PRESET_NAMES
        from realm.sim.shared_backend import PHYSICS

        parser.add_argument("--sim_preset", default=None,
                            help=f"{' | '.join(PRESET_NAMES)} (realm.sim.presets); default: {DEFAULT_PRESET}")
        parser.add_argument("--physics", default=None,
                            help=f"{', '.join(PHYSICS[:-1])} or {PHYSICS[-1]}; default: the preset's")
        parser.add_argument("--renderer", default=None, help="isaacsim_rtx (PhysX default), ovrtx (Newton default) or newton_warp")


def active_backend() -> Backend:
    "The backend the running process was launched for (``backend.DEFAULT`` before ``launch``)."
    return _BACKEND or DEFAULT


def active_settings() -> SharedEngineSettings:
    "The shared engine's settings read at ``launch`` (from the environment now, before ``launch``)."
    return _SETTINGS or SharedEngineSettings.from_env()


def done(code=0):
    "End a shared-engine process (the runtime is never closed: it can hang on exit); prints ``BIMAN_DONE <code>``."
    sys.stdout.flush()
    print(f"BIMAN_DONE {code}", flush=True)
    os._exit(code)


def install_exit_hook():
    "An uncaught exception prints its traceback and ends the process through :func:`done` (1)."
    def hook(tp, val, tb):
        traceback.print_exception(tp, val, tb)
        sys.stderr.flush()
        done(1)

    sys.excepthook = hook


def start(args, cameras=None, full_res=None):
    """Launch the shared backend ``args`` selects for the rest of the process (:func:`done` ends it, an uncaught
    exception too); ``cameras`` None: not ``--no_render``; ``full_res`` None: ``--full-res``. The probe config."""
    ns = args if isinstance(args, dict) else vars(args)
    cameras = not ns.get("no_render", False) if cameras is None else cameras
    full_res = bool(ns.get("full_res", False)) if full_res is None else full_res
    global _LAUNCH
    _LAUNCH = launch(resolve_from_args(ns), args, cameras, full_res)
    cfg = _LAUNCH.__enter__()
    install_exit_hook()
    return cfg


class _LaunchProbe(SimpleNamespace):
    """The config tree ``launch_simulation`` scans: the SimulationCfg and one camera per renderer. A namespace: Isaac
    Lab main walks only dataclasses, namespaces, mappings and lists (sim_launcher._walk_runtime_configs), and a probe it
    cannot enter has no physics, so it falls back to the Kit runtime."""

    def __init__(self, sim_cfg, camera_cfg):
        super().__init__(sim=sim_cfg, camera=camera_cfg)


def launch_probe(sim_cfg, renderer_cfg=None) -> _LaunchProbe:
    """The physics cfg plus, with cameras, one 16 px probe camera with the renderer: RTX boots Kit, OVRTX stays kitless."""
    camera = None
    if renderer_cfg is not None:
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg

        camera = CameraCfg(prim_path="/World/_realm_launch_probe", width=16, height=16,
                           spawn=PinholeCameraCfg(), renderer_cfg=renderer_cfg)
    return _LaunchProbe(sim_cfg, camera)


def prepare_renderer(renderer: str, cameras: bool) -> None:
    "The OVRTX shader / derived-data caches a camera-rendering process needs (both engines)."
    if cameras and renderer == "ovrtx":
        ensure_ovrtx_shader_cache()
        ensure_ovrtx_datastore_cache()


def install_newton_patches() -> None:
    """REALM's Newton runtime patches, installed by :func:`launch` on both engines once the app is up; order pinned by
    tests/test_step_order.py. Newton 1.9 / MuJoCo-Warp 3.17 carry what 1.6.1 needed patched (MPR interior seeds and
    depth refinement, the free-body implicit solve, the elliptic-cone Hessian, a bounded midphase tile) and build their
    own manifolds (REALM's narrow-weld tracker no longer fits build_manifold): what stays is REALM's own behaviour,
    PhysX's depenetration bound and joint velocity caps, and the pad contacts."""
    from realm.sim.newton_depth_cap import install_newton_depth_cap
    from realm.sim.newton_pad_friction import install_newton_pad_friction
    from realm.sim.newton_velocity_limit import install_newton_velocity_limits

    from realm.sim.newton_compat import install_newton_compat

    install_newton_compat()   # Isaac Lab 3.0.0's Newton names on a newer Newton (realm.sim.newton_compat); missing-only
    install_newton_depth_cap()
    install_newton_velocity_limits()
    install_newton_pad_friction()


def engine_settings_line(settings: EngineSettings, env=None) -> str:
    """Run-log line of the engine probe knobs in effect: non-default fields and other set engine variables, or ``defaults``."""
    from realm.sim import solvers

    record = settings.record(env, solvers.settings(env))
    if not (record["non_default"] or record["other"]):
        return "[realm.sim] engine settings: defaults"
    return f"[realm.sim] engine settings: NON-DEFAULT {record['non_default']} other {record['other']}"


def report_engine_settings(settings: EngineSettings | None = None) -> EngineSettings:
    "Read the engine settings (default: the environment's), print their record line once, return them."
    settings = EngineSettings.from_env() if settings is None else settings
    print(engine_settings_line(settings), flush=True)
    return settings


def seed_from_args(ns, default: int = DEFAULT_SEED) -> int:
    "Seed every RNG from ``--seed`` (``default`` when the parser has none); returns the seed."
    seed = int(ns.get("seed", default))
    seed_everything(seed)
    return seed


def ensure_runtime_dir() -> str:
    """Point ``XDG_RUNTIME_DIR`` at an existing private directory when it names a missing one (NVIDIA NGX hangs otherwise)."""
    current = os.environ.get("XDG_RUNTIME_DIR")
    if current and os.path.isdir(current) and os.access(current, os.W_OK | os.X_OK):
        return current
    path = os.path.join(tempfile.gettempdir(), f"realm-xdg-{os.getuid()}")
    os.makedirs(path, mode=0o700, exist_ok=True)
    os.environ["XDG_RUNTIME_DIR"] = path
    logger.info(f"[realm.sim] XDG_RUNTIME_DIR {current!r} is unusable; using {path}")
    return path


#: Persistent Kit cache bind (scripts/run_apptainer.sh) that also holds the OVRTX driver shaders.
OVRTX_SHADER_CACHE_DIR = "/isaac-sim/kit/cache/ovrtx_shadercache"


def ensure_ovrtx_shader_cache() -> str | None:
    """Give OVRTX a persistent driver shader cache unless ``OVRTX_SHADER_CACHE_PATH`` is set (else it recompiles for minutes)."""
    if os.environ.get("OVRTX_SHADER_CACHE_PATH"):
        return os.environ["OVRTX_SHADER_CACHE_PATH"]
    parent = os.path.dirname(OVRTX_SHADER_CACHE_DIR)
    if not (os.path.isdir(parent) and os.access(parent, os.W_OK)):
        return None
    os.makedirs(OVRTX_SHADER_CACHE_DIR, exist_ok=True)
    os.environ["OVRTX_SHADER_CACHE_PATH"] = OVRTX_SHADER_CACHE_DIR
    return OVRTX_SHADER_CACHE_DIR


#: OVRTX (UJITSO) derived-data cache; its default inside the ovrtx wheel is cold on every container start.
OVRTX_DATASTORE_CACHE_DIR = "/isaac-sim/kit/cache/ovrtx_datastore"


def ensure_ovrtx_datastore_cache() -> str | None:
    """Point OVRTX's derived-data cache at the Kit cache bind, before ``redirect_shader_cache`` reads it; the directory or None."""
    path = os.environ.get("OVRTX_DATASTORE_CACHE_PATH")
    if not path:
        parent = os.path.dirname(OVRTX_DATASTORE_CACHE_DIR)
        if not (os.path.isdir(parent) and os.access(parent, os.W_OK)):
            return None
        path = OVRTX_DATASTORE_CACHE_DIR
    os.makedirs(path, exist_ok=True)
    try:
        from isaaclab_ov.renderers import ovrtx_shader_cache
    except ImportError:  # no OVRTX runtime in this process
        return None
    original = ovrtx_shader_cache.redirect_shader_cache
    if getattr(original, "_realm_datastore_cache", None) == path:
        return path

    def redirect_shader_cache(config):
        if getattr(config, "datastore_cache", None) is None:
            config.datastore_cache = f"local://{path}"
        return original(config)

    redirect_shader_cache._realm_datastore_cache = path
    ovrtx_shader_cache.redirect_shader_cache = redirect_shader_cache
    # ``ovrtx_renderer`` binds the name at import; patch it too when it is already loaded.
    renderer_module = sys.modules.get("isaaclab_ov.renderers.ovrtx_renderer")
    if renderer_module is not None and getattr(renderer_module, "redirect_shader_cache", None) is original:
        renderer_module.redirect_shader_cache = redirect_shader_cache
    return path


def seed_everything(seed: int) -> None:
    """numpy / random / torch (+cuda) from one seed; cudnn deterministic (1.x sim_config)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # host-side dry runs
        pass


def _probe(selection, cameras: bool, full_res: bool, settings: EngineSettings, shared: SharedEngineSettings):
    "The config tree ``launch_simulation`` scans: a DROID preset's SimulationCfg, or the shared backend's physics."
    if isinstance(selection, Backend):
        from isaaclab.sim import SimulationCfg

        knobs = BimanualKnobs()
        sim_cfg = SimulationCfg(physics=physics_cfg(selection, knobs, physics_hz=None, settings=shared))
        renderer = renderer_cfg(selection, "quality", knobs, full_res) if cameras else None
    else:
        sim_cfg = build_simulation_cfg(selection, _deterministic_physics, settings=settings)
        renderer = build_renderer_cfg(selection, full_res) if cameras else None
    return launch_probe(sim_cfg, renderer)


@contextmanager
def launch(selection, args=None, cameras: bool = True, full_res: bool = False):
    """Start the runtime(s) ``selection`` needs, a ``SimPreset`` (DROID) or a shared ``Backend``; yields the probe's
    ``SimulationCfg`` (``physx`` pins isaacsim_physx: sim_launcher.py:434)."""
    from isaaclab.app import launch_simulation

    global _deterministic_physics, _BACKEND, _SETTINGS
    if args is None:
        args = argparse.Namespace()
    ns = vars(args) if isinstance(args, argparse.Namespace) else args
    if isinstance(selection, (str, SimPreset)) or selection is None:
        # --physics / --renderer in the namespace win over the preset's parts (normally already resolved: a no-op).
        selection = resolve_preset(selection, physics=ns.get("physics"), renderer=ns.get("renderer"))
    settings = report_engine_settings()
    _SETTINGS = SharedEngineSettings.from_env()
    ensure_runtime_dir()
    prepare_renderer(selection.renderer, cameras)
    _deterministic_physics = bool(ns.get("deterministic", False))
    probe = _probe(selection, cameras, full_res, settings, _SETTINGS)

    # The probe already carries the physics; a namespace ``physics`` key would replace it in the scan (line 364).
    physics_arg = ns.pop("physics", None)
    device_arg = ns.get("device")
    if device_arg is not None and device_arg != getattr(selection, "device", device_arg):
        probe.sim.device = device_arg
    if cameras and selection.renderer == "isaacsim_rtx":
        ns["enable_cameras"] = True
    ns["kit_args"] = offline_crash_kit_args(ns.get("kit_args"))
    try:
        with launch_simulation(probe, args):
            if physics_arg is not None:
                ns["physics"] = physics_arg
            seed_from_args(ns)
            if physics_family(selection.physics) == "newton":
                install_newton_patches()
            _BACKEND = selection if isinstance(selection, Backend) else None
            logger.info(f"[realm.sim] launched {getattr(selection, 'name', 'shared')}: physics={selection.physics} "
                        f"renderer={selection.renderer}")
            yield probe.sim
    finally:
        if physics_arg is not None:
            ns["physics"] = physics_arg


def make_simulation_context(preset: SimPreset | None, sim_cfg=None, num_envs: int = 1):
    """A fresh in-memory stage and ``SimulationContext`` for one wave; the last must be cleared (simulation_context.py:104)."""
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationContext

    if SimulationContext.instance() is not None:
        raise RuntimeError("a SimulationContext already exists; close the previous env first")
    sim_utils.create_new_stage()
    cfg = sim_cfg if sim_cfg is not None else build_simulation_cfg(preset, _deterministic_physics, num_envs)
    return SimulationContext(cfg)
