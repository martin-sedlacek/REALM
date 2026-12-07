"""The REALM evaluation engine: `repeats` rollouts of one (task, perturbation), in waves of `num_envs`."""
# One numpy Generator seeded from `seed` per evaluate() call feeds every build_plan in order: same seed, same plans.
# SUPPORTED_TASKS / SUPPORTED_PERTURBATIONS stay top-level list literals: tests and batch scripts ast.parse them.

from __future__ import annotations

import logging
import os
import time
import copy
from dataclasses import dataclass, field, replace
from functools import partial
from operator import attrgetter
from typing import Any, Optional

import numpy as np

from realm.assets.shipped import engine_plan, object_assets
from realm.config.shared import CONTROL_DT, SETTLE_S, TERMINAL_STEPS, WARMUP_RENDERS, spawn_drop_m
from realm.environments.availability import droid_robot, require_droid_task_execution
from realm.environments.planner import PlanRequest, default_background
from realm.environments.stream_preflight import plan_stream, waves as wave_partition
from realm.environments.waves import wave_plans, wave_size
from realm.inference.client import InferenceClient, PolicyChunks
from realm.metrics import EpisodeMetrics
from realm.performance import Timings
from realm.realm_logging import (
    DROID_VIDEO_FPS,
    VideoRecorder,
    append_plan_line,
    append_trajectory,
    append_video,
    close_parquets,
    droid_plan_line,
    save_results,
    scenes_path,
    write_plan_line,
)
from realm.robots.registry import is_shared_robot, shared_driver
from realm.rollout import DroidPolicy, DroidReads, droid_commands, droid_row, gripper_is_inverted, resolve_task
from realm.policy_conventions import DEFAULT_UNNORM_KEY
from realm.run_config import RenderConfig, RunConfig
from realm.run_state import prepare_cell
from realm.sim import launcher
from realm.sim.background_plan import STUDIO_LOOK, validate_background
from realm.sim.shared_backend import resolve
from realm.sim.presets import PRESET_NAMES
from realm.sim.layout import reusable
from realm.sim.render_products import RebindRefused
from realm.sim.render_schedule import RenderSchedule
from realm.version import file_sha256, git_revision, realm_version, source_sha256
from realm.video import ffmpeg_executable
from realm.wave import EnvWave, StageProgress, WaveConfig, WaveSinks, run_wave

log = logging.getLogger("realm")

#: Task, stage, robot and object configs; overridable per call with `config_root=`.
DEFAULT_CONFIG_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")


# The list index is the --task_id / --perturbation_id: the published order, parked drawer twins included.
SUPPORTED_TASKS = [
    "put_green_block_into_bowl",  # 0
    "put_banana_into_box",        # 1
    "rotate_marker",              # 2
    "rotate_mug",                 # 3
    "pick_spoon",                 # 4
    "pick_water_bottle",          # 5
    "stack_cubes",                # 6
    "push_switch",                # 7
    "open_drawer",                # 8
    "close_drawer",               # 9
]

SUPPORTED_PERTURBATIONS = [
    "Default",   # 0
    "V-AUG",     # 1
    "V-VIEW",    # 2
    "V-SC",      # 3
    "V-LIGHT",   # 4
    "S-PROP",    # 5
    "S-LANG",    # 6
    "S-MO",      # 7
    "S-AFF",     # 8
    "S-INT",     # 9
    "B-HOBJ",    # 10
    "SB-NOUN",   # 11
    "SB-VRB",    # 12
    "VB-POSE",   # 13
    "VB-MOBJ",   # 14
    "VSB-NOBJ",  # 15
    "V-BG",      # 16
]

#: ``--sim_preset`` choices: the presets this tree carries (``realm/config/engines.yaml``, as ``resolve_preset``).
SIM_PRESET_NAMES = PRESET_NAMES


def _import_stack():
    """The container-only modules, imported on first use so this module stays host-importable."""
    try:
        from realm.assets.catalog import Catalog
        from realm.environments.env import droid_env
        from realm.environments.planner import build_plan
        from realm.sim.object_usd import _body_count_factory
        from realm.sim.presets import resolve_preset
    except ImportError as exc:
        raise ImportError(
            "realm.eval.evaluate() needs the simulator stack (realm.sim, realm.environments.env, "
            f"realm.environments.planner, realm.assets.catalog): {exc}. Run inside the REALM "
            "container; on the host only the planner-level tests can run.") from exc
    return Catalog, droid_env, build_plan, resolve_preset, _body_count_factory


#: Arguments one engine does not read, as (RunConfig attribute path, the value it must keep): refused when given,
#: never dropped. "droid": what only DROID reads (the shared engine refuses it), "shared" the reverse.
ENGINE_ONLY = {
    "droid": {"multi_view": ("cameras.multi_view", False), "max_render_interval": ("render.max_render_interval", RenderConfig.max_render_interval),
              "config_root": ("config_root", None), "fresh_scenes": ("fresh_scenes", False)},
    "shared": {"rendering_mode": ("render.quality", RenderConfig.quality), "head_stereo": ("render.head_stereo", False),
               "jpeg": ("policy.jpeg", True), "unnorm_key": ("policy.unnorm_key", DEFAULT_UNNORM_KEY),
               "render_passes": ("render.shared_passes", None), "video_every": ("render.video_every", RenderConfig.video_every),
               "backend": ("backend", None)},
}


def _refuse(config, only, engine):
    "Raise for an argument of ``only`` (an ``ENGINE_ONLY`` entry) that ``config`` changed from its value."
    for name, (path, value) in only.items():
        if attrgetter(path)(config) != value:
            raise ValueError(f"{name} is not an argument of the {engine} engine (robot {config.robot})")


def _evaluate_shared_engine(config):
    """The one hand-off to the shared engine's driver (``realm.shared_eval``): arguments it does not honour are
    refused, never dropped."""
    if config.control not in (None, "joint"):
        raise ValueError("bimanual policies use absolute joint targets; UnifoLM performs its own IK")
    _refuse(config, ENGINE_ONLY["droid"], "shared")
    sim_preset = config.sim_preset
    preset_name = sim_preset if sim_preset is None or isinstance(sim_preset, str) else sim_preset.name
    requested, launched = resolve(preset_name, config.physics, config.renderer), launcher.active_backend()
    if (requested.physics, requested.renderer) != (launched.physics, launched.renderer):
        raise ValueError(f"the shared engine runs the launched backend {launched.physics} + {launched.renderer}, "
                         f"not the requested {requested.physics} + {requested.renderer}; select it at launch "
                         "(realm.sim.launcher.start / --sim_preset --physics --renderer)")
    return shared_driver().run(config)


def evaluate(
        task_id=0,
        perturbation_id=0,
        repeats=None,
        max_steps=None,
        horizon=None,
        model_type=None,
        port=None,
        host=None,
        log_dir=None,
        *,
        num_envs=None,
        resume=None,
        multi_view=False,
        no_record=False,
        no_render=False,
        task_cfg_path=None,
        robot=None,
        control=None,
        render_on_demand=True,
        n_pre_obs_renders=RenderConfig.n_pre_obs_renders,
        max_render_interval=RenderConfig.max_render_interval,
        sim_preset=None,
        physics=None,
        renderer=None,
        seed=None,
        device="cuda:0",
        config_root=None,
        depth=False,
        segmentation=False,
        perf=(),
        background=None,
        batched=False,
        full_res=None,
        fresh_scenes=False,
        perturbation=None,
        rendering_mode=None,
        head_stereo=False,
        jpeg=True,
        unnorm_key=DEFAULT_UNNORM_KEY,
        render_passes=None,
        video_every=RenderConfig.video_every,
        backend=None,
):
    """Evaluate one policy on one (task, perturbation): `repeats` rollouts, `num_envs` at a time; the result rows.
    The robot picks the engine (DROID's, or the shared one for a shared profile, ``realm.robots.registry``); an argument
    left None takes ``realm.run_config.entry_defaults("api", robot)``; one the engine does not read is refused."""
    # Runs inside realm.sim.launcher.launch(...) (shared robots: .start); `model_type` is taken verbatim.
    config = RunConfig.from_evaluate_kwargs(locals(), SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    if is_shared_robot(config.robot):
        return _evaluate_shared_engine(config)
    _refuse(config, ENGINE_ONLY["shared"], "DROID")
    return _evaluate_droid(config)


def _evaluate_droid(config):
    task, task_cfg_path = resolve_task(config.task_id, config.task, SUPPORTED_TASKS, name_includes_config=True)
    require_droid_task_execution(task_cfg_path, robot=droid_robot(config.robot, config.config_root))
    if min(config.repeats, config.num_envs, config.max_steps, config.policy.horizon) < 1:
        raise ValueError("rollout counts and horizon must be positive")
    if config.cameras.record:
        ffmpeg_executable()     # a recording run without an encoder stops here, before the stack and the build
    Catalog, droid_env, build_plan, resolve_preset, body_count_factory = _import_stack()
    config_root = config.config_root or DEFAULT_CONFIG_ROOT
    preset = resolve_preset(config.sim_preset, physics=config.physics, renderer=config.renderer) \
        if config.sim_preset is None or isinstance(config.sim_preset, str) else config.sim_preset
    task_cfg_path = _resolve_task_cfg_path(task_cfg_path, config_root)
    perturbation = config.perturbation
    os.makedirs(config.log_dir, exist_ok=True)
    version = realm_version()
    background = default_background(task_cfg_path, config_root) if config.background is None else config.background
    validate_background(background, droid=True)
    if background == STUDIO_LOOK and perturbation in ("V-LIGHT", "V-BG"):
        raise ValueError(f"--background {STUDIO_LOOK} replaces the stage lights and the background "
                         f"they perturb; it cannot be combined with {perturbation}")
    config = replace(config, background=background,
                     num_envs=wave_size(perturbation, "droid", config.num_envs, background))
    rng = np.random.default_rng(config.seed)
    catalog = Catalog.load()
    if config.policy.batched and config.policy.model_type not in ("openpi", "debug"):
        raise ValueError("DROID batching supports openpi and debug")

    request = PlanRequest(task_cfg_path, perturbation, config.num_envs, rng, catalog=catalog, config_root=config_root,
                          robot=config.robot, multi_view=config.cameras.multi_view, control=config.control,
                          seed=config.seed, full_res=config.render.full_res)
    # A46.2: the whole stream, on a copy of the generator (the run's draws are untouched), before any scene exists
    preflight = replace(request, rng=copy.deepcopy(rng))
    plan_stream(lambda ids: build_plan(replace(preflight, num_envs=len(ids), run_ids=ids)),
                wave_partition(config.repeats, config.num_envs), cell=f"{config.robot}/{task}/{perturbation}",
                seed=config.seed, repeats=config.repeats)

    started = time.perf_counter()
    timings = Timings.from_perf(config.perf)
    simulation = _simulation_record(config, preset, catalog)
    results = prepare_cell(config.log_dir, task, perturbation,
                           config.droid_identity(version, simulation, file_sha256(task_cfg_path)), resume=config.resume)
    run = _DroidRun(config, task, preset, droid_env, results, timings, start=len(results))
    if not config.resume and os.path.exists(run.scenes_path):
        os.remove(run.scenes_path)
    if run.start == config.repeats:
        save_results(results, run.reports_dir, task, perturbation)
        return results
    first_wave_start = _replay_completed_waves(build_plan, request, run.start)
    policy = config.policy
    run.clients = [InferenceClient(policy.model_type, host=policy.host, port=policy.port)
                   for _ in range(1 if policy.batched else config.num_envs)]
    body_count = body_count_factory(catalog)
    try:
        for wave_start in range(first_wave_start, config.repeats, config.num_envs):
            run_ids = list(range(wave_start, min(wave_start + config.num_envs, config.repeats)))
            log.info(f"[eval] wave: rollouts {run_ids[0]}..{run_ids[-1]} ({len(run_ids)} env(s))")
            plan = build_plan(replace(request, num_envs=len(run_ids), run_ids=run_ids))
            _journal(run, plan, run_ids, simulation, version)
            # The plan as this engine spawns it, so the wave rules count the bodies that will exist.
            plan = engine_plan(plan, preset.physics_family)
            # A wave the engine's layout refuses runs one env at a time, same plan (realm.environments.waves).
            for wave_plan in wave_plans(plan, preset.physics_family, body_count):
                if wave_plan.run_ids and all(run.committed(run_id) for run_id in wave_plan.run_ids):
                    continue        # a resumed partial wave: its finished one-env scenes are not rebuilt
                run.wave(wave_plan, list(wave_plan.run_ids))
    finally:
        run.close()

    save_results(results, run.reports_dir, task, perturbation)
    if results:
        sr = float(np.mean([float(r["binary_SR"]) for r in results]))
        tp = float(np.mean([float(r["task_progression"]) for r in results]))
        log.info(f"[eval] DONE {len(results)} rollouts in {time.perf_counter() - started:.1f}s "
                 f"-- SR={sr:.3f} TP={tp:.3f}")
    log.info("Done!")
    return results


def _simulation_record(config, preset, catalog):
    "The ``simulation`` record of every plan line and of the run manifest."
    simulation = execution_record(preset, config.cameras, config.device, config.perf, catalog)
    policy = config.policy
    simulation["policy"] = dict(model_type=policy.model_type, horizon=policy.horizon, batched=policy.batched)
    simulation["background"] = config.background
    simulation["reset"] = dict(spawn_drop_m=spawn_drop_m(preset.physics_family), settle_s=SETTLE_S)
    return simulation


def _journal(run, plan, run_ids, simulation, version):
    "Each pending rollout's plan line, written BEFORE the scene is built so a build that dies leaves it."
    config = run.config
    for spec in plan.env_specs:  # V-BG's room wins over the run's background
        spec.extras.setdefault("background", config.background)
    for i, run_id in enumerate(run_ids):
        if run.committed(run_id):
            continue
        record = dict(simulation, background=plan.env_specs[i].extras["background"])
        append_plan_line(config.log_dir, run.task, config.perturbation,
                         droid_plan_line(plan, i, run_id, run.task, config.perturbation, config.seed, version, record))


@dataclass
class _DroidRun:
    """One DROID (task, perturbation) cell while it runs: the scene kept between waves, clients and report."""

    config: RunConfig
    task: str
    preset: Any
    droid_env: Any
    results: list
    timings: Timings
    start: int
    clients: list = field(default_factory=list)
    env: Any = None
    recorders: list = field(default_factory=list)
    results_filename: Optional[str] = None
    rebind_refusals: set = field(default_factory=set)

    def __post_init__(self):
        self.reports_dir = os.path.join(self.config.log_dir, "reports")
        self.results_filename = os.path.join(self.reports_dir, f"{self.task}_{self.config.perturbation}.csv")
        self.scenes_path = scenes_path(self.config.log_dir, self.task, self.config.perturbation)

    def committed(self, run_id):
        "Whether a resumed run already holds this rollout's report row."
        return run_id < self.start

    def wave(self, plan, run_ids):
        "Build (or rebind) the scene for ``plan``, step it and write the rows of ``run_ids``."
        config, perf = self.config, self.config.perf
        env, scene, reason = self._scene(plan)
        line = dict(run_ids=[int(r) for r in run_ids], scene=scene, reason=reason, fresh_scenes=config.fresh_scenes)
        wave_env = EnvWave(env, WARMUP_RENDERS, partial(droid_commands, inverted=gripper_is_inverted(
            config.policy.model_type)), render=config.cameras.render)
        self.recorders = [None if not config.cameras.record or self.committed(run_id) else VideoRecorder(DROID_VIDEO_FPS)
                          for run_id in run_ids]
        count, reads = len(run_ids), DroidReads(env)
        sinks = WaveSinks(
            EpisodeMetrics(count, CONTROL_DT, terminal_steps=TERMINAL_STEPS, release_is_not_a_drop=True),
            StageProgress(wave_env.stage_names, count), reads,
            RenderSchedule(config.render.n_pre_obs_renders,
                           config.render.max_render_interval if config.cameras.record else None,
                           every_step=not config.render.render_on_demand),
            self.recorders, self.timings)
        wave_started = time.perf_counter()
        chunks = PolicyChunks(self.clients, count, config.policy.horizon, batched=config.policy.batched,
                              parallel="parallel_inference" in perf)
        try:
            run = run_wave(wave_env, DroidPolicy(chunks, reads),
                           WaveConfig(run_ids, config.max_steps), sinks)
        finally:
            chunks.shutdown()
            # after the reset: the engine values B-HOBJ wrote (base x the plan's factors), per env and object
            physics = getattr(env, "applied_physics", None)
            write_plan_line(self.scenes_path, dict(line, physics=physics) if physics else line)
        log.info(f"[eval] wave stepped {run.steps} times in {time.perf_counter() - wave_started:.1f}s")
        for i, run_id in enumerate(run_ids):
            if not self.committed(run_id):
                self._write(run, env, i, run_id)
        for client in self.clients:
            client.reset()

    def _scene(self, plan):
        """(env, "rebound" | "built", why a possible rebind was refused or None) for ``plan``'s wave."""
        reason = None
        if self.env is not None and not self.config.fresh_scenes and reusable(
                self.env.built_plan, plan, light_in_place=self.preset.light_in_place):
            try:
                self.env.rebind(plan)
                return self.env, "rebound", None
            except RebindRefused as exc:
                reason = str(exc)
                if reason not in self.rebind_refusals:
                    self.rebind_refusals.add(reason)
                    log.warning(f"[eval] scene reuse: building this wave fresh: {exc}")
        if self.env is not None:
            self.env.close()
            self.env = None
        with self.timings.measure("build"):
            self.env = self.droid_env(plan, self.preset, self.config.cameras, self.config.device, perf=self.config.perf,
                                      full_res=self.config.render.full_res, timings=self.timings)
        return self.env, "built", reason

    def _write(self, run, env, i, run_id):
        "Rollout ``run_id``'s row, video and trajectories; the report is rewritten after every rollout."
        config, task = self.config, self.task
        entry = droid_row(env, run, i, run_id, config.policy.model_type, task, config.perturbation)
        recorder = self.recorders[i]
        with self.timings.measure("artifacts"):
            if recorder is not None:
                video_bytes = recorder.get_video_bytes()
                entry["video"] = video_bytes
                append_video(config.log_dir, task, config.perturbation, run_id, video_bytes)
                recorder.cleanup()
            append_trajectory(config.log_dir, task, config.perturbation, run_id, run.trajectory("qpos", i),
                              run.trajectory("actions", i))
        self.results.append(entry)
        self.results_filename = save_results(self.results, self.reports_dir, task, config.perturbation,
                                             filename=self.results_filename)
        log.info(f"[eval]   run {run_id}: SR={entry['binary_SR']} TP={entry['task_progression']} "
                 f"stage={entry['stage']} steps={entry['steps']} col_env={entry['collisions_env']}")

    def close(self):
        for recorder in self.recorders:
            if recorder is not None:
                recorder.cleanup()
        if self.env is not None:
            self.env.close()
        close_parquets()
        for client in self.clients:
            client.close()
        self.timings.write(self.config.log_dir)


def _replay_completed_waves(build_plan, request, first_run_id):
    """Replay the completed waves' plan draws (draw order kept); the interrupted wave's original start."""
    num_envs = request.num_envs
    waves_done = first_run_id // num_envs
    for wave in range(waves_done):
        build_plan(replace(request, run_ids=list(range(wave * num_envs, (wave + 1) * num_envs))))
    if first_run_id % num_envs:
        log.info(f"[eval] resume: replaying partial wave from rollout {waves_done * num_envs}; "
                 f"preserving rows before {first_run_id}")
    return waves_done * num_envs


def execution_record(preset, cameras, device, perf, catalog):
    """What a plan alone does not fix about a run, recorded per plan line."""
    return {
        "preset": preset.name, "physics": preset.physics, "renderer": preset.renderer,
        "object_assets": object_assets(preset.physics_family),
        "render_mode": preset.render_mode, "physics_dt": preset.physics_dt, "decimation": preset.decimation,
        "device": device, "cameras": cameras._asdict(), "perf": sorted(perf),
        "catalogue_sha256": file_sha256(catalog.meta["path"]), "git_commit": git_revision(), "source_sha256": source_sha256(),
    }


def _resolve_task_cfg_path(task_cfg_path, config_root):
    """A task config path relative to `<config_root>/tasks/` becomes absolute; anything else passes through."""
    if os.path.isabs(task_cfg_path):
        return task_cfg_path
    candidate = os.path.join(config_root, "tasks", task_cfg_path)
    return candidate if os.path.exists(candidate) else task_cfg_path

