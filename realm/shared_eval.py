"""Bimanual rollouts using REALM's plan, report, trajectory and video writers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from realm.config.knobs import BimanualKnobs, ClientSettings
from realm.environments.shared_planner import build_plan, refuse_empty_clutter
from realm.environments.planner import default_background
from realm.environments.task_specs import load_spec
from realm.environments.shared_plan import SharedPlan
from realm.environments.stream_preflight import plan_stream, waves as wave_partition
from realm.environments.twin_transfer import is_twin, shared_view
from realm.environments.waves import wave_size
from realm.inference.chunks import ChunkClient
from realm.inference.policy import PolicyOptions, make_policy
from realm.metrics import EpisodeMetrics, failing_stage, failure_events, motion_fields, result_row
from realm.performance import Timings
from realm.realm_logging import (
    VideoRecorder,
    append_plan_line,
    append_trajectory,
    append_video,
    bimanual_plan_line,
    close_parquets,
    registry_sha256,
    save_results,
)
from realm.robots.manipulators import ROBOTS
from realm.run_config import RunConfig, films
from realm.run_state import prepare_cell
from realm.sim import launcher
from realm.sim.background_plan import validate_background
from realm.sim.rooms import rooms_for_plan
from realm.sim.render_schedule import RenderSchedule
from realm.sim.lights import light_rebinds
from realm.sim.render_products import RebindRefused
from realm.sim.step_rules import wave_light
from realm.version import realm_version, source_sha256
from realm.video import ffmpeg_executable
from realm.wave import EnvWave, StageProgress, WaveConfig, WaveSinks, run_wave

#: Websocket policies whose server can answer one request for the whole wave.
BATCHED_MODEL_TYPES = ("openpi", "openpi_g1", "openpi_yam", "yamlab", "lbm")
#: Cameras a rollout video shows, left to right, when the profile renders them.
VIDEO_VIEWS = ("head_left", "head_right", "left_wrist", "right_wrist")

log = logging.getLogger("realm")


def run(config):
    """One shared-engine cell, ``config`` resolved by ``realm.eval.evaluate``; ``backend`` None: the launched one."""
    from realm.environments.env import shared_env

    return _evaluate(replace(config, backend=config.backend or launcher.active_backend()), shared_env)


@dataclass
class _Cell:
    "One (task, perturbation) cell of the shared engine while it runs."

    config: RunConfig
    spec: dict
    start: int
    results: list
    timings: Timings

    @property
    def name(self):
        return self.spec["name"]

    @property
    def root(self):
        return Path(self.config.log_dir)

    @property
    def stereo(self):
        return self.config.render.head_stereo or self.config.policy.model_type == "lbm"

    def save(self):
        save_results(self.results, str(self.root / "reports"), self.name, self.config.perturbation)


def _evaluate(config, shared_env):
    twin = is_twin(config.task)
    config = _twin_config(config) if twin else config
    _check(config)
    # a twin plans from its DROID config (twin_transfer.build_plan); its wave dict is the plan's shared_view
    spec = None if twin else load_spec(config.task)
    config = replace(config, num_envs=wave_size(config.perturbation, "shared", config.num_envs, config.background))
    timings = Timings.from_perf(config.perf)
    rng = np.random.default_rng(config.seed)
    profile = ROBOTS[config.robot](knobs=BimanualKnobs.from_env())
    profile.full_res = config.render.full_res
    name = Path(config.task).parent.name if twin else spec["name"]
    # A46.2: every wave is planned up front on the run's generator, before any scene exists
    plans = plan_stream(lambda ids: build_plan(config.task if twin else spec, profile, rng, ids, config.perturbation,
                                               config.background, seed=config.seed),
                        wave_partition(config.repeats, config.num_envs), cell=f"{config.robot}/{name}/{config.perturbation}",
                        seed=config.seed, repeats=config.repeats)
    refuse_empty_clutter(plans)   # A51.2: a V-SC stream that substitutes nothing is a declared refusal
    views = [shared_view(plan, profile) for plan in plans]
    spec = spec or views[0]["task"]
    identity = config.shared_identity(realm_version(), source_sha256(), spec, views[0]["configuration"],
                                      config.backend.journal(), registry_sha256())
    results = prepare_cell(Path(config.log_dir), spec["name"], config.perturbation, identity, resume=config.resume)
    cell = _Cell(config, spec, len(results), results, timings)
    waves = [(view, SharedPlan.from_dict(view)) for view in views]
    _journal(cell, waves, profile, plans if twin else [None] * len(plans))
    if cell.start == config.repeats:
        cell.save()
        return results
    _run_waves(cell, [(plan, typed) for plan, typed in waves if typed.episodes[-1].run_id >= cell.start], shared_env)
    return results


def _twin_config(config):
    "A twin cell's configuration: the stage's own background when none is given, one env per wave (twin_transfer)."
    background = config.background or default_background(config.task)
    if config.num_envs != 1:
        log.warning(f"[shared] a DROID twin runs one env per wave, not --num_envs {config.num_envs}: "
                    "twin_transfer.build_plan plans one env")
    return replace(config, background=background, num_envs=1)


def _check(config):
    if min(config.repeats, config.num_envs, config.max_steps, config.policy.horizon, config.render.video_every) < 1:
        raise ValueError("rollout counts, horizon and video interval must be positive")
    if not config.cameras.render and config.policy.model_type != "debug":
        raise ValueError("vision policies require cameras")
    if config.policy.batched and config.policy.model_type not in BATCHED_MODEL_TYPES:
        raise ValueError("batched inference requires a shared openpi/YAM/LBM websocket policy")
    validate_background(config.background)
    if films(config.cameras):
        ffmpeg_executable()     # a recording run without an encoder stops here, before the plans and the build


def _journal(cell, waves, profile, sources):
    """Every pending rollout is journaled before any scene is built (prepare_cell kept the committed prefix); a twin
    wave records its ``ScenePlan`` (``sources``, None for a native wave) as ``wave_setup`` does."""
    config, backend = cell.config, cell.config.backend
    policy = config.policy
    simulation = dict(
        physics=backend.physics, **({"renderer": backend.renderer} if backend.journal() else {}),
        physics_hz=profile.gripper_physics_hz(profile.physics_hz, backend.family), control_hz=profile.control_hz,
        render=config.render.quality, cameras=config.cameras.render, head_stereo=cell.stereo, device=config.device,
        depth=config.cameras.depth, segmentation=config.cameras.segmentation, perf=sorted(config.perf),
        policy=dict(model_type=policy.model_type, horizon=policy.horizon,
                    batched=policy.batched or policy.model_type == "lbm", jpeg=policy.jpeg),
    )
    for (plan, typed), source in zip(waves, sources):
        for i, episode in enumerate(typed.episodes):
            if episode.run_id >= cell.start:
                append_plan_line(str(cell.root), cell.name, config.perturbation,
                                 bimanual_plan_line(plan, i, config.seed, simulation, cell.name, source=source))


def _policy_options(config, num_envs):
    policy = config.policy
    return PolicyOptions(policy.host, policy.port, policy.horizon, num_envs, policy.batched, policy.jpeg,
                         policy.unnorm_key, parallel="parallel_inference" in config.perf,
                         clients=ClientSettings.from_env())


def _run_waves(cell, waves, shared_env):
    "Build (or keep) the scene and the policy for each wave, run it and save its rows."
    config = cell.config
    env = policy = None
    try:
        for plan, typed in waves:
            run_ids = typed.run_ids
            # A V-BG wave spawns only its own room (realm.sim.rooms.rooms_for_plan); a V-LIGHT wave's draw is written
            # into the kept scene (SharedReader.relight) where the backend's preset takes it in place
            # (SimPreset.light_in_place), any other light change builds.
            other_scene = env is not None and (env.room_names != rooms_for_plan(plan, env.background)
                                               or not light_rebinds(env.light, wave_light(plan),
                                                                    config.backend.light_in_place))
            if env is not None and not other_scene and env.num_envs == len(run_ids) and env.spec == plan["task"]:
                try:
                    env.rebind(plan)
                except RebindRefused as exc:
                    log.warning(f"[shared] scene reuse: building this wave fresh: {exc}")
                    other_scene = True
            if env is None or env.num_envs != len(run_ids) or env.spec != plan["task"] or other_scene:
                if policy is not None:
                    policy.close()
                    policy = None
                if env is not None:
                    env.close()
                    env = None
                with cell.timings.measure("build"):
                    env = shared_env(cell.spec, robot=config.robot, num_envs=len(run_ids), seed=config.seed,
                                  perturbation=config.perturbation, background=config.background,
                                  render=config.render.quality, cameras=config.cameras.render,
                                  head_stereo=cell.stereo, plan=plan, record_plan=False, device=config.device,
                                  depth=config.cameras.depth, segmentation=config.cameras.segmentation,
                                  perf=config.perf, backend=config.backend, full_res=config.render.full_res,
                                  timings=cell.timings)
                policy = make_policy(config.policy.model_type, env.robot, _policy_options(config, env.num_envs))
                if hasattr(policy, "attach"):  # a client that reads the scene (the table under its start pose)
                    policy.attach(env)
            policy.reset()
            for row in _run_wave(env, policy, run_ids, config, cell.name, skip_before=cell.start,
                                 timings=cell.timings):
                cell.results.append(row)
                cell.save()
    finally:
        if policy is not None:
            policy.close()
        if env is not None:
            env.close()
        close_parquets()
        cell.timings.write(cell.root)


class SharedReads:
    "The shared engine's reads of a wave (``realm.wave.WaveReads``): state, scorer and fingers after each step."

    def __init__(self, env):
        self.env = env

    def state(self, obs):
        return obs["state"]

    def hands(self, active):
        fingers = self.env.scorer.fingers
        return np.concatenate([fingers[side][0] for side in self.env.robot.sides], axis=1)

    def contacts(self, active):
        return self.env.collision_read()

    def status(self, active):
        return self.env.scorer.grasped(), self.env.scorer.placed()

    def unrendered(self, obs):
        return dict(obs, state=self.env.policy_state())

    def held(self, obs, blown):
        "Non-finite worlds' state zeroed, so the wave's batch can still go to the policy."
        return dict(obs, state=np.where(blown[:, None], 0.0, obs["state"]))

    def faults(self):
        "Envs whose last object or hand pose read was unusable although ``state`` is finite (``Env.pose_faults``)."
        return self.env.pose_faults

    def blanked(self):
        "Envs whose views stayed blank too long (``Env.blank_faults``)."
        return self.env.blank_faults

    def diverged(self):
        "Envs whose finite state left what physics allows (``Env.divergence``, a ``realm.sim.divergence`` reason)."
        return self.env.divergence

    def placed_fraction(self):
        return self.env.scorer.placed_fraction()

    def film(self, recorder, obs, i):
        "Every view at its rendered resolution and aspect ratio, in one row (realm_logging.view_row)."
        recorder.add_row([obs["images"][k][i] for k in VIDEO_VIEWS if k in obs["images"]])


def _run_wave(env, policy, run_ids, config, task, *, skip_before=0, timings=None):
    """Run one wave of ``env`` (rollouts before ``skip_before`` are committed) and write it; its report rows."""
    timings = timings or Timings()
    count, root, video_every = env.num_envs, Path(config.log_dir), config.render.video_every
    no_record = not films(config.cameras)
    recorders = [None if no_record or rid < skip_before else VideoRecorder(env.robot.control_hz / video_every)
                 for rid in run_ids]
    passes = config.render.render_passes
    sinks = WaveSinks(EpisodeMetrics(count, 1.0 / env.control_hz), StageProgress(env.stage_names, count),
                      SharedReads(env),
                      RenderSchedule(passes, None if no_record else video_every, fixed_cadence=True,
                                     every_step=passes < 0, cameras=env.cameras),
                      recorders, timings)
    wave = WaveConfig(run_ids, config.max_steps, skip=[rid < skip_before for rid in run_ids],
                      hold=np.tile(env.robot.start_canonical(), (count, 1)),
                      query_inactive=not ("skip_finished_inference" in config.perf and isinstance(policy, ChunkClient)))
    try:
        run = run_wave(EnvWave(env), policy, wave, sinks)
        rows = []
        with timings.measure("artifacts"):
            for i, rid in enumerate(run_ids):
                if rid < skip_before:
                    continue
                rows.append(_row(env, run, i, rid, config, task))
                append_trajectory(str(root), task, config.perturbation, rid, run.trajectory("qpos", i),
                                  run.trajectory("actions", i))
                if recorders[i] is not None:
                    append_video(str(root), task, config.perturbation, rid, recorders[i].get_video_bytes())
        return rows
    finally:
        for recorder in recorders:
            if recorder is not None:
                recorder.cleanup()


def _row(env, run, i, rid, config, task):
    "Env ``i``'s report row of the finished ``run`` (``realm.wave.WaveRun``)."
    states, ee = run.trajectory("qpos", i), run.trajectory("hands", i)
    for channel, values in (("qpos", states), ("hands", ee)):
        bad = np.flatnonzero(~np.isfinite(np.asarray(values, float)).all(axis=1))
        if len(bad):  # a diverged world: its metrics are NaN, say where it started
            print(f"[realm] run {rid} (env {i}): {channel} non-finite from control step {bad[0]} "
                  f"of {run.lengths[i]}", flush=True)
    joints = [c for c in range(env.robot.action_dim) if c not in env.robot.gripper_indices]
    stages, reached = env.stage_names, list(run.progress.timestamps[i])
    metrics, collisions = run.metrics, env.collisions is not None
    fault, reason = run.sim_fault(i, run.done[i])
    return result_row(
        run_id=rid, task=task, perturbation=config.perturbation, instruction=env.prompts[i],
        model=config.policy.model_type, robot=env.plan["robot"],
        binary_SR=float(run.done[i]),
        task_progression=len(reached) / len(stages),
        stage="SUCCESS" if run.done[i] else fault or failing_stage({s: s in reached for s in stages}, False),
        sim_fault_reason=reason,
        task_progression_timestamps=run.progress.timestamps[i],
        placed_fraction=float(run.placed_at_end[i]),
        steps=int(run.lengths[i]),
        **motion_fields(states[:, joints], run.trajectory("actions", i)[:, joints], ee, metrics.dt),
        object_drops=metrics.object_drops(i),
        collisions_self=int(metrics.collisions[i, 0]) if collisions else None,
        collisions_env=int(metrics.collisions[i, 1]) if collisions else None,
        **metrics.contact_force_fields(i),
        **failure_events(metrics.initial_poses[i], metrics.final_poses[i],
                         {o["name"]: o["role"] for o in env.spec["objects"]},
                         env.table_top_z + float(env.scene.env_origins[i][2])),
        placeholders=env.placeholders, unsupported=env.scorer.unsupported, **run.overflow_fields(i),
    )
