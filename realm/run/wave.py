"""The one wave loop of both engines: what differs between them is passed in, never branched on (numpy only).

The simulator steps every env, so a finished or non-finite env is held: it repeats its last command and nothing
more is recorded. Rendering is one decision per wave: some active env queries next, or a video frame is due.
The state the policy is shown (``qpos``) is recorded before the step; status (grasps and drops, contacts, hands)
is read after it, from the state the step produced, as the stages are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Protocol
from collections.abc import Sequence

import numpy as np

from realm.results.metrics import EpisodeMetrics
from realm.common.performance import Timings
from realm.sim import solver_overflow
from realm.sim.divergence import REASONS
from realm.sim.render_schedule import RenderSchedule
from realm.results.trajectory import TrajectoryBuffer


#: The report ``stage`` of an env whose world went non-finite or whose step read was unusable.
PHYSICS_NAN = "PHYSICS_NAN"
#: The report ``stage`` of an env the wave ended because its views stayed blank (``camera_rules.check_blank``).
BLANK_FRAMES = "BLANK_FRAMES"
#: The report ``stage`` of an env whose state is finite but physically impossible (a body beyond the divergence
#: bound, or a joint far beyond its velocity limit).
PHYSICS_DIVERGED = "PHYSICS_DIVERGED"


class StepResult(NamedTuple):
    obs: Optional[Any]       # None when the step was not rendered
    stages: np.ndarray       # (N, K) bool, stage k passed
    success: np.ndarray      # (N,) bool


class WaveEnv(Protocol):
    num_envs: int
    control_hz: float
    stage_names: tuple

    def reset(self) -> Any: ...

    def step(self, actions: np.ndarray, render: bool, passes: int, ended: np.ndarray) -> StepResult: ...
    # ``ended``: (N,) envs that are finished, held or blown; the step simulates them but checks nothing of theirs.

    def object_poses(self) -> list: ...

    def collision_flags(self) -> Optional[np.ndarray]: ...    # (N, 2) self, environment

    def close(self) -> None: ...


class WaveReads(Protocol):
    """An engine's reads of a wave besides the step result."""

    def state(self, obs) -> np.ndarray:
        "(N, D) robot state in ``obs``: the ``qpos`` channel and the non-finite test."

    def hands(self, active: np.ndarray) -> np.ndarray:
        "(N, D) end-effector or finger positions now (the ``hands`` channel; rows of inactive envs unused)."

    def contacts(self, active: np.ndarray) -> Optional[tuple]:
        """((N, 2) (self, environment) contact flags, (N,) the force [N] behind the environment flag) now (rows of
        inactive envs unused), or None without sensors."""

    def status(self, active: np.ndarray) -> tuple:
        "(grasping (N,), placed): ``placed`` is (N,) bool or ``placed(released) -> (N,)``, read on a release."

    def unrendered(self, obs) -> Any:
        "The observation after a step that did not render, from the previous one."

    def held(self, obs, blown: np.ndarray) -> Any:
        "``obs`` as the policy may be shown it once the ``blown`` envs' state is non-finite."

    def faults(self) -> Optional[np.ndarray]:
        "(N,) bool: envs whose last step read was unusable although ``state`` is finite, or None when none can be."

    def blanked(self) -> Optional[np.ndarray]:
        "(N,) bool: envs whose views stayed blank too long (``camera_rules.check_blank``), or None without cameras."

    def diverged(self) -> np.ndarray:
        "(N,) int8 ``realm.sim.divergence`` reason per env (0: none): finite, but beyond what physics allows."

    def placed_fraction(self) -> Optional[np.ndarray]:
        "(N,) placed fraction now, or None when the engine does not measure it."

    def film(self, recorder, obs, i: int) -> None:
        "Hand env ``i``'s frame of ``obs`` to its video ``recorder``."


class EnvWave:
    """An env (``realm.environments.env.Env``) as a :class:`WaveEnv`, for both drivers: ``reset`` includes the robot's
    warm-up (``warmup_renders`` renders first); ``commands`` maps the policy's actions to the robot's (DROID's gripper
    convention, ``rollout.droid_commands``; None: as they are); ``render`` False never renders."""

    def __init__(self, env, warmup_renders: int = 0, commands=None, render: bool = True):
        self.env, self.warmup_renders, self.commands, self.render = env, warmup_renders, commands, render
        self.num_envs, self.control_hz, self.stage_names = env.num_envs, env.control_hz, tuple(env.stage_names)

    def reset(self):
        return self.env.warmup(self.warmup_renders, self.env.reset())

    def step(self, actions, render, passes, ended=None) -> StepResult:
        actions = actions if self.commands is None else self.commands(actions)
        return self.env.step(actions, render=render and self.render, passes=passes, ended=ended)

    def object_poses(self):
        return self.env.object_poses()

    def collision_flags(self, active=None):
        return self.env.collision_flags(active)

    def close(self):
        self.env.close()


@dataclass(frozen=True)
class WaveConfig:
    """How one wave runs: ``skip`` envs never run; ``hold`` rows before an env acts; ``query_inactive`` asks for
every env and holds afterwards."""

    run_ids: Sequence[int]
    max_steps: int
    skip: Optional[Sequence[bool]] = None
    hold: Optional[np.ndarray] = None
    query_inactive: bool = False


class StageProgress:
    "Each env's first step at which each stage passed (while the env was active); success is the env's own."

    def __init__(self, stage_names, num_envs):
        self.stage_names = tuple(stage_names)
        self.timestamps = [{} for _ in range(num_envs)]
        self._previous = np.zeros((num_envs, len(self.stage_names)), bool)

    def update(self, step, result: StepResult, active) -> np.ndarray:
        newly_passed = result.stages & ~self._previous & active[:, None]
        for i, k in zip(*np.nonzero(newly_passed)):
            self.timestamps[i].setdefault(self.stage_names[k], step)
        self._previous = result.stages
        return result.success


@dataclass
class WaveSinks:
    "Where one wave's measurements go, and the engine pieces that take them."

    metrics: EpisodeMetrics
    progress: StageProgress
    reads: WaveReads
    renders: RenderSchedule
    recorders: Sequence = ()  # per env; None: not filmed
    timings: Timings = field(default_factory=Timings)


@dataclass
class WaveRun:
    """Per env: ``done``, ``blown`` (non-finite or faulted: PHYSICS_NAN), ``blanked`` (blank views: BLANK_FRAMES),
``diverged`` (a ``realm.sim.divergence`` reason, 0 for none: PHYSICS_DIVERGED), ``lengths``, placed fraction, and
``qpos`` / ``actions`` / ``hands`` per active step; ``steps`` the wave's."""

    metrics: EpisodeMetrics
    progress: StageProgress
    trajectories: TrajectoryBuffer
    done: np.ndarray
    blown: np.ndarray
    lengths: np.ndarray
    placed_at_end: np.ndarray
    blanked: Optional[np.ndarray] = None
    diverged: Optional[np.ndarray] = None
    steps: int = 0
    overflow: Optional[solver_overflow.Overflow] = None

    def __post_init__(self):
        if self.blanked is None:
            self.blanked = np.zeros(len(self.done), bool)
        if self.diverged is None:
            self.diverged = np.zeros(len(self.done), np.int8)

    @property
    def ended(self) -> np.ndarray:
        "(N,) envs that act no more: finished, blown, blanked or diverged."
        return self.done | self.blown | self.blanked | (self.diverged > 0)

    def sim_fault(self, i, succeeded) -> tuple:
        "(report stage, ``sim_fault_reason``) of env ``i`` the simulator ended, or (None, None); a success stands."
        if succeeded:
            return None, None
        if self.blown[i]:
            return PHYSICS_NAN, None
        if self.blanked[i]:
            return BLANK_FRAMES, None
        if self.diverged[i]:
            return PHYSICS_DIVERGED, REASONS[int(self.diverged[i])]
        return None, None

    def overflow_fields(self, i) -> dict:
        "Env ``i``'s constraint-overflow report columns (realm.sim.solver_overflow.COLUMNS); empty without a source."
        return self.overflow.fields(i) if self.overflow is not None else {}

    def trajectory(self, channel, i) -> np.ndarray:
        "Env ``i``'s recorded ``channel``; empty for an env that never completed a step (blown at step 0)."
        if self.lengths[i] == 0:
            return self.trajectories.empty(channel)
        return self.trajectories.trajectory(channel, i, self.lengths[i])


def run_wave(env: WaveEnv, policy, config: WaveConfig, sinks: WaveSinks) -> WaveRun:
    "Reset ``env`` and step it until every env has finished or ``config.max_steps``; see the module docstring."
    count, timings, metrics, reads, renders = env.num_envs, sinks.timings, sinks.metrics, sinks.reads, sinks.renders
    solver_overflow.begin()
    with timings.measure("reset"):
        obs = env.reset()
    metrics.snapshot(env.object_poses(), "initial")
    metrics.snapshot(metrics.initial_poses, "final")
    run = WaveRun(metrics, sinks.progress, TrajectoryBuffer(config.max_steps, count),
                  done=np.zeros(count, bool) if config.skip is None else np.array(config.skip, bool),
                  blown=np.zeros(count, bool), lengths=np.zeros(count, int), placed_at_end=np.zeros(count))
    obs = _blow_nonfinite("reset", config, sinks.reads, obs, run)  # a world the reset settle left non-finite never acts
    last = config.hold
    while run.steps < config.max_steps and not run.ended.all():
        step = run.steps
        active = ~run.ended
        if renders.films_shown:
            _film(sinks, obs, active)
        with timings.measure("policy"):
            command = policy.act(obs) if config.query_inactive else policy.act(obs, active=active, hold=last)
        if last is not None:
            command[~active] = last[~active]
        with timings.measure("trajectory_bookkeeping"):
            run.trajectories.append("qpos", reads.state(obs))
            run.trajectories.append("actions", command)
        render, passes = renders.schedule(policy.steps_to_query() == 1)
        film = renders.film
        result = env.step(command, render, passes, ~active)
        obs = result.obs if result.obs is not None else reads.unrendered(obs)
        obs, stepped = _hold_nonfinite(step, config, reads, obs, run, active)
        _read_status(env, sinks, run, stepped)
        finished = metrics.finished(run.progress.update(step, result, stepped), stepped)
        _end_episodes(env, sinks, run, finished | (stepped & (step == config.max_steps - 1)))
        run.lengths[stepped] += 1
        if film:
            _film(sinks, obs, active)
        run.done |= finished
        last = command
        run.steps += 1
    run.overflow = solver_overflow.read(count)
    line = solver_overflow.summary_line(run.overflow, config.run_ids)
    if line:
        print(line, flush=True)
    return run


def _hold_nonfinite(step, config, reads, obs, run, active):
    """A non-finite or faulted world ends before this step as a failure: held, unrecorded, ``reads.held`` keeps the
batch usable. An active env whose views stayed blank, or whose finite state diverged, ends the same way with its own
verdict (``run.blanked``, ``run.diverged``)."""
    obs = _blow_nonfinite(step, config, reads, obs, run)
    blanked = reads.blanked()
    if blanked is not None and (blanked & active & ~run.blown & ~run.blanked).any():
        new = blanked & active & ~run.blown & ~run.blanked
        print(f"BLANK_FRAMES step {step} run_ids {[config.run_ids[i] for i in np.flatnonzero(new)]}", flush=True)
        run.blanked |= new
    diverged = reads.diverged()
    new = (diverged > 0) & active & ~run.blown & ~run.blanked & (run.diverged == 0)
    if new.any():
        print(f"PHYSICS_DIVERGED step {step} " + ", ".join(
            f"run_id {config.run_ids[i]}: {REASONS[int(diverged[i])]}" for i in np.flatnonzero(new)), flush=True)
        run.diverged[new] = diverged[new]
    return obs, active & ~run.ended


def _blow_nonfinite(step, config, reads, obs, run):
    "Mark non-finite or faulted worlds ``run.blown`` (PHYSICS_NAN) and return ``obs`` with their state held."
    nonfinite = ~np.isfinite(reads.state(obs)).all(axis=1)
    faults = reads.faults()
    if faults is not None:
        nonfinite |= faults
    if (nonfinite & ~run.blown).any():
        print(f"PHYSICS_NAN step {step} run_ids "
              f"{[config.run_ids[i] for i in np.flatnonzero(nonfinite & ~run.blown)]}", flush=True)
    run.blown |= nonfinite
    return reads.held(obs, run.blown) if run.blown.any() else obs


def _read_status(env, sinks, run, active):
    with sinks.timings.measure("status"):
        grasping, placed = sinks.reads.status(active)
        sinks.metrics.grasps(grasping, placed, active)
    with sinks.timings.measure("collisions"):
        read = sinks.reads.contacts(active)
        if read is not None:
            flags, env_force = read
            sinks.metrics.contacts(flags, active, env_force)
    with sinks.timings.measure("trajectory_bookkeeping"):
        run.trajectories.append("hands", sinks.reads.hands(active))


def _end_episodes(env, sinks, run, finishing):
    with sinks.timings.measure("terminal_snapshot"):
        if finishing.any():
            placed = sinks.reads.placed_fraction()
            if placed is not None:
                run.placed_at_end[finishing] = placed[finishing]
            sinks.metrics.snapshot(env.object_poses(), "final", np.flatnonzero(finishing))


def _film(sinks, obs, active):
    for i in np.flatnonzero(active):
        if sinks.recorders[i] is not None:
            with sinks.timings.measure("video_queue"):
                sinks.reads.film(sinks.recorders[i], obs, i)
