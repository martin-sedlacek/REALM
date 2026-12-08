"""One episode bookkeeping for both engines (realm.results.metrics.EpisodeMetrics): random synthetic sequences
replayed through each engine's old code and the new class give the same counts, drops, terminations and
pose snapshots."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.shared import PLACEMENT_TASK_TYPES, TERMINAL_STEPS
from realm.results.metrics import GRASP_RELEASE_STEPS, EpisodeMetrics
from tests.fakes.droid_progression import ViewEnv
from realm.run.rollout import DroidReads, droid_row
from realm.results.trajectory import TrajectoryBuffer
from realm.run.wave import StageProgress, StepResult, WaveRun


def _sequence(rng, steps, n):
    return [dict(contacts=rng.random((n, 2)) < 0.3, grasping=rng.random(n) < 0.5, placed=rng.random(n) < 0.3,
                 success=rng.random(n) < 0.08) for _ in range(steps)]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("skip_first", [False, True])
def test_shared_engine_values_are_unchanged(seed, skip_first):
    rng = np.random.default_rng(seed)
    n, max_steps = 5, 60
    seq = _sequence(rng, max_steps, n)
    poses = [[{"main": (rng.normal(size=3), rng.normal(size=4))} for _ in range(n)] for _ in range(max_steps + 1)]

    # realm.shared_eval._run_wave before the unification
    done = np.asarray([skip_first and i == 0 for i in range(n)])
    collision_active, collision_counts = np.zeros((n, 2), bool), np.zeros((n, 2), int)
    was_grasping, drops, misses = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
    poses1 = list(poses[0])
    old_finishing = []
    for step in range(max_steps):
        active = ~done
        s = seq[step]
        for i in range(n):          # 1.5.0 (upstream issue #52): a grasp ends after GRASP_RELEASE_STEPS misses in a row
            misses[i] = misses[i] + 1 if active[i] and was_grasping[i] and not s["grasping"][i] else 0
            if misses[i] >= GRASP_RELEASE_STEPS:
                drops[i] += not s["placed"][i]
                was_grasping[i], misses[i] = False, 0
            else:
                was_grasping[i] = s["grasping"][i] or was_grasping[i]
        collision_counts += s["contacts"] & ~collision_active & active[:, None]
        collision_active = s["contacts"]
        finishing = active & (s["success"] | (step == max_steps - 1))
        for i in np.flatnonzero(finishing):
            poses1[i] = poses[step + 1][i]
        old_finishing.append(finishing)
        done |= s["success"]
        if done.all():
            break
    old_done = done

    done = np.asarray([skip_first and i == 0 for i in range(n)])
    metrics = EpisodeMetrics(n, 1 / 30)
    metrics.snapshot(poses[0], "initial")
    metrics.snapshot(metrics.initial_poses, "final")
    new_finishing = []
    for step in range(max_steps):
        active = ~done
        s = seq[step]
        metrics.grasps(s["grasping"], s["placed"], active)
        metrics.contacts(s["contacts"], active)
        finished = metrics.finished(s["success"], active)
        finishing = finished | (active & (step == max_steps - 1))
        metrics.snapshot(poses[step + 1], "final", np.flatnonzero(finishing))
        new_finishing.append(finishing)
        done |= finished
        if done.all():
            break
    np.testing.assert_array_equal(done, old_done)
    np.testing.assert_array_equal(np.stack(new_finishing), np.stack(old_finishing))
    np.testing.assert_array_equal(metrics.collisions, collision_counts)
    assert [metrics.object_drops(i) for i in range(n)] == drops.tolist()
    assert metrics.final_poses == poses1 and metrics.initial_poses == poses[0]


class _OldRolloutMetrics:
    """realm.rollout.RolloutMetrics (collisions, drops, termination) before the unification, with one deliberate rule
    change (1.5.0, upstream issue #52): a grasp ends after GRASP_RELEASE_STEPS misses in a row."""

    def __init__(self):
        self.task_progression, self.terminal_steps = 0.0, TERMINAL_STEPS
        self.collisions_self = self.collisions_env = self.drops = self.steps = self._misses = 0
        self._self, self._env, self._was = False, False, False

    def record_step(self, view):
        s, e = view.check_collisions()
        if s and not self._self:
            self.collisions_self += 1
        self._self = bool(s)
        if e and not self._env:
            self.collisions_env += 1
        self._env = bool(e)
        g = bool(view.check_grasp_condition())
        self._misses = self._misses + 1 if self._was and not g else 0
        if self._misses >= GRASP_RELEASE_STEPS:
            if not (view.task_type in PLACEMENT_TASK_TYPES and view.is_placed_on_target()):
                self.drops += 1
            self._was, self._misses = False, 0
        else:
            self._was = g or self._was

    def record_progression(self, tp):
        self.task_progression = max(self.task_progression, tp)
        if self.task_progression >= 1.0:
            self.terminal_steps -= 1
        self.steps += 1

    def corrected_drops(self, task_type):
        if self.task_progression == 1.0 and task_type in PLACEMENT_TASK_TYPES:
            return max(0, self.drops - 1)
        return self.drops


class _View:
    def __init__(self, task_type):
        self.task_type, self.state, self.placed_calls = task_type, None, 0

    def get_ee_pose(self):
        return np.zeros(3), np.array([0, 0, 0, 1.])

    def object_poses(self):
        return {"main": (np.zeros(3), np.array([0, 0, 0, 1.]))}

    def check_collisions(self):
        return bool(self.state["contacts"][0, 0]), bool(self.state["contacts"][0, 1])

    def check_grasp_condition(self):
        return bool(self.state["grasping"][0])

    def is_placed_on_target(self):
        self.placed_calls += 1
        return bool(self.state["placed"][0])


def _droid_step(metrics, reads, view, progress, step, fraction):
    "One DROID step of an active env as realm.run.wave.run_wave makes it (reads before the step)."
    active = np.ones(1, bool)
    grasping, placed = reads.status(active)
    metrics.grasps(grasping, placed, active)
    metrics.contacts(np.array([view.check_collisions()]), active)
    finished = metrics.finished(progress(step, fraction, active), active)
    return bool(finished[0])


def _droid_metrics():
    return EpisodeMetrics(1, 1 / 15, terminal_steps=TERMINAL_STEPS, release_is_not_a_drop=True)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("task_type", ["put", "pick"])
def test_droid_values_are_unchanged(seed, task_type):
    rng = np.random.default_rng(100 + seed)
    seq = _sequence(rng, 80, 1)
    progress = np.minimum(1.0, np.cumsum(rng.random(80) < 0.06) / 4)
    old, view, metrics = _OldRolloutMetrics(), _View(task_type), _droid_metrics()
    stages = StageProgress(("reach", "grasp", "lift", "place"), 1)
    reads = DroidReads(ViewEnv(view))

    def advance(step, fraction, active):
        done = np.arange(4)[None] < round(fraction * 4)
        return stages.update(step, StepResult(None, done, done[:, -1]), active)
    for step, s in enumerate(seq):
        view.state = s
        before = view.placed_calls
        old.record_step(view)
        old_calls = view.placed_calls - before
        finished = _droid_step(metrics, reads, view, advance, step, progress[step])
        assert view.placed_calls - before - old_calls == old_calls   # the predicate is read exactly as before
        old.record_progression(progress[step])
        assert (old.terminal_steps <= 0) == finished
        if finished:
            break
    assert (int(metrics.collisions[0, 0]), int(metrics.collisions[0, 1]), int(metrics.drops[0])) == \
        (old.collisions_self, old.collisions_env, old.drops)
    reached = len(stages.timestamps[0]) / 4
    assert reached == old.task_progression
    assert metrics.object_drops(0, reached == 1.0 and task_type in PLACEMENT_TASK_TYPES) == \
        old.corrected_drops(task_type)


def test_droid_reads_the_placement_predicate_only_when_a_grasp_ends():
    view, metrics = _View("put"), _droid_metrics()
    reads = DroidReads(ViewEnv(view))
    states = [dict(contacts=np.zeros((1, 2), bool), grasping=np.array([g]), placed=np.array([True]))
              for g in (False, True, True, False, False, False, False)]
    for state in states:
        view.state = state
        grasping, placed = reads.status(np.ones(1, bool))
        metrics.grasps(grasping, placed, np.ones(1, bool))
    assert view.placed_calls == 1 and metrics.drops[0] == 0


def test_droid_row_keeps_its_terminal_steps_and_release_correction():
    metrics = _droid_metrics()
    metrics.drops[0] = 2
    metrics.initial_poses[0] = metrics.final_poses[0] = {"main": ([0, 0, 0.8], [0, 0, 0, 1])}
    progress = StageProgress(("place",), 1)
    progress.timestamps[0]["place"] = 2
    trajectories = TrajectoryBuffer(3, 1)
    for _ in range(3):
        for channel, width in (("qpos", 8), ("actions", 8), ("hands", 3)):
            trajectories.append(channel, np.zeros((1, width)))
    run = WaveRun(metrics, progress, trajectories, done=np.ones(1, bool), blown=np.zeros(1, bool),
                  lengths=np.full(1, 3), placed_at_end=np.zeros(1))
    env = SimpleNamespace(spec=SimpleNamespace(objects=[SimpleNamespace(name="main", role="main")],
                                              spawn_bbox={"z": 0.76}),
                          instruction="put", robot_name="DROID", ee_control=False, task_type="put",
                          task_progression={"place": True})
    row = droid_row(ViewEnv(env), run, 0, 0, "debug", "t", "Default")
    assert row["object_drops"] == 1 and row["binary_SR"] == 1.0 and row["steps"] == 3


@pytest.mark.parametrize("blown, blanked, stage", [(False, True, "BLANK_FRAMES"), (True, False, "PHYSICS_NAN"),
                                                   (False, False, "grasp")])
def test_droid_row_names_an_env_ended_by_blank_frames(blown, blanked, stage):
    "An env the wave ended for blank views reads BLANK_FRAMES, not PHYSICS_NAN (its state is finite)."
    metrics = _droid_metrics()
    metrics.initial_poses[0] = metrics.final_poses[0] = {"main": ([0, 0, 0.8], [0, 0, 0, 1])}
    progress = StageProgress(("reach", "grasp"), 1)
    progress.timestamps[0]["reach"] = 1
    trajectories = TrajectoryBuffer(3, 1)
    for _ in range(2):
        for channel, width in (("qpos", 8), ("actions", 8), ("hands", 3)):
            trajectories.append(channel, np.zeros((1, width)))
    run = WaveRun(metrics, progress, trajectories, done=np.zeros(1, bool), blown=np.array([blown]),
                  blanked=np.array([blanked]), lengths=np.full(1, 2), placed_at_end=np.zeros(1))
    env = SimpleNamespace(spec=SimpleNamespace(objects=[SimpleNamespace(name="main", role="main")],
                                              spawn_bbox={"z": 0.76}),
                          instruction="pick", robot_name="DROID", ee_control=False, task_type="pick",
                          task_progression={"reach": True, "grasp": False})
    row = droid_row(ViewEnv(env), run, 0, 0, "debug", "t", "Default")
    assert row["stage"] == stage
    # a rollout the simulator ended is not scored (realm.results.stats.SIM_FAULT_STAGES); the policy's failure is
    assert (row["binary_SR"], row["task_progression"]) == ((0.0, 0.5) if stage == "grasp" else (None, None))


def test_a_grasp_flicker_is_not_a_drop():
    "Upstream issue #52: the flag dropping out for fewer than GRASP_RELEASE_STEPS steps while carried is no drop."
    metrics = EpisodeMetrics(1, 1 / 15)
    flags = [True, False, True, False, False, True] + [False] * GRASP_RELEASE_STEPS
    for g in flags:
        metrics.grasps(np.array([g]), np.array([False]))
    assert metrics.drops[0] == 1
