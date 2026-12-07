"""Characterisation of the driver end to end on the host: ``realm.eval.evaluate`` (DROID) runs with the debug policy
against scripted environments substituted at its seam (``eval._import_stack``), and every artifact it writes is
pinned: the report CSV and summary, the plan journal, the run manifest, the trajectory and video parquets, and the
order of the environment calls.

Scenarios: one wave, two waves, a partial last wave, resume after a committed prefix, an env finishing
early (every scenario). Volatile provenance (git
commit, source and registry hashes) is masked before hashing. A deliberate change of driver behaviour
reprints the table with:

    uv run python tests/test_driver_replay.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import realm.eval as droid_driver  # noqa: E402
from realm.assets.catalog import Catalog  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from realm.sim.presets import resolve_preset  # noqa: E402
from tests.conftest import machine_variable  # noqa: E402
from realm.config.shared import CONTROL_HZ  # noqa: E402
from realm.environments.env_logic import ViewPoses  # noqa: E402
from realm.wave import StepResult  # noqa: E402


VOLATILE = frozenset({"git_commit", "source_sha256", "registry_sha256"})
DROID_TASK = "put_green_block_into_bowl"


class Interrupted(RuntimeError):
    pass


def without_data_tree(monkeypatch):
    """No REALM path variable or exported run setting: the plans and the PhysX stand-in swap
    (``realm.assets.shipped``) see no asset tree and the cameras their observation sizes, as on a bare host,
    whatever the shell running the test points at."""
    for name in [name for name in os.environ if machine_variable(name)]:
        monkeypatch.delenv(name)


# ---- DROID ------------------------------------------------------------------------------------------
def fake_ee_pose(q):
    "The EE pose (position, xyzw) of joints ``q`` (..., 7): ``FakeRealmEnv.ee_pose`` and ``FakeObservation``."
    q = np.asarray(q)
    position = np.stack([q[..., 0], q[..., 1] * 0.5, 0.4 + q[..., 2] * 0.1], axis=-1)
    zero = np.zeros_like(q[..., 0])
    return position, np.stack([zero, zero, np.sin(q[..., 3] * 0.1), zero + 1.0], axis=-1)


class FakeObservation:
    "``Env``'s batched DROID observation: ``member(i)`` is env i's slice; ``ee_pos`` / ``ee_quat`` the joints' EE."

    def __init__(self, joint_pos, gripper, frame):
        self.joint_pos, self.gripper, self.frame = joint_pos, gripper, frame
        self.ee_pos, self.ee_quat = fake_ee_pose(joint_pos)

    def member(self, i):
        image = np.full((4, 6, 3), (self.frame * 7 + i * 31) % 256, np.uint8)
        return SimpleNamespace(base_im=image, wrist_im=image[::-1], base_im_second=None,
                               joint_pos=self.joint_pos[i], gripper=self.gripper[i])


def _diverged(script, run_ids, tick):
    "(N,) int8 reasons of the runs ``script`` (run id -> (step, reason)) has diverged by ``tick``."
    return np.array([script[r][1] if r in script and tick >= script[r][0] else 0 for r in run_ids], np.int8)


class FakeRealmEnv:
    """``realm.environments.env.droid_env``: every env's joints follow its last command; env progression is scripted per run id
    (``SUCCESS_AT``: the step at which that run reaches 1.0; others stay at a third; ``FAULTS_AT``: the step from
    which that run's finger pose read is unusable)."""

    STAGES = ("reach", "grasp", "place")
    SUCCESS_AT = {0: 4, 3: 9}
    FAULTS_AT: dict = {}
    BLANK_AT: dict = {}
    DIVERGES_AT: dict = {}   # run id -> (step, realm.sim.divergence reason): Env.divergence from that step
    calls: list = []
    control_hz = CONTROL_HZ
    stage_names = STAGES
    definition = SimpleNamespace(name="DROID")
    ee_control = False

    def __init__(self, plan, preset, cameras, device, perf=(), **kwargs):
        self.plan = self.built_plan = plan
        self.cameras, self.timings = cameras, None
        self.calls.append(("build", list(plan.run_ids), preset.name, cameras._asdict(), device, sorted(perf)))
        n = plan.num_envs
        self.joint_pos = np.zeros((n, 7))
        self.gripper = np.zeros(n)
        self.progression = np.zeros(n)
        self.tick = self.frame = 0

    def _obs(self):
        return FakeObservation(self.joint_pos.copy(), self.gripper.copy(), self.frame)

    def rebind(self, plan):
        self.calls.append(("rebind", list(plan.run_ids)))
        self.plan = plan
        n = plan.num_envs
        self.joint_pos, self.gripper, self.progression = np.zeros((n, 7)), np.zeros(n), np.zeros(n)
        self.tick = self.frame = 0

    def reset(self):
        self.calls.append(("reset",))
        start = np.asarray(self.plan.env_specs[0].robot.reset_joint_pos, float)
        self.joint_pos[:] = start + np.arange(self.plan.num_envs)[:, None] * 0.01

    def warmup(self, renders, obs=None):
        self.calls.append(("warmup", renders))
        return self._obs()

    @property
    def num_envs(self):
        return self.plan.num_envs

    # the per-env reads realm.rollout makes (env_logic.DroidWaveLogic's), scripted per run id
    def run_id(self, i):
        return self.plan.run_ids[i]

    def stage_done(self, i):
        done = round(self.progression[i] * len(self.STAGES))
        return OrderedDict((stage, k < done) for k, stage in enumerate(self.STAGES))

    def ee_pose(self, i):
        return fake_ee_pose(self.joint_pos[i])

    def contact_pair(self, i):
        t = self.tick
        return (t + self.run_id(i)) % 5 == 0, t % 7 == 3

    def grasping(self, i):
        return 2 <= self.tick - self.run_id(i) <= 5

    def placed_on_target(self, i):
        return self.run_id(i) % 2 == 1

    def to_robot_frame(self, i, pose):
        return np.asarray(pose) - np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])

    def poses_of(self, i):
        t, poses = self.tick, {}
        for k, obj in enumerate(self.plan.env_specs[i].objects):
            position = np.asarray(obj.position, float) + np.array([0.003 * t * (k % 3), 0.0, 0.0])
            if obj.role == "main" and self.run_id(i) == 1 and t > 6:
                position = position - np.array([0.0, 0.0, 0.5])
            poses[obj.name] = (position, np.asarray(obj.orientation, float))
        return poses

    def object_poses(self):
        return ViewPoses(self)

    def collision_flags(self, active=None):
        flags = np.zeros((self.num_envs, 2), bool)
        for i in range(self.num_envs) if active is None else np.flatnonzero(active):
            flags[i] = self.contact_pair(i)
        return flags

    def collision_read(self, active=None):
        "DroidWaveLogic.collision_read: the flags and, behind the environment flag, a scripted force [N]."
        flags = self.collision_flags(active)
        return flags, np.where(flags[:, 1], [30.0 + self.tick + self.run_id(i) for i in range(self.num_envs)], 0.0)

    @property
    def pose_faults(self):
        return np.array([self.tick >= self.FAULTS_AT.get(run_id, 10 ** 9) for run_id in self.plan.run_ids])

    @property
    def blank_faults(self):
        "Env.blank_faults: ``BLANK_AT`` (run id -> step) scripts the step from which that run's views are blank."
        return np.array([self.tick >= self.BLANK_AT.get(run_id, 10 ** 9) for run_id in self.plan.run_ids])

    @property
    def divergence(self):
        "Env.divergence: ``DIVERGES_AT`` scripts the step and reason from which that run diverged."
        return _diverged(self.DIVERGES_AT, self.plan.run_ids, self.tick)

    def stage_flags(self):
        done = np.round(self.progression * len(self.STAGES))
        return self.STAGES, np.arange(len(self.STAGES)) < done[:, None]

    def step(self, actions, render, passes, ended=None):
        actions = np.asarray(actions, float)
        self.calls.append(("step", bool(render), int(passes), np.round(actions, 6).tolist()))
        self.tick += 1
        if render:
            self.frame = self.tick
        self.joint_pos = 0.5 * self.joint_pos + 0.5 * actions[:, :7] + 0.01 * np.sin(self.tick + np.arange(len(actions)))[:, None]
        self.gripper = (actions[:, -1] < 0).astype(float)
        for i, run_id in enumerate(self.plan.run_ids):
            at = self.SUCCESS_AT.get(run_id)
            self.progression[i] = 1.0 if at is not None and self.tick >= at else 1 / 3 if self.tick >= 2 else 0.0
        return StepResult(self._obs(), self.stage_flags()[1], self.progression >= 1.0)

    def close(self):
        self.calls.append(("close",))


class FakeRecorder:
    "``VideoRecorder``: the video is a digest of the frames it was handed, in order."

    def __init__(self, fps):
        self.fps, self.frames = fps, []

    def add_frame(self, base_im, wrist_im, base_im_second=None):
        self.frames.append(hashlib.sha256(np.ascontiguousarray(base_im).tobytes()
                                          + np.ascontiguousarray(wrist_im).tobytes()).hexdigest()[:12])

    def add_views(self, views, columns=None):
        self.frames.append(hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in views)).hexdigest()[:12])

    add_row = add_views

    def get_video_bytes(self):
        return json.dumps(dict(fps=self.fps, frames=self.frames)).encode() if self.frames else None

    def cleanup(self):
        pass


def droid_runner(monkeypatch):
    "``evaluate`` of the DROID driver over :class:`FakeRealmEnv`, with the replay's fixed arguments."
    without_data_tree(monkeypatch)
    FakeRealmEnv.calls = []
    preset = resolve_preset("physx")
    monkeypatch.setattr(droid_driver, "_import_stack",
                        lambda: (Catalog, FakeRealmEnv, build_plan, resolve_preset, lambda catalog: lambda spec: 1))
    monkeypatch.setattr(droid_driver, "VideoRecorder", FakeRecorder)
    monkeypatch.setattr(droid_driver, "ffmpeg_executable", lambda: "ffmpeg")  # FakeRecorder encodes nothing

    def run(log_dir, **kwargs):
        arguments = dict(task_id=droid_driver.SUPPORTED_TASKS.index(DROID_TASK), model_type="debug",
                         log_dir=str(log_dir), max_steps=24, horizon=4, sim_preset=preset, seed=7)
        arguments.update(kwargs)
        return droid_driver.evaluate(**arguments)
    return run


# ---- artifacts --------------------------------------------------------------------------------------
def _masked(value):
    if isinstance(value, dict):
        return {k: "<volatile>" if k in VOLATILE else _masked(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_masked(v) for v in value]
    return value


def _plain(value):
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value] if value.dtype == object else value.tolist()
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def artifacts(root):
    "Every file the run wrote, as comparable plain data, keyed by its path under ``root``."
    out = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        key = str(path.relative_to(root))
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
            out[key] = dict(columns=list(frame.columns), dtypes=[str(t) for t in frame.dtypes],
                            rows=[{k: _plain(v) for k, v in row.items()} for row in frame.to_dict("records")])
        elif path.suffix == ".jsonl":
            out[key] = [_masked(json.loads(line)) for line in path.read_text().splitlines()]
        elif path.suffix == ".json":
            out[key] = _masked(json.loads(path.read_text()))
        else:
            out[key] = path.read_text()
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=_plain).encode()).hexdigest()[:16]


def fingerprint(root, calls, rows):
    table = {key: digest(value) for key, value in artifacts(root).items()}
    table["env_calls"] = digest(calls)
    table["returned_rows"] = digest([{k: v for k, v in row.items() if k != "video"} for row in rows])
    return table


def _interrupt_after(monkeypatch, module, rows):
    "Make ``module.save_results`` raise once the report holds ``rows`` rows."
    save = module.save_results

    def save_then_stop(results, *args, **kwargs):
        out = save(results, *args, **kwargs)
        if len(results) >= rows:
            raise Interrupted
        return out
    monkeypatch.setattr(module, "save_results", save_then_stop)
    return save


# ---- scenarios --------------------------------------------------------------------------------------
def droid_one_wave(run, tmp_path, monkeypatch):
    return run(tmp_path, repeats=2, num_envs=2, no_record=True)


def droid_two_waves(run, tmp_path, monkeypatch):
    return run(tmp_path, repeats=4, num_envs=2, no_record=False)


def droid_partial_last_wave(run, tmp_path, monkeypatch):
    return run(tmp_path, repeats=3, num_envs=2, no_record=True, render_on_demand=False)


def droid_resume(run, tmp_path, monkeypatch):
    save = _interrupt_after(monkeypatch, droid_driver, 1)
    with pytest.raises(Interrupted):
        run(tmp_path, repeats=3, num_envs=2, no_record=False)
    monkeypatch.setattr(droid_driver, "save_results", save)
    return run(tmp_path, repeats=3, num_envs=2, no_record=False, resume=True)


SCENARIOS = {
    "droid_one_wave": ("droid", droid_one_wave),
    "droid_two_waves": ("droid", droid_two_waves),
    "droid_partial_last_wave": ("droid", droid_partial_last_wave),
    "droid_resume": ("droid", droid_resume),
}

#: Every report and returned-rows
#: digest changed on 2026-11-18 (P1f) by the empty ``sim_fault_reason`` column alone: with RESULT_COLUMNS and the
#: row writers patched back to the old column set, all eight scenarios reproduce their earlier pins.
#: The four DROID scenarios' report, summary and returned-rows digests changed in d3 (A36) by DROID's status read
#: moving after the step: only collisions_self / collisions_env (by one, a contact of the reset state or of the
#: last step), cart_path_length, cart_jerk, ee_isj, ee_sparc and ee_speed_mean differ; their qpos, actions, videos,
#: plans, scenes and env calls keep their pins.
#: Every report and returned-rows digest changed on 2026-11-21 (njmax-guard) by the five empty constraint-overflow
#: columns alone (realm.sim.solver_overflow.COLUMNS; the fakes register no solver).
#: Every report, summary and returned-rows digest changed on 2026-11-22 (contact-force) by the two environment
#: contact force columns alone (env_contact_force_peak / env_contact_impulse, scripted forces in the fakes): with
#: RESULT_COLUMNS and result_row patched back to the old column set, all eight scenarios reproduce their earlier pins.
#: The plan files' digests changed on 2026-12-07 by the asset directory's rename (``bimanual/`` -> ``realm/`` in
#: every object path) and the removed ``policy.batched`` record alone; reports, qpos, actions and videos keep their pins.
#: The pins, ``tests/golden/driver_replay.json`` (``python tests/test_driver_replay.py --update`` rewrites them; the
#: DROID release cut repinned them, whose plans record its version).
GOLDEN = Path(__file__).resolve().parent / "golden" / "driver_replay.json"
EXPECTED = json.loads(GOLDEN.read_text())


@pytest.fixture
def droid(monkeypatch):
    return droid_runner(monkeypatch)


def replay(name, tmp_path, monkeypatch):
    engine, scenario = SCENARIOS[name]
    run, fake = droid_runner, FakeRealmEnv
    rows = scenario(run(monkeypatch), tmp_path, monkeypatch)
    return rows, fingerprint(tmp_path, fake.calls, rows)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_driver_artifacts_are_pinned(name, tmp_path, monkeypatch):
    _, table = replay(name, tmp_path, monkeypatch)
    assert table == EXPECTED[name]


def test_droid_rows_show_the_scripted_episodes(droid, tmp_path):
    rows = droid(tmp_path, repeats=4, num_envs=2, no_record=True)
    assert [r["run_id"] for r in rows] == [0, 1, 2, 3]
    assert [r["binary_SR"] for r in rows] == [1.0, 0.0, 0.0, 1.0]
    from realm.config.shared import TERMINAL_STEPS

    assert rows[0]["steps"] == FakeRealmEnv.SUCCESS_AT[0] + TERMINAL_STEPS - 1
    assert rows[1]["steps"] == 24 and rows[1]["stage"] == "grasp" and rows[1]["main_out_of_scene"]
    assert [r["object_drops"] for r in rows] == [0, 0, 1, 0] and rows[0]["collisions_self"] > 0
    # the scripted force behind the environment flag (FakeRealmEnv.collision_read): there exactly when an onset is
    assert all((r["env_contact_force_peak"] > 0) == (r["collisions_env"] > 0) for r in rows)
    assert any(r["env_contact_force_peak"] > 30 and r["env_contact_impulse"] > 0 for r in rows)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / f"reports/{DROID_TASK}_Default.csv")[["run_id", "steps"]],
                                  pd.DataFrame(dict(run_id=[0, 1, 2, 3], steps=[r["steps"] for r in rows])))


def test_droid_requests_carry_the_ee_pose_the_env_reads_at_the_query(droid, tmp_path, monkeypatch):
    "The request's EE pose comes from the Observation (d3 (i)), the same pose the env reads at that step."
    import realm.rollout as rollout

    request, checked = rollout.inference_request, []

    def checking(env, i, extracted, ee_pose):
        position, quat = env.ee_pose(i)
        np.testing.assert_array_equal(ee_pose[0], position)
        np.testing.assert_array_equal(ee_pose[1], quat)
        checked.append(i)
        return request(env, i, extracted, ee_pose)
    monkeypatch.setattr(rollout, "inference_request", checking)
    droid(tmp_path, repeats=2, num_envs=2, no_record=True)
    assert len(checked) > 2


def test_droid_waves_rebind_by_default_and_journal_each_scene(droid, tmp_path):
    def scenes(root):
        path = root / f"scenes/{DROID_TASK}_Default.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    reused = droid(tmp_path / "reuse", repeats=6, num_envs=2, no_record=True)
    assert [call[0] for call in FakeRealmEnv.calls if call[0] in ("build", "rebind", "close")] == \
        ["build", "rebind", "rebind", "close"]
    assert [(s["run_ids"], s["scene"], s["reason"], s["fresh_scenes"]) for s in scenes(tmp_path / "reuse")] == \
        [([0, 1], "built", None, False), ([2, 3], "rebound", None, False), ([4, 5], "rebound", None, False)]
    FakeRealmEnv.calls = []
    fresh = droid(tmp_path / "fresh", repeats=6, num_envs=2, no_record=True, fresh_scenes=True)
    assert [call[0] for call in FakeRealmEnv.calls if call[0] in ("build", "rebind")] == ["build"] * 3
    assert [s["scene"] for s in scenes(tmp_path / "fresh")] == ["built"] * 3
    assert digest(reused) == digest(fresh)
    # plans/ holds only the cell's plan journal: readers (realm.artifacts.check_run, the determinism and
    # throughput gates) take every plans/*.jsonl for one
    for root in (tmp_path / "reuse", tmp_path / "fresh"):
        assert [p.name for p in (root / "plans").glob("*.jsonl")] == [f"{DROID_TASK}_Default.jsonl"]


@pytest.mark.parametrize("engine", ["droid"])
def test_resumed_runs_write_what_an_uninterrupted_run_writes(engine, tmp_path, monkeypatch):
    _, table = replay(f"{engine}_resume", tmp_path / "resumed", monkeypatch)
    run, fake = droid_runner, FakeRealmEnv
    rows = run(monkeypatch)(tmp_path / "straight", repeats=3, num_envs=2, no_record=False)
    straight = fingerprint(tmp_path / "straight", fake.calls, rows)
    # the committed rows come back as read from the CSV; the scene journal records where the run was cut
    resumed_only = ("env_calls", "returned_rows", f"scenes/{DROID_TASK}_Default.jsonl")
    assert {k: v for k, v in table.items() if k not in resumed_only} == \
        {k: v for k, v in straight.items() if k not in resumed_only}


if __name__ == "__main__":
    import tempfile

    tables = {}
    for scenario in SCENARIOS:
        with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as tmp:
            _, tables[scenario] = replay(scenario, Path(tmp), mp)
    if "--update" in sys.argv[1:]:
        GOLDEN.write_text(json.dumps(tables, indent=1) + "\n")
        print(f"wrote {GOLDEN} ({len(tables)} scenarios)")
    else:
        print(json.dumps(tables, indent=1))
