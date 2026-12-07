"""The R1 drawer probe's host logic (tooling/physics/drawer_probe.py): B-HOBJ end points, the pinch rotation, the
force-probe summary and the credited-stage table, on synthetic inputs; and the probe override of the drawer gate
stays in its process. No simulator."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tooling.physics import drawer_probe as dp


def test_hobj_end_points_are_the_range_ends():
    lo, hi = math.exp(-1), math.exp(1)
    assert dp.hobj_factors("min") == dict(mass_scale=1.0, **{k: lo for k in dp.HOBJ_JOINT_KEYS})
    assert dp.hobj_factors("max") == dict(mass_scale=1.0, **{k: hi for k in dp.HOBJ_JOINT_KEYS})
    hard = dp.hobj_factors("hard")
    assert hard["max_velocity_scale"] == hard["max_effort_scale"] == lo and hard["damping_scale"] == hi
    soft = dp.hobj_factors("soft")
    assert soft["damping_scale"] == soft["friction_scale"] == lo and soft["max_velocity_scale"] == hi


def test_aligned_rotation_points_the_fingers_into_the_drawer_and_closes_vertically():
    pointing, closing = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])      # EE frame
    out = np.array([-0.158, 0.987, 0.0])
    out /= np.linalg.norm(out)
    r = dp.aligned_rotation(pointing, closing, -out, [0.0, 0.0, 1.0])
    assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(r @ pointing, -out) and np.allclose(r @ closing, [0.0, 0.0, 1.0])


def test_bar_axis_points_away_from_the_base():
    out = np.array([0.0, 1.0, 0.0])
    assert np.allclose(dp.bar_axis(out, [0.3, -0.4, 1.0]), [1.0, 0.0, 0.0])
    assert np.allclose(dp.bar_axis(out, [-0.3, -0.4, 1.0]), [-1.0, 0.0, 0.0])


def test_force_summary_of_a_capped_open_then_a_quiet_release():
    dt, cap = 1 / 15, 0.1
    push, hold, release = 60, 15, 150
    q = np.minimum(np.arange(push + 1) * cap * dt, 0.3)
    q = np.r_[q, np.full(hold, 0.3), np.full(release, 0.3)]
    s = dp.force_summary(q, q / 0.3, dt, 0.0, 0.3, push, hold, opening=True)
    assert s["speed_mps"] == pytest.approx(cap) and s["overshoot_m"] == 0.0
    assert s["steps_to_limit"] == 45 and s["creep_m"] == 0.0 and s["rebound_m"] == 0.0
    assert dp.in_order(s["crossings"]) and list(s["crossings"]) == [n for n, _ in dp.OPEN_THRESHOLDS]


def test_force_summary_names_an_overshoot_and_a_creep():
    q = np.r_[np.linspace(0.3, -0.004, 20), np.full(5, -0.004), np.linspace(-0.004, 0.01, 30)]
    s = dp.force_summary(q, q / 0.3, 1 / 15, 0.0, 0.3, 19, 5, opening=False)
    assert s["overshoot_m"] == pytest.approx(0.004) and s["creep_m"] == pytest.approx(0.014)
    assert not dp.in_order(dp.crossings([1.0, 0.9, 0.9], dp.CLOSE_THRESHOLDS, opening=False))


def test_credited_reports_the_first_step_of_each_stage():
    rows = np.zeros((5, 3), bool)
    rows[2:, 0] = True
    rows[4:, 2] = True
    assert dp.credited(rows, ["REACH", "TOUCH", "FULL"]) == {"REACH": 2, "FULL": 4}


def test_lead_command_is_the_live_bar_plus_offset_plus_lead():
    cmd = dp.lead_command([[0.3, -0.3, 1.0]], [[0.0, 0.15, 0.0]], [[0.0, 1.0, 0.0]], np.array([[0.02]]))
    assert np.allclose(cmd, [[0.3, -0.13, 1.0]])


def test_the_probe_override_does_not_reach_the_shipped_gate(monkeypatch):
    "allow_gated changes this process's robot data only; the file still parks the drawers for every other robot."
    from realm.environments import availability
    from tooling.physics.drawer_gate import allow_gated

    parked = "UNLISTED_ROBOT"        # a robot realm/config/robot_tasks.yaml does not list: it runs `default`
    monkeypatch.setattr(availability, "_robot_tasks", availability._robot_tasks)
    assert "open_drawer" in allow_gated(True, robot=parked)
    availability.require_droid_task_execution(task_type="open_drawer", robot=parked)
    with pytest.raises(NotImplementedError):
        availability.require_droid_task_execution(task_type="open_drawer", robot="ANOTHER_UNLISTED_ROBOT")
    monkeypatch.undo()
    with pytest.raises(NotImplementedError):
        availability.require_droid_task_execution(task_type="open_drawer", robot=parked)
    assert "open_drawer" not in (availability.ROBOT_TASKS.read_text().split("default:")[1].split("\n")[0])


def test_summary_tables_from_synthetic_records(tmp_path):
    import json

    from tooling.physics import drawer_probe_summary as s

    env = dict(force_n=60.0, speed_mps=0.06, peak_speed_mps=0.07, steps_to_limit=75, overshoot_m=0.0,
               thresholds_in_order=True, full_held_with_force=True, creep_m=0.0, diverged=False, nonfinite=False)
    arm = dict(success_any=True, success_end=True, openness_end=0.99, peak_cabinet_force_n=40.0, peak_pad_force_n=20.0,
               gripper_q_range=[0.1, 0.4], min_joint_margin_rad=0.2, env_contact_steps=0, diverged=False,
               nonfinite=False, credited={"REACH": 3}, done=True)
    base = dict(task="open_drawer", kind="Default", hobj=None, preset="physx", seed=1234)
    (tmp_path / "a.json").write_text(json.dumps(dict(base, mode="force", runs=dict(force=dict(envs=[env])))))
    (tmp_path / "b.json").write_text(json.dumps(dict(base, mode="arm", runs=dict(arm=dict(envs=[arm], slips=[1])))))
    (tmp_path / "c.json").write_text(json.dumps(dict(base, mode="credit", runs=dict(
        hold=dict(envs=[arm], stage_names=["REACH", "TOUCH_AND_MOVE_JOINT"])))))
    records = s.load(tmp_path)
    assert s.force_rows(records)[0][1:4] == ["60", 1, "0.060"]
    assert s.arm_rows(records)[0][1] == "1/1" and s.arm_rows(records)[0][7] == 1
    assert s.credit_rows(records)[0][2] == "REACH 1/1"


def test_arm_targets_are_the_bar_offsets():
    "open_drawer's pads take the bar GRIP_ALONG out along it; close_drawer pushes the face beside it, below its line."
    bar, out, along = np.array([0.3, -0.4, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    assert np.allclose(dp.grip_point(bar, along), bar + [dp.GRIP_ALONG, 0.0, 0.0])
    face = dp.push_face(bar, out, along)
    assert np.allclose(face, bar + [dp.PUSH_ALONG, -dp.BAR_STANDOFF, -dp.FACE_BELOW_BAR])


def test_run_records_the_probe_row_fields():
    "Run.step records the probe's ROW fields and its finite read (the R5.3 references share the Run)."
    assert dp.Drawer.ROW[:2] == ("q", "openness") and "bar" in dp.Drawer.ROW
    assert dp.Drawer.finite(dict(q=np.array([0.1, np.nan]))).tolist() == [True, False]


def test_a_parked_task_needs_the_explicit_allow_gated_flag(monkeypatch):
    "Without --allow-gated a probe refuses a parked drawer task and changes nothing; an executable one passes."
    from realm.environments import availability
    from tooling.physics import drawer_gate

    monkeypatch.setattr(availability, "_robot_tasks", availability._robot_tasks)
    parked = "UNLISTED_ROBOT"        # unlisted in realm/config/robot_tasks.yaml: the drawers are parked
    for task_type in ("open_drawer", "close_drawer", None):
        with pytest.raises(SystemExit, match="--allow-gated"):
            drawer_gate.allow_gated(False, task_type, robot=parked)
    assert drawer_gate.allow_gated(False, "put", robot=parked) is None
    assert drawer_gate.allow_gated(False, "open_drawer") is None       # DROID executes the drawers (R1.7)
    with pytest.raises(NotImplementedError):
        availability.require_droid_task_execution(task_type="open_drawer", robot=parked)
    with pytest.raises(SystemExit, match="--allow-gated"):
        drawer_gate.main(["tooling/physics/delivery_census.py", "--robot", "DROID"])


@pytest.mark.parametrize("module", ["tooling.physics.drawer_probe", "tooling.physics.reference_rollouts"])
def test_the_probes_take_allow_gated_as_an_argument(module):
    import importlib
    import inspect

    source = inspect.getsource(importlib.import_module(module).main)
    assert "add_allow_gated(parser)" in source and "allow_gated(args.allow_gated" in source
    assert "unpark_drawers" not in source


def test_shipped_entry_points_do_not_accept_allow_gated():
    """--allow-gated is a tooling argument only: no shipped entry point (python -m realm, examples/, the evaluation
    CLI) defines it or reaches the override, and no library code reads it from the environment."""
    import subprocess
    import sys

    from realm.evaluation_cli import build_evaluation_parser
    from realm.paths import REPO_ROOT

    for vectorized in (False, True):
        parser = build_evaluation_parser(vectorized=vectorized)
        assert not [o for o in parser._option_string_actions if "allow" in o or "gate" in o]
        with pytest.raises(SystemExit):
            parser.parse_args(["--model_type", "debug", "--allow-gated"])
    for folder in ("realm", "examples"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            text = path.read_text()
            for needle in ("allow-gated", "allow_gated", "drawer_gate", "unpark_drawers"):
                assert needle not in text, (str(path), needle)
    run = subprocess.run([sys.executable, "-m", "realm", "validate", "--allow-gated"], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 2 and "unrecognized arguments: --allow-gated" in run.stderr


def test_carcass_contact_peaks_over_the_stroke_and_at_rest():
    f = np.r_[np.zeros(3), 2.0, 0.5, 0.0, 0.25, 0.75]             # push 3 + hold 1 -> rows 0..4 are the stroke
    c = dp.carcass_contact(f, 3, 1)
    assert c == dict(carcass_stroke_peak_n=2.0, carcass_rest_peak_n=0.75, carcass_rest_mean_n=pytest.approx(1 / 3))
    assert dp.carcass_contact(np.full(8, np.nan), 3, 1)["carcass_stroke_peak_n"] is None


def test_the_force_table_carries_the_carcass_columns(tmp_path):
    from tooling.physics import drawer_probe_summary as s

    env = dict(force_n=60.0, speed_mps=0.06, peak_speed_mps=0.07, steps_to_limit=75, overshoot_m=0.0, creep_m=0.001,
               thresholds_in_order=True, full_held_with_force=True, diverged=False, nonfinite=False,
               carcass_stroke_peak_n=1.5, carcass_rest_peak_n=0.25)
    rec = dict(mode="force", task="close_drawer", kind="Default", hobj=None, preset="physx", seed=1234,
               runs=dict(force=dict(envs=[env, dict(env, carcass_stroke_peak_n=None, carcass_rest_peak_n=None)])))
    (row,) = s.force_rows([rec])
    assert len(row) == len(s.FORCE_HEAD) and row[-3:-1] == ["1.50", "0.25"]
    (old,) = s.force_rows([dict(rec, runs=dict(force=dict(envs=[{k: v for k, v in env.items()
                                                                  if not k.startswith("carcass")}])))])
    assert old[-3:-1] == ["n/m", "n/m"]


def test_stroke_detail_names_the_cause_of_a_miss():
    o = np.r_[np.zeros(5), np.linspace(0.0, 0.9, 20)]               # stops at 0.9: no FULL
    stroke = np.r_[np.zeros(5, bool), np.ones(20, bool)]
    margins = np.full((25, 7), 1.0)
    margins[-5:, 3] = 0.31                                         # j4 at the IK's 0.3 rad keep-out
    d = dp.stroke_detail(o, margins, np.full(25, 0.08), stroke, None, [], True)
    assert d["miss"] == "ik_keep_out" and d["j4_margin_min_rad"] == pytest.approx(0.31)
    assert d["joint_margin_min_joint"] == 4 and d["full_step"] is None
    clear = dp.stroke_detail(o, np.full((25, 7), 1.0), np.full(25, 0.08), stroke, None, [], True)
    assert clear["miss"] == "other"
    done = np.r_[np.zeros(5), np.linspace(0.0, 1.0, 20)]
    stages = np.zeros((25, 2), bool)
    stages[10:, 0] = stages[24:, 1] = True
    d = dp.stroke_detail(done, margins, np.full(25, 0.08), stroke, stages, ["SMALL", "FULL"], True)
    assert d["miss"] is None and d["last_stage"] == "FULL" and d["full_step"] == 24


def test_np_reads_a_warp_style_array_and_a_failed_contact_read_is_nan():
    class WarpLike:          # a warp array: .numpy(), and numpy's array protocol fails on it
        def numpy(self):
            return np.ones((2, 1, 3))

        def __getitem__(self, k):
            raise RuntimeError(f"Invalid indexing in slice: {k}")

    assert dp._np(WarpLike()).shape == (2, 1, 3)

    class Boom:
        def get_contact_force_matrix(self, dt):
            raise RuntimeError("boom")

    c = object.__new__(dp.CarcassContact)
    c.view, c.n, c.dt, c.error = Boom(), 2, 0.01, None
    assert np.isnan(c.read()).all() and c.error == "RuntimeError: boom"


def test_the_speed_command_follows_the_reference_but_waits_for_the_drawer():
    out = np.array([[1.0, 0.0, 0.0]])
    hold, bar = np.zeros((1, 3)), np.zeros((1, 3))
    assert np.allclose(dp.speed_command([[0.05, 0.0, 0.0]], bar, hold, out, 0.075), [[0.05, 0.0, 0.0]])
    assert np.allclose(dp.speed_command([[0.20, 0.0, 0.0]], bar, hold, out, 0.075), [[0.075, 0.0, 0.0]])
    assert dp.pull_steps(0.1) == int(np.ceil(1.5 * 0.3 / 0.1 * 15)) + 30 and dp.PULL_SPEED == pytest.approx(0.0225)


def test_the_committed_pull_profiles_cover_the_full_stroke_from_real_episodes():
    from pathlib import Path

    path = Path(dp.__file__).with_name("drawer_pull_profiles.json")
    for name, episode in (("median", 2910), ("fastest", 1607)):
        p = dp.load_profile(f"{path}:{name}")
        assert p["episode"] == episode and min(p["speeds_mps"]) >= 0.0
        assert sum(p["speeds_mps"]) * p["dt_s"] == pytest.approx(0.285, abs=1e-3)
        assert dp.profile_speed(p, 0, 9.0) == p["speeds_mps"][0]
        assert dp.profile_speed(p, 10 ** 6, 9.0) == p["net_speed_mps"]
    assert dp.profile_speed(None, 3, 0.02) == 0.02


def test_pose_dump_names_each_envs_prim_from_the_views_expression():
    from types import SimpleNamespace

    for expr in ("{ENV_REGEX_NS}/drawer__v1", "/World/envs/env_.*/drawer__v1", "/World/envs/env_[^/]+/drawer__v1"):
        hd = SimpleNamespace(asset=SimpleNamespace(cfg=SimpleNamespace(prim_path=expr)))
        assert dp._env_prim(hd, 6) == "/World/envs/env_6/drawer__v1"


def test_the_reference_speed_never_outruns_the_cap_and_its_budget_follows_the_slowest_env():
    caps = np.array([0.1, 0.0368, 0.272])
    speed = dp.cap_matched_speed(caps, 0.09)
    np.testing.assert_allclose(speed, [0.08, 0.8 * 0.0368, 0.09])
    assert np.all(speed <= 0.8 * caps + 1e-12)
    # the reference's own speed (PULL_SPEED, 0.0225 m/s) is under 0.8 x every B-HOBJ cap (>= 0.1 / e)
    np.testing.assert_array_equal(dp.cap_matched_speed(0.1 * np.exp([-1.0, 0.0, 1.0])), dp.PULL_SPEED)
    assert dp.record_speed({"pull_speed": speed.tolist()}).shape == (3,)
    assert dp.record_speed({"pull_speed": 0.05}) == 0.05 and dp.record_speed({}) == dp.PULL_SPEED
    assert dp.pull_steps(float(np.min(speed))) == math.ceil(1.5 * 0.3 / (0.8 * 0.0368) * dp.CONTROL_HZ) + 30
    out = np.tile([0.0, 1.0, 0.0], (3, 1))
    assert dp._column(0.05) == 0.05
    np.testing.assert_allclose(out * (dp._column(speed) / dp.CONTROL_HZ), out * speed[:, None] / dp.CONTROL_HZ)


def test_a_pose_draw_is_the_mains_offset_from_default_and_outcomes_split_by_horizon():
    from scipy.spatial.transform import Rotation

    from tooling.physics import drawer_probe_summary as summary

    ref = dict(position=[0.3, -0.6, 0.8], orientation=Rotation.from_euler("z", 90, degrees=True).as_quat().tolist())
    main = dict(position=[0.32, -0.61, 0.8], orientation=Rotation.from_euler("z", 87, degrees=True).as_quat().tolist())
    d = dp.pose_offset(ref, main)
    np.testing.assert_allclose(d["dxyz"], [0.02, -0.01, 0.0], atol=1e-12)
    assert d["dyaw_deg"] == pytest.approx(-3.0)
    assert summary.outcome(dict(full_step=302), 0, 800) == "FULL at 302"
    assert summary.outcome(dict(full_step=551), 0, 800) == "needs a longer horizon (FULL at 551)"
    assert summary.outcome(dict(full_step=None, miss="ik_keep_out", joint_margin_min_joint=4,
                                joint_margin_min_rad=0.197), 0, 800).startswith("cannot: ik_keep_out (j4 0.197")
    assert summary.outcome(dict(full_step=None, miss="other"), 4, 800).startswith("cannot: handle_slip")


def test_the_stroke_budget_runs_to_the_horizon_only_when_asked():
    from types import SimpleNamespace

    run = SimpleNamespace(rows=[None] * 250)
    assert dp.stroke_budget(run, {}, 105) == 105
    tail = dp.GRIP_STEPS + 30 + int(dp.FINAL_HOLD_S * dp.CONTROL_HZ)
    assert dp.stroke_budget(run, {"horizon_steps": 800}, 105) == 800 - 250 - tail
    assert dp.stroke_budget(run, {"horizon_steps": 300}, 105) == 105


def test_orientation_candidates_turn_about_the_vertical_and_flip_about_the_fingers():
    from scipy.spatial.transform import Rotation

    pointing, closing = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    pinch = Rotation.from_matrix([dp.aligned_rotation(pointing, closing, [0.0, -1.0, 0.0], [0.0, 0.0, 1.0])])
    cands = dp.candidate_rotations(pinch, pointing)
    assert len(cands) == 10 and cands[0][:2] == (0.0, False)
    for yaw, flip, rot in cands:
        p = rot[0].apply(pointing)
        assert p[2] == pytest.approx(0.0, abs=1e-12)                      # still horizontal
        assert np.degrees(np.arctan2(p[0], -p[1])) == pytest.approx(yaw)  # turned about z by the yaw
        c = rot[0].apply(closing)
        assert c[2] == pytest.approx(-1.0 if flip else 1.0)               # the flip swaps the fingers


def test_the_arm_cell_table_counts_full_inside_the_20_percent_horizon_margin():
    from tooling.physics import drawer_probe_summary as summary

    envs = [dict(full_step=k, peak_pad_force_n=10.0) for k in (350, 399, 400, 520, None)]
    record = dict(task="open_drawer", kind="B-HOBJ", hobj="hard", preset="physx", seed=1234, mode="arm",
                  plan_main={"articulation": {"damping": 200.0}}, runs=dict(arm=dict(envs=envs, pull_speed=0.0294)))
    assert summary.margin_steps() == 400
    row = summary.arm_cell_rows([record])[0]
    assert row[2:5] == ["3/5", "2/5", "399 / 400"]
    assert "provisional" not in row[0]                         # 200 N s/m is the decided damping (NOTE 109.1)
    assert len(row) == len(summary.ARM_CELL_HEAD)
