"""R3.2 sim-vs-real alignment (tooling/robots/arm_replay/alignment.py) on synthetic replays: a known index offset,
real-arm delay, joint offset and motion gain are recovered. Host, no dataset, no sim."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from realm.robots.droid_control import panda_chain
from tooling.robots.arm_replay import alignment as A
from tooling.robots.arm_replay import droid_replay as R

T = 160
Q0 = np.array([0.0, -0.4, 0.0, -2.2, 0.0, 2.0, 0.8])


def trajectory(t):
    "(len(t), 7) smooth arm joints around a reachable pose at (fractional) step ``t``."
    t = np.asarray(t, float)[:, None]
    k = np.arange(1, 8)
    return Q0 + 0.3 * np.sin(2 * np.pi * t / (40 + 7 * k)) + 0.1 * np.cos(2 * np.pi * t / (23 + 3 * k))


def pair(delay, offset=np.zeros(7)):
    "sim[t] = q(t); the real log's row t + REAL_OFFSET + ``delay`` holds q(t) + ``offset`` (fractional delays too)."
    sim = trajectory(np.arange(T))
    real = trajectory(np.arange(T + 8) - R.REAL_OFFSET - delay) + offset
    return sim, real


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_a_known_real_arm_delay_and_joint_offset_are_recovered(delay):
    offset = np.radians([0.5, -0.2, 0.0, 0.3, 0.0, -0.1, 0.4])
    sim, real = pair(delay, offset)
    assert R.best_lag(sim, real) == delay
    np.testing.assert_allclose(R.tracking_error(sim, real, delay), np.abs(offset), atol=1e-12)
    e = A.errors(sim, real, delay)
    assert e["joint"] == pytest.approx(np.degrees(np.abs(offset)).mean()) and e["worst"] == pytest.approx(0.5)
    # the same-index statistic sees the index convention and the delay as error; it never beats the aligned one
    assert A.errors(sim, real, offset=0)["joint"] > e["joint"] + 0.1
    assert A.fractional_lag(sim, real) == pytest.approx(delay, abs=1e-9)


def test_a_sub_step_delay_is_recovered_by_interpolation():
    sim, real = pair(0.55)
    assert A.fractional_lag(sim, real) == pytest.approx(0.55, abs=0.051)
    assert R.best_lag(sim, real) in (0, 1)


def test_ee_error_is_the_panda_hand_distance_a_joint1_offset_gives_in_closed_form():
    chain = panda_chain()
    delta = np.radians(0.8)
    sim, real = pair(1, np.r_[delta, np.zeros(6)])
    e = A.errors(sim, real, 1, chain=chain)
    a, _ = R.aligned(sim, real, 1)
    radius = np.linalg.norm(A.hand(a, chain)[:, :2], axis=1)  # joint 1 turns about the base z axis
    assert e["ee"] == pytest.approx(1000 * (2 * radius * np.sin(delta / 2)).mean(), rel=1e-9)
    assert A.errors(sim, pair(1)[1], 1, chain=chain)["ee"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("gain, lag", [(0.7, 3), (0.9, 1), (1.0, 0)])
def test_a_known_motion_gain_is_recovered_at_its_command_lag(gain, lag):
    cmd = trajectory(np.arange(T))
    meas = np.r_[np.repeat(Q0[None], lag, 0), Q0 + gain * (cmd[:T - lag] - Q0)]
    assert A.motion_gain(cmd, meas) == pytest.approx(gain, rel=1e-9)
    assert np.isnan(A.motion_gain(np.zeros((T, 7)), meas))


def test_free_space_ends_at_the_first_gripper_close():
    cmd = np.zeros((T, 8))
    assert A.free_end(cmd) == T
    cmd[57:, 7] = 1.0
    assert A.free_end(cmd) == 57


def write_replay(directory, episode, preset, delay, gain_real):
    "A replay npz as ``droid_replay replay`` writes it: sim follows the command at gain 1, real at ``gain_real``."
    sim, _ = pair(0)
    cmd = np.c_[sim, np.r_[np.zeros(T - 40), np.ones(40)]]
    real = np.r_[np.repeat(Q0[None], R.REAL_OFFSET + delay, 0), Q0 + gain_real * (sim - Q0)]
    path = directory / f"droid_ep{episode:06d}_{preset}+device=cuda:0_joint.npz"
    np.savez(path, sim=np.c_[sim, np.zeros(T)], real=np.c_[real, np.zeros(len(real))], cmd=cmd)
    return path


def test_episode_summary_and_cli_recover_delay_free_space_and_gains(tmp_path, capsys):
    for episode, delay in ((0, 1), (1, 1), (3, 2), (7, 1), (50, 1)):
        for preset in ("physx", "newton"):
            write_replay(tmp_path, episode, preset, delay, 0.8)
    result = A.summary(tmp_path)
    assert set(result) == {"physx", "newton"} and sorted(result["physx"]) == [0, 1, 3, 7, 50]
    row = result["physx"][3]
    assert row["best_lag"] == 2 and row["free_steps"] == T - 40
    assert row["gain_real"] == pytest.approx(0.8, rel=1e-6) and row["gain_sim"] == pytest.approx(1.0)
    assert row["same"]["whole"]["joint"] > row["aligned"]["whole"]["joint"] >= row["lag"]["whole"]["joint"]
    assert row["lag"]["free"]["steps"] == T - 40
    lines = A.format_summary(result)
    assert any(line.startswith("=== physx: 5 episodes") and "[0, 4, 1, 0, 0, 0]" in line for line in lines)
    assert any(line.startswith("2026-11-05 statistic (same index, whole episodes 0/1/3/7") for line in lines)
    assert sum(line.startswith(("same ", "aligned ", "lag ")) for line in lines) == 2 * 3 * 2
    assert A.main(["summary", str(tmp_path)]) == 0 and "gain (whole episode" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        A.main(["summary", str(tmp_path / "empty")])


def test_command_timing_reads_the_send_time_against_the_rows_state_reads():
    n = 30
    start = 1_000 + 71 * np.arange(n)
    obs = trajectory(np.arange(n))
    log = {"observation/timestamp/control/step_start": start,
           "observation/timestamp/control/control_start": start + 66,
           "observation/timestamp/robot_state/read_end": start + 3,
           "observation/robot_state/joint_positions": obs,
           "action/robot_state/joint_positions": np.r_[obs[1:], obs[-1:]]}  # read at send time: row t + 1's state
    assert set(log) == set(A.TIMING_KEYS)
    t = A.command_timing(log)
    assert (t["period"], t["send_after_read"], t["next_read_after_send"]) == (71, 63, 8)
    assert t["send_state_vs_next_row"] == 0 and t["send_state_vs_row"] > 1


def test_timing_without_h5py_exits_with_one_line_and_reads_a_log_through_a_stub_reader(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "h5py", None)                      # import h5py raises ImportError
    with pytest.raises(SystemExit) as stop:
        A.main(["timing", "trajectory.h5"])
    err = capsys.readouterr().err.strip()
    assert stop.value.code == 2 and "h5py" in err and "\n" not in err
    n = 10
    start = 71 * np.arange(n)
    obs = trajectory(np.arange(n))
    log = dict(zip(A.TIMING_KEYS, (start, start + 66, start + 3, obs, np.r_[obs[1:], obs[-1:]])))
    monkeypatch.setitem(sys.modules, "h5py", types.ModuleType("h5py"))
    monkeypatch.setattr(A, "read_timing", lambda path: log)
    assert A.main(["timing", "a.h5", "b.h5"]) == 0
    assert "send_after_read: median 63.0" in capsys.readouterr().out
