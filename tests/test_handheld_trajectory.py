"""The handheld replay hook's host half (tooling/handheld/trajectory.py): a recorded trajectory loads, resamples
to the control rate (slerped rotations) and becomes the canonical actions a policy's answer would, starting where
the recording starts; tracking errors are what they say. Host only (the replay itself is staged for GPU)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.knobs import BimanualKnobs
from realm.robots.handheld.frames import DatasetFrames, joints_tcp, wire_pose
from realm.robots.handheld.robot import HandheldRobot
from tooling.handheld import trajectory as T


def _recording(robot, tmp_path, rate=60.0, seconds=1.0):
    "A recording at ``rate``: the left hand rising 10 cm while rolling 40 degrees, the jaw closing; the right still."
    times = np.arange(0.0, seconds + 1e-9, 1.0 / rate)
    data = {"t": times}
    for side in robot.sides:
        frames = DatasetFrames(robot.spec.dataset, side)
        poses, openings = [], []
        for t in times:
            pose = robot.start_pose(side).copy()
            if side == "left":
                pose[2, 3] += 0.1 * t / seconds
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", 40 * t / seconds, degrees=True).as_matrix()
            poses.append(wire_pose(frames.from_realm(pose), robot.spec.dataset.quat_order))
            openings.append(frames.opening_to_dataset(0.08 - (0.05 * t / seconds if side == "left" else 0.0)))
        data[f"{side}_pose"], data[f"{side}_opening"] = np.array(poses), np.array(openings)
    path = tmp_path / "recording.npz"
    np.savez(path, **data)
    return path


def test_a_recording_becomes_the_canonical_actions_of_its_poses(tmp_path):
    robot = HandheldRobot(knobs=BimanualKnobs())
    recorded = T.resample(T.load(_recording(robot, tmp_path)), robot.control_hz, robot.spec.dataset.quat_order)
    assert np.diff(recorded["t"]) == pytest.approx(1.0 / robot.control_hz)
    first = T.start_state(robot, recorded)
    np.testing.assert_allclose(first, robot.start_canonical(), atol=1e-9)   # this recording starts at the start pose
    actions = T.canonical_actions(robot, recorded, first)
    assert actions.shape == (len(recorded["t"]), robot.action_dim)
    end = joints_tcp(actions[-1, 0:6])
    np.testing.assert_allclose(end[2, 3], robot.start_pose("left")[2, 3] + 0.1, atol=1e-9)
    roll = Rotation.from_matrix(robot.start_pose("left")[:3, :3].T @ end[:3, :3]).as_euler("xyz", degrees=True)
    np.testing.assert_allclose(roll, [0.0, 0.0, 40.0], atol=1e-6)
    assert actions[-1, 6] == pytest.approx(robot.jaw.fraction(0.03))
    np.testing.assert_allclose(actions[:, 7:], np.tile(robot.start_canonical()[7:], (len(actions), 1)), atol=1e-9)
    assert np.abs(np.diff(actions[:, :6], axis=0)).max() < 0.05            # continuous joint values


def test_tracking_reports_position_and_rotation_errors():
    commanded = np.tile(np.eye(4), (3, 1, 1))
    measured = commanded.copy()
    measured[1, :3, 3] = [0.003, 0.0, 0.004]
    measured[2, :3, :3] = Rotation.from_euler("x", 2.0, degrees=True).as_matrix()
    errors = T.tracking(commanded, measured)
    assert errors["position_m"]["max"] == pytest.approx(0.005)
    assert errors["rotation_deg"]["max"] == pytest.approx(2.0)


def test_a_malformed_recording_is_refused(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, t=np.array([0.0, 1.0]), left_pose=np.zeros((2, 7)))
    with pytest.raises(ValueError, match="missing"):
        T.load(path)
