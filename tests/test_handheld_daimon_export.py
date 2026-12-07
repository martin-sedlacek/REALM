"""DM-DataClaw placement-replay exporter on a synthetic pair session: the replay keys, the REALM TCP, the per-unit
angle map, the video clock; the file loads and places through the UMI_dm_dataclaw profile (host only)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from realm.config.knobs import BimanualKnobs
from realm.robots.handheld.robot import HandheldRobot
from tests.test_handheld_daimon import make_session
from tooling.handheld import trajectory as T
from tooling.handheld.daimon import export_replay, kinematics, layout

RAW = kinematics.load_spec()


def pair(tmp_path, serials=("DAG911262R00207E", "DAG911262R00197E")):
    root = make_session(tmp_path / "pair", episodes=2, frames=40)
    meta = json.loads((root / "episodes_metadata.json").read_text())
    for entry in meta.values():
        entry["left_device_id"], entry["right_device_id"] = serials
    (root / "episodes_metadata.json").write_text(json.dumps(meta))
    info = json.loads((root / "meta" / "info.json").read_text())
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    (root / "meta" / "info.json").write_text(json.dumps(info))
    rows = []
    for e in range(2):
        row = {"episode_index": e}
        for key in ("left_cam_left", "right_cam_right"):
            prefix = f"videos/observation.images.{key}"
            row.update({f"{prefix}/chunk_index": 0, f"{prefix}/file_index": e,
                        f"{prefix}/from_timestamp": 10.0 * e + (0.5 if "right" in key else 0.0)})
        rows.append(row)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    return root


def test_export_writes_the_replay_keys(tmp_path):
    root = pair(tmp_path)
    data, header = export_replay.export(root, 1)
    session = layout.load_session(root, with_action=False)
    rows = session.rows(1)
    assert set(data) == {"t", *(f"{s}_{k}" for s in ("left", "right") for k in ("T_in_world", "finger_angle",
                                                                                 "video_time"))}
    tcp = kinematics.pose_matrix(RAW["tcp"])
    for side in ("left", "right"):
        pose = session.pose(side, rows)
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = Rotation.from_quat(pose[5, 3:]).as_matrix(), pose[5, :3]
        np.testing.assert_allclose(data[f"{side}_T_in_world"][5], base @ tcp, atol=1e-12)   # the REALM TCP
    angle = session.state[rows, session.layout.gripper["left"]]
    np.testing.assert_allclose(data["left_finger_angle"], np.clip(0.35 + 0.8 * angle, 0.0, 0.385773))  # its unit
    angle = session.state[rows, session.layout.gripper["right"]]
    np.testing.assert_allclose(data["right_finger_angle"], np.clip(0.38 + 0.8 * angle, 0.0, 0.385773))  # fallback
    np.testing.assert_allclose(data["right_video_time"], 10.5 + data["t"] - data["t"][0])
    assert header["units"]["left"]["calibrated_lens"] and not header["units"]["right"]["calibrated_lens"]
    assert header["units"]["left"]["video"] == "videos/observation.images.left_cam_left/chunk-000/file-001.mp4"
    assert header["worlds"] == "per_hand" and "CC BY-NC-SA" in header["licence"]


def test_an_unknown_unit_takes_the_shared_map(tmp_path):
    data, header = export_replay.export(pair(tmp_path, ("DAGXXX", "DAG911262R000153")), 0)
    assert not header["units"]["left"]["in_spec_units"] and header["units"]["left"]["angle_map"]["offset"] == 0.38
    assert header["units"]["right"]["angle_map"]["offset"] == 0.41
    assert header["replay_units"] == "right=DAG911262R000153"


def test_single_hand_sessions_and_placeholders_are_refused(tmp_path):
    with pytest.raises(ValueError, match="both hands"):
        export_replay.export(make_session(tmp_path / "one", robot_type="ugripper_left"), 0)
    root = pair(tmp_path)
    frame = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    state = np.stack(frame["observation.state"].to_numpy())
    state[3, 7] = layout.PLACEHOLDER
    frame["observation.state"] = list(state)
    frame.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    with pytest.raises(ValueError, match="placeholder"):
        export_replay.export(root, 0)


def test_the_export_loads_and_places_through_the_profile(tmp_path):
    data, header = export_replay.export(pair(tmp_path), 0)
    path = tmp_path / "ep0.npz"
    np.savez(path, **data)
    path.with_suffix(".json").write_text(json.dumps(header))
    replay = T.load_placement(path)
    assert replay["meta"]["device"] == "dm_dataclaw"
    robot = HandheldRobot(knobs=BimanualKnobs(), device="dm_dataclaw")
    actions, kept, targets = T.placement_actions(robot, replay, "per_hand")
    assert actions.shape == (len(data["t"]), 14) and all(k.all() for k in kept.values())
    for side in ("left", "right"):
        assert targets[side][:, 2, 3].min() == pytest.approx(robot.table_z_in_torso())
        np.testing.assert_allclose(targets[side][0, :2, 3], robot.start_pose(side)[:2, 3], atol=1e-9)
    assert ((actions[:, [6, 13]] >= 0) & (actions[:, [6, 13]] <= 1)).all()
