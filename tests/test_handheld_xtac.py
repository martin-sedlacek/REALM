"""XTac-UMI-G1 device lane: the spec contract and the TacVerse analysis tools, on small fixtures.

No dataset, no CAD clone and no simulator: the fixtures are synthetic TacVerse-shaped arrays (and a
two-episode LeRobot directory written with pyarrow), a two-finger URDF with box STL meshes, and the
committed ``realm/config/robots/handheld/xtac_umi_g1/spec.yaml`` (its realm.handheld/1 blocks through the framework loader,
its ``extras.device`` through tooling.handheld.xtac.spec).
"""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from tooling.handheld.xtac import cad, checks, geometry as g, spec as spec_mod, wrist_video

FPS = 30


# ---- fixtures ------------------------------------------------------------------------------------------

def _hand(pos, rot, opening):
    return np.concatenate([pos, g.matrix_to_rot6d(rot), [opening]])


def synthetic_task(frames=60, episodes=2, v=(0.1, 0.0, 0.0), w=0.5, mirrored=True, head=True):
    """A TacVerse-shaped task: the right TCP in the standard grip (X fwd, Y left, Z up), the left one
    mirrored-v1 (rotated 180 deg about X), moving at constant velocity ``v`` and yaw rate ``w``.

    The action is the next state; the last action is one more sample (as the real sample has it)."""
    rows_s, rows_a, ep_i, fr_i, ts = [], [], [], [], []
    for ep in range(episodes):
        def state(k):
            t = k / FPS
            yaw = g.rot_z(w * t)
            right = _hand(np.array([0.3, -0.15, -0.6]) + np.array(v) * t, yaw, 0.5 + 0.4 * np.sin(t))
            left_rot = yaw @ (g.rot_x(np.pi) if mirrored else np.eye(3))
            left = _hand(np.array([0.3, 0.15, -0.6]) + np.array(v) * t, left_rot, 0.5)
            parts = [left, right]
            if head:
                parts.append(np.concatenate([[0.0, 0.0, 0.0], g.matrix_to_rot6d(np.eye(3))]))
            return np.concatenate(parts)
        for k in range(frames):
            rows_s.append(state(k))
            rows_a.append(state(k + 1))
            ep_i.append(ep)
            fr_i.append(k)
            ts.append(k / FPS)
    return (np.array(rows_s, dtype=np.float32), np.array(rows_a, dtype=np.float32), np.array(ep_i),
            np.array(fr_i), np.array(ts, dtype=np.float32))


def write_box_stl(path, lo, hi):
    "A closed box as a binary STL (12 triangles)."
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1], lo[2] if i & 4 == 0 else hi[2]]
                  for i in range(8)])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    body = b"".join(struct.pack("<3f", 0, 0, 0) + c[list(f)].astype("<f4").tobytes() + b"\0\0" for f in faces)
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(faces)) + body)


FINGER_URDF = """<?xml version="1.0"?>
<robot name="fixture">
  <link name="right_base_link"><visual><geometry><mesh filename="../meshes/right/base.STL"/></geometry></visual></link>
  <link name="right_right_link"><visual><geometry><mesh filename="../meshes/right/finger.STL"/></geometry></visual></link>
  <joint name="right_right_joint" type="revolute"><origin xyz="0 -0.02 0.04" rpy="0 0 0"/>
    <parent link="right_base_link"/><child link="right_right_link"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.5" effort="1" velocity="1"/></joint>
  <link name="right_left_link"><visual><geometry><mesh filename="../meshes/right/finger_l.STL"/></geometry></visual></link>
  <joint name="right_left_joint" type="revolute"><origin xyz="0 0.02 0.04" rpy="0 0 0"/>
    <parent link="right_base_link"/><child link="right_left_link"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0" effort="1" velocity="1"/><mimic joint="right_right_joint" multiplier="-1" offset="0"/></joint>
  <link name="right_eef_link"/>
  <joint name="right_eef_joint" type="fixed"><origin xyz="0 0 0.14" rpy="0 0 0"/>
    <parent link="right_base_link"/><child link="right_eef_link"/></joint>
</robot>
"""


@pytest.fixture
def finger_model(tmp_path):
    "A base box and two 0.1 m fingers whose inner faces meet at y = 0 when closed."
    root = tmp_path / "pkg"
    (root / "urdf").mkdir(parents=True)
    (root / "meshes/right").mkdir(parents=True)
    (root / "urdf/fixture.urdf").write_text(FINGER_URDF)
    write_box_stl(root / "meshes/right/base.STL", [-0.03, -0.04, 0.0], [0.03, 0.04, 0.04])
    write_box_stl(root / "meshes/right/finger.STL", [-0.01, -0.01, 0.0], [0.01, 0.02, 0.1])     # inner face y = +0.02
    write_box_stl(root / "meshes/right/finger_l.STL", [-0.01, -0.02, 0.0], [0.01, 0.01, 0.1])
    return root


# ---- geometry ------------------------------------------------------------------------------------------

def test_rot6d_round_trip_and_columns():
    rot = g.rpy_matrix([0.3, -0.7, 1.9])
    r6 = g.matrix_to_rot6d(rot)
    np.testing.assert_allclose(r6[:3], rot[:, 0])                  # columns, not rows
    np.testing.assert_allclose(g.rot6d_to_matrix(r6), rot, atol=1e-12)
    n1, n2, dot = g.rot6d_residuals(r6[None])
    assert max(n1[0], n2[0], dot[0]) < 1e-12


def test_log_so3_and_quaternion():
    axis = np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5])
    for angle in (1e-6, 0.3, 2.5):
        np.testing.assert_allclose(g.log_so3(g.axis_rotation(axis, angle)), axis * angle, atol=1e-9)
    np.testing.assert_allclose(g.quat_wxyz_to_matrix([np.cos(0.4), 0, 0, np.sin(0.4)]), g.rot_z(0.8), atol=1e-12)


def test_stl_reader(tmp_path):
    write_box_stl(tmp_path / "b.stl", [0, 0, 0], [1, 2, 3])
    tri = g.read_stl(tmp_path / "b.stl")
    assert tri.shape == (12, 3, 3)
    np.testing.assert_allclose(tri.reshape(-1, 3).max(axis=0), [1, 2, 3])
    (tmp_path / "short.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 5) + b"\0" * 50)   # says 5, holds 1
    with pytest.raises(ValueError):
        g.read_stl(tmp_path / "short.stl")


# ---- convention checks ---------------------------------------------------------------------------------

def test_conventions_on_a_clean_fixture():
    state, action, ep, frame, ts = synthetic_task()
    assert checks.check_names(checks.STATE_NAMES + checks.HEAD_NAMES, head=True)["ok"]
    assert not checks.check_names(checks.STATE_NAMES, head=True)["ok"]
    assert checks.check_rot6d(state)["ok"]
    shift = checks.check_action_shift(state, action, ep, frame)
    assert shift["exact"] and not shift["last_holds_final_state"]
    assert shift["max_abs_last_frame"] == pytest.approx(shift["max_abs_last_step"], rel=0.2)
    assert checks.check_timing(ts, ep, frame, FPS)["ok"]
    grip = checks.check_gripper(state)
    assert grip["right"]["ok"] and grip["left"]["ok"]
    axes = checks.check_axes(state)
    assert axes["mirrored_v1"] and not axes["same_axes_v0"]
    assert axes["left_of_right"] == 1.0
    assert axes["right"]["tool_axis_away_from_head"]["columns"] == 1.0
    # the card's conversion turns the fixture into same-axes-v0
    assert checks.check_axes(checks.to_same_axes(state))["same_axes_v0"]
    anchor = checks.check_world_anchor(state, ep, frame)
    assert anchor["per_episode_anchor"]


def test_checks_catch_broken_data():
    state, action, ep, frame, ts = synthetic_task(mirrored=False)
    assert checks.check_axes(state)["same_axes_v0"] and not checks.check_axes(state)["mirrored_v1"]
    bad = state.copy()
    bad[5, 3:6] *= 1.01                                             # left c1 no longer unit
    assert not checks.check_rot6d(bad)["ok"]
    shifted = action.copy()
    shifted[3] += 1e-3
    assert not checks.check_action_shift(state, shifted, ep, frame)["exact"]
    gap = frame.copy()
    gap[10:60] += 1
    assert checks.check_timing(ts, ep, gap, FPS)["frame_gaps"] == 1
    out_of_range = state.copy()
    out_of_range[0, 19] = 1.2
    assert not checks.check_gripper(out_of_range)["right"]["ok"]


def test_envelopes_recover_known_rates():
    state, _, ep, frame, ts = synthetic_task(frames=90, v=(0.1, 0.05, 0.0), w=0.5)
    env = checks.envelopes(state, ts, ep, frame)
    for side in ("left", "right"):
        for mode in ("raw", "smoothed"):
            assert env[side]["lin_speed"][mode]["p50"] == pytest.approx(np.hypot(0.1, 0.05), rel=1e-3)
            assert env[side]["ang_speed"][mode]["p50"] == pytest.approx(0.5, rel=1e-3)
            assert env[side]["lin_acc"][mode]["max"] < 1e-3
            assert env[side]["ang_acc"][mode]["max"] < 1e-2
    # the right opening is 0.5 + 0.4 sin t: its rate never exceeds 0.4 per second
    assert env["right"]["open_rate"]["raw"]["max"] <= 0.4 + 1e-3
    conf = np.ones((len(ep), 2), dtype=np.float32)
    conf[20:25, 1] = 0.0
    assert checks.envelopes(state, ts, ep, frame, conf)["right"]["dropped_low_confidence_steps"] == 6


def test_start_poses():
    state, _, ep, frame, _ = synthetic_task()
    sp = checks.start_poses(state, ep, frame)
    np.testing.assert_allclose(sp["right"]["start_xyz_mean"], [0.3, -0.15, -0.6], atol=1e-6)
    np.testing.assert_allclose(sp["left"]["start_minus_head_mean"], [0.3, 0.15, -0.6], atol=1e-6)
    assert sp["right"]["start_tool_pitch_down_deg"]["p50"] == pytest.approx(0.0, abs=1e-4)
    assert sp["right"]["episode_min_z"]["p50"] == pytest.approx(-0.6, abs=1e-6)


def test_analyze_end_to_end(tmp_path):
    "A two-episode LeRobot directory with the sample's metadata layout runs through the CLI."
    import pyarrow as pa
    import pyarrow.parquet as pq

    state, action, ep, frame, ts = synthetic_task()
    task = tmp_path / "root/xtac-umi-g1/xtac-umi-g1-fixture"
    (task / "meta").mkdir(parents=True)
    (task / "data/chunk-000").mkdir(parents=True)
    names = checks.STATE_NAMES + checks.HEAD_NAMES
    info = {"fps": FPS, "total_episodes": 2, "total_frames": len(ep), "robot_type": "xtac_umi_g1",
            "tcp_frame_convention": "mirrored-v1", "features": {
                "observation.state": {"shape": [29], "names": names}, "action": {"shape": [29], "names": names},
                "observation.images.left_wrist": {"shape": [480, 640, 3], "info": {"video.fps": 30}}}}
    (task / "meta/info.json").write_text(json.dumps(info))
    (task / "meta/taccap_extrinsics.json").write_text(json.dumps({"version": 3, "episodes": [
        {"episode_index": i, "gripper_open_rad": {"left": 1.2, "right": 1.1}, "warnings": []} for i in range(2)]}))
    table = pa.table({"observation.state": list(state), "action": list(action), "episode_index": ep,
                      "frame_index": frame, "timestamp": ts,
                      "observation.tracker_confidence": list(np.ones((len(ep), 2), dtype=np.float32))})
    pq.write_table(table, task / "data/chunk-000/file-000.parquet")

    from tooling.handheld.xtac import analyze
    out = tmp_path / "report.json"
    assert analyze.main(["--root", str(tmp_path / "root"), "--out", str(out), "--markdown", str(tmp_path / "r.md")]) == 0
    report = json.loads(out.read_text())
    verdict = report["tasks"]["xtac-umi-g1-fixture"]["verdict"]
    assert verdict["mirrored_v1"] and verdict["action_is_next_state"] and not verdict["last_action_holds_final_state"]
    assert report["tasks"]["xtac-umi-g1-fixture"]["meta"]["gripper_open_rad"] == ['{"left": 1.2, "right": 1.1}']
    assert "Motion envelopes" in (tmp_path / "r.md").read_text()


# ---- CAD measurement -----------------------------------------------------------------------------------

def test_cad_jaw_curve_on_box_fingers(finger_model):
    urdf = g.parse_urdf(finger_model / "urdf/fixture.urdf")
    assert cad.finger_joints(urdf) == ("right_right_link", "right_left_link")
    pts = {link: cad._vertices(finger_model, "right", urdf["links"][link]["visuals"])
           for link in ("right_right_link", "right_left_link")}
    curve = cad.jaw_curve(urdf, pts, [0.0, 0.2, 0.5])
    assert curve[0]["gap_m"] == pytest.approx(0.0, abs=1e-9)
    # the inner pad edge (link y = +-0.02, z in [0.085, 0.1]) swings out: the gap is set at the pad's root
    for point in curve[1:]:
        q = point["angle_rad"]
        inner = -0.02 + 0.02 * np.cos(q) - 0.085 * np.sin(q)      # the right pad's innermost y at angle q
        assert point["gap_m"] == pytest.approx(-2 * inner, abs=2e-3)
    assert [p["gap_m"] for p in curve] == sorted(p["gap_m"] for p in curve)


def test_cad_surface_points_fill_faces():
    tri = np.array([[[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]]], dtype=float)
    pts = cad.surface_points(tri, step=0.002)
    assert len(pts) > 3
    assert np.all(pts[:, 0] + pts[:, 1] <= 0.01 + 1e-9)


def test_cad_data_tcp_composes_the_extrinsic(finger_model):
    urdf = g.parse_urdf(finger_model / "urdf/fixture.urdf")
    urdf["joints"]["right_tracker_link"] = {"name": "t", "type": "fixed", "parent": "right_base_link", "child": "right_tracker_link",
                                            "origin": g.transform([0.0, 0.01, 0.0], g.rot_y(np.pi / 2)), "axis": np.array([1.0, 0, 0]),
                                            "lower": None, "upper": None, "mimic": None}
    tcp = cad.data_tcp(urdf, "right", {"right": {"position_m": [0.0, 0.0, 0.1], "quaternion_wxyz": [1, 0, 0, 0]}})
    np.testing.assert_allclose(tcp["xyz"], [0.1, 0.01, 0.0], atol=1e-9)


# ---- the committed device spec -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def device_spec():
    return spec_mod.load_spec()


def test_spec_passes_its_own_contract(device_spec):
    assert spec_mod.problems(device_spec) == []


def test_spec_contract_catches_mistakes(device_spec):
    import copy
    broken = copy.deepcopy(device_spec)
    broken["hands"]["left"]["tcp_data"]["xyz"]["value"][0] += 1e-3
    broken["jaw"]["stroke_at_pads"]["source"] = None
    del broken["jaw"]["stroke_at_pads"]["source"]
    broken["hands"]["right"]["collision"]["primitives"][0]["size"]["status"] = "guessed"
    broken["axis_convention"]["R_body_tcp"]["left"]["value"] = broken["axis_convention"]["R_body_tcp"]["right"]["value"]
    found = "\n".join(spec_mod.problems(broken))
    assert "tracker x tracker_to_tcp_data position" in found
    assert "stroke_at_pads: has a value but no source" in found
    assert "unknown status 'guessed'" in found
    assert "mirrored-v1" in found


def test_spec_gaps_stay_marked_missing(device_spec):
    "The gaps the sources leave are explicit; a later edit that fills one must also drop the marker."
    assert "missing" in device_spec["jaw"]["force_limit"]
    assert "missing" in device_spec["wrist_camera_optics"]["intrinsics"]["per_unit"]
    assert device_spec["wrist_camera_optics"]["intrinsics"]["reference_640x480"]["status"] == "reference"
    assert device_spec["jaw"]["opening_to_finger_angle"]["status"] == "assumed"
    for side in ("left", "right"):
        assert "missing" in device_spec["hands"][side]["mass"]


def test_spec_opening_maps(device_spec):
    pos = np.linspace(0, 1, 11)
    np.testing.assert_allclose(spec_mod.width_to_opening(device_spec, spec_mod.opening_to_width(device_spec, pos)), pos, atol=1e-6)
    np.testing.assert_allclose(spec_mod.opening_to_finger(device_spec, [0.0, 1.0, 2.0]), [0.0, 0.5047492196767601, 0.5047492196767601])
    widths = spec_mod.opening_to_width(device_spec, np.linspace(0, 1, 21))
    assert widths[0] == 0.0 and widths[-1] == pytest.approx(device_spec["jaw"]["stroke_at_pads"]["value"])
    assert np.all(np.diff(widths) > 0)


def test_spec_camera_is_above_the_jaws_in_the_standard_grip(device_spec):
    "In the standard grip the right TCP is X fwd / Y left / Z up: the camera sits behind and above it."
    for which in ("mount_in_tcp_cad", "mount_in_tcp_data"):
        right = device_spec["hands"]["right"]["wrist_camera"][which]["xyz"]["value"]
        left = device_spec["hands"]["left"]["wrist_camera"][which]["xyz"]["value"]
        assert right[0] < -0.1 and right[2] > 0.05          # behind, up (+Z_tcp)
        assert left[0] < -0.1 and left[2] < -0.05           # behind, up (= -Z_tcp on the left)


# ---- wrist video measurement (pure parts) --------------------------------------------------------------

def test_wrist_circle_and_occlusion():
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    circle = (78.0, 58.0, 85.0)
    lit = (xx - circle[0]) ** 2 + (yy - circle[1]) ** 2 <= circle[2] ** 2
    mean = np.where(lit, 120.0, 2.0)
    fit = wrist_video.image_circle(mean)
    np.testing.assert_allclose(fit, circle, atol=1.5)
    std = np.full((h, w), 30.0)
    std[100:, 40:120] = 1.0                                         # a static gripper at the bottom
    occluded, outside = wrist_video.classify(std, fit, (h, w))
    summary = wrist_video.mask_summary(occluded, outside)
    assert summary["occluded_bbox_xyxy"][1] == 100
    assert summary["occluded_band_top_row"] == 100
    assert summary["occluded_fraction_of_circle"] == pytest.approx(occluded.sum() / (~outside).sum())
    stats = wrist_video.RunningStats((2, 2))
    for v in (1.0, 2.0, 3.0):
        stats.add(np.full((2, 2), v))
    np.testing.assert_allclose(stats.mean, 2.0)
    np.testing.assert_allclose(stats.std, 1.0)
    frame = np.full((4, 4), 64.0)
    np.testing.assert_allclose(wrist_video.normalise_exposure(frame, np.ones((4, 4), bool)), 128.0)


# ---- CAD silhouette in the wrist camera, and the replay export -----------------------------------------

LENS = {"fx": 213.0, "fy": 212.0, "cx": 321.0, "cy": 240.0, "k1": -0.0172, "k2": 0.0091, "k3": -0.0146, "k4": 0.0051}


def test_fisheye_projection():
    from tooling.handheld.xtac import silhouette
    pts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    u, v, theta = silhouette.project_fisheye(pts, LENS)
    assert (u[0], v[0]) == (pytest.approx(321.0), pytest.approx(240.0))
    t = np.pi / 4
    td = t * (1 + LENS["k1"] * t ** 2 + LENS["k2"] * t ** 4 + LENS["k3"] * t ** 6 + LENS["k4"] * t ** 8)
    assert u[1] == pytest.approx(321.0 + 213.0 * td) and v[1] == pytest.approx(240.0)
    assert theta[2] == pytest.approx(np.pi / 2) and v[2] < 240.0          # 90 deg off axis is still imaged


def test_silhouette_shift_fit_recovers_a_known_offset():
    from tooling.handheld.xtac import silhouette
    h, w = 120, 160
    mask = np.zeros((h, w), bool)
    mask[70:110, 30:60] = True
    mask[70:110, 100:130] = True
    edges = silhouette.outline(np.roll(np.roll(mask, 6, axis=0), -4, axis=1))
    du, dv, before, after = silhouette.fit_shift(silhouette.outline(mask), edges, search=12)
    assert (du, dv) == (-4, 6)
    assert after == 0.0 and before > 3.0


def test_silhouette_of_points_ahead_of_the_camera():
    from tooling.handheld.xtac import silhouette
    plate = np.stack(np.meshgrid(np.linspace(-0.01, 0.01, 41), np.linspace(-0.01, 0.01, 41)), -1).reshape(-1, 2)
    points = np.column_stack([plate, np.full(len(plate), 0.1)])            # a 2 cm plate 10 cm ahead
    mask = silhouette.silhouette(points, np.eye(4), LENS, (640, 480))
    vs, us = np.nonzero(mask)
    assert abs(us.mean() - 321) < 1 and abs(vs.mean() - 240) < 1
    assert 30 < us.max() - us.min() < 50                                      # ~0.2 rad x 213 px


def test_export_replay_recovers_the_body(device_spec):
    from tooling.handheld.xtac import export_replay
    state, _, ep, frame, ts = synthetic_task()
    rows = ep == 0
    replay = export_replay.episode_replay(state[rows], frame[rows], ts[rows], device_spec, FPS)
    for side in ("left", "right"):
        hand = device_spec["hands"][side]
        body_tcp = g.transform(hand["tcp_data"]["xyz"]["value"], np.asarray(hand["tcp_data"]["R_body_tcp"]["value"], float))
        np.testing.assert_allclose(replay[f"{side}_body_in_world"] @ body_tcp, replay[f"{side}_tcp_in_world"], atol=1e-6)
        assert replay[f"{side}_finger_angle"].max() <= 0.5047492196767601
        assert np.all(replay[f"{side}_opening"] >= 0) and replay[f"{side}_opening"].max() <= 0.140092
    # the framework's placement reader takes it as written
    import tempfile
    from tooling.handheld import trajectory
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(f"{tmp}/r.npz", **replay)
        loaded = trajectory.load_placement(f"{tmp}/r.npz")
    assert {"t", "left_T_in_world", "right_finger_angle", "right_opening"} <= set(loaded)
    # in the standard grip both bodies point their tool axis (body +Z) forward along world +X
    np.testing.assert_allclose(replay["right_body_in_world"][0, :3, 2], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(replay["left_body_in_world"][0, :3, 2], [1, 0, 0], atol=1e-6)
    # ... and the wrist camera side (body -X) up, on both hands
    np.testing.assert_allclose(replay["right_body_in_world"][0, :3, 0], [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(replay["left_body_in_world"][0, :3, 0], [0, 0, -1], atol=1e-6)


def test_png_writer(tmp_path):
    import zlib
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    wrist_video.write_png(tmp_path / "a.png", img)
    data = (tmp_path / "a.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    idat = data.index(b"IDAT")
    length = struct.unpack(">I", data[idat - 4:idat])[0]
    raw = zlib.decompress(data[idat + 4:idat + 4 + length])
    assert raw == b"".join(b"\x00" + img[r].tobytes() for r in range(3))


def test_compare_render_on_a_synthetic_render():
    "A render whose gripper sits 4 px right of the recorded one is reported as a (-4, 0) shift."
    from tooling.handheld.xtac import compare_render
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    lit = (xx - 80) ** 2 + (yy - 60) ** 2 < 90 ** 2
    grip = np.zeros((h, w), bool)
    grip[80:118, 30:60] = True
    grip[80:118, 100:130] = True
    recorded = np.where(lit, 150.0, 0.0)
    recorded[grip] = 20.0
    means = {"circle": np.array([80.0, 60.0, 90.0]), "0.9-1.0_mean": recorded}
    moved = np.roll(grip, 4, axis=1)
    rgb = np.repeat(np.where(lit, 150, 0)[None, :, :, None], 3, axis=3).astype(np.uint8).repeat(5, axis=0)
    gap = spec_mod.opening_to_width(spec_mod.load_spec(), 0.95)                # the replay writes metres
    render = {"rgb": rgb, "gripper_mask": np.repeat(moved[None], 5, axis=0), "opening": np.full(5, gap)}
    out = compare_render.compare(render, means)
    b = out["bins"]["0.9-1.0"]
    assert b["best_shift_px"] == [-4, 0]
    assert b["rendered_occluded_fraction"] == pytest.approx(moved.mean())


def test_silhouette_poses_the_fingers(finger_model):
    "Opening the jaw moves the finger points outwards; the base stays put."
    from tooling.handheld.xtac import silhouette
    urdf = g.parse_urdf(finger_model / "urdf/fixture.urdf")
    points = silhouette.link_points(urdf, finger_model, "right")
    closed, opened = silhouette.posed_points(urdf, points, 0.0), silhouette.posed_points(urdf, points, 0.4)
    assert closed.shape == opened.shape
    assert np.abs(opened[:, 1]).max() > np.abs(closed[:, 1]).max() + 0.02


# ---- the realm.handheld/1 blocks of spec.yaml -----------------------------------------------------------

def test_framework_blocks_agree_with_the_sourced_values():
    assert spec_mod.framework_problems(spec_mod.load_framework_spec()) == []


def test_framework_agreement_catches_a_drift():
    import copy
    full = copy.deepcopy(spec_mod.load_framework_spec())
    full["dataset"]["sides"]["left"]["tcp_offset"][1] += 1e-3
    full["jaw"]["map"][3][0] += 1e-3
    full["controller"]["position"]["max_speed"] = 0.4
    found = "\n".join(spec_mod.framework_problems(full))
    assert "dataset.sides.left.tcp_offset" in found and "jaw.map" in found and "controller.position.max_speed" in found


def test_the_framework_loader_reads_the_spec():
    "The profile loads with its per-side TCPs and models; the missing values take the maintainer's defaults."
    from realm.robots.handheld import spec as S
    spec = S.load_spec("xtac_umi_g1")
    assert spec.profile == "UMI_xtac_g1" and spec.dataset.rotation == "rot6d" and spec.dataset.head
    right, left = (np.asarray(spec.dataset.tcp_for(s)[0]) for s in ("right", "left"))
    np.testing.assert_allclose(left, right @ np.diag([1.0, -1.0, -1.0]), atol=1e-12)    # mirrored-v1: a rotation
    assert spec.urdf_of("left").endswith("master_left.urdf") and spec.urdf_of("right").endswith("master_right.urdf")
    defaulted = " ".join(spec.defaulted)
    assert "force_limit_n" in defaulted and "latency_s" in defaulted and "mass_kg" in defaulted
    head = spec.embodiment.head_camera
    assert head.source == "realm_choice" and head.mount == "dataset_head" and head.size == (640, 480)


def test_the_realm_chosen_head_camera_sees_the_table_and_both_hands():
    "Projected through the loaded head camera: both start TCPs and the table top in front of the torso are in frame."
    from realm.robots.handheld import spec as S
    from realm.robots.handheld.robot import ROBOTS
    spec = S.load_spec("xtac_umi_g1")
    head = spec.embodiment.head_camera
    inv = np.linalg.inv(head.pose.matrix())
    robot = ROBOTS["UMI_xtac_g1"]()
    table = spec.embodiment.table_height_m - spec.embodiment.torso_position[2]     # the table top in O
    points = [robot.start_pose(side)[:3, 3] for side in ("left", "right")]
    points += [[x, y, table] for x in (0.15, 0.65) for y in (-0.4, 0.0, 0.4)]
    for point in points:
        cam = inv[:3, :3] @ np.asarray(point, float) + inv[:3, 3]
        u, v = head.fx * cam[0] / cam[2] + head.cx, head.fy * cam[1] / cam[2] + head.cy
        assert cam[2] > 0 and 0 <= u < head.size[0] and 0 <= v < head.size[1], (point, u, v)
    assert "head_left" in robot.camera_specs()
