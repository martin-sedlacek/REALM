"""DM-DataClaw real2sim analysis on the host: conventions, motion envelopes, jaw map, start poses.

    # CAD numbers for the spec (vendor checkout path is configurable, never committed):
    python -m tooling.handheld.daimon.analysis cad --vendor-root /path/to/TacClaw-Infinity
    # data checks over a downloaded sample of huggingface.co/datasets/daimonrobotics/Daimon-Infinity:
    python -m tooling.handheld.daimon.analysis data --base /path/to/hf/DM-DataClaw/datasets \
        --out tmp/handheld/daimon/data_report.json

`data` reads every session under --base that has data/*.parquet and writes one JSON: per session the layout,
mask, quaternion, frame and calibration checks, the motion envelope per hand, and the start poses; plus pooled
envelopes and the per-device intrinsics table. Nothing here needs a GPU or the video files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from tooling.handheld.daimon import kinematics, layout

QUANTILES = (0.5, 0.95, 0.99, 0.999, 1.0)
GRAVITY = 9.80665


def quantiles(values) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {("max" if q == 1.0 else f"p{q * 100:g}"): float(np.quantile(v, q)) for q in QUANTILES}


# --- (a) conventions ---------------------------------------------------------------------------------------

def check_layout(session: layout.Session) -> dict:
    s, lay = session.state, session.layout
    valid = layout.valid_mask(s)
    hands = session.hands
    out = {"card_mismatches": lay.card_mismatches(), "names_equal_card": lay.names == layout.CARD_STATE_NAMES,
           "hands_with_pose": hands, "robot_type": session.robot_type}
    expected = {"dual_ugripper": ["left", "right"], "ugripper_left": ["left"], "ugripper_right": ["right"]}
    out["robot_type_matches_hands"] = expected.get(session.robot_type) == hands
    # The placeholder fills a whole column or none of it: a partially-valid column would mean dropouts.
    partial = [lay.names[i] for i in range(s.shape[1]) if 0 < valid[:, i].mean() < 1]
    out["partially_valid_columns"] = partial
    out["valid_columns"] = [lay.names[i] for i in range(s.shape[1]) if valid[:, i].all()]
    nan = ~np.isfinite(s)
    out["non_finite_values"] = int(nan.sum())
    near = np.abs(s - layout.PLACEHOLDER) < 1.0
    out["near_placeholder_not_exact"] = int((near & (s != layout.PLACEHOLDER)).sum())
    quat = {}
    for side in hands:
        q = s[:, lay.pose[side][3:]]
        n = np.linalg.norm(q, axis=1)
        flips = np.einsum("ij,ij->i", q[1:], q[:-1]) < 0
        same_ep = session.episode[1:] == session.episode[:-1]
        quat[side] = {"norm_min": float(n.min()), "norm_max": float(n.max()),
                      "sign_flips_within_episode": int((flips & same_ep).sum()),
                      "qw_negative_fraction": float((q[:, 3] < 0).mean())}
    out["quaternion"] = quat
    if session.action is not None:
        a = session.action
        names = session.info["features"]["action"]["names"]
        where = {n: i for i, n in enumerate(names)}
        same = {}
        for side in hands:
            cols = [f"{side}_{f}" for f in layout.POSE_FIELDS] + [f"gripper_{side}"]
            same[side] = float(np.max(np.abs(a[:, [where[c] for c in cols]] - s[:, [lay.names.index(c) for c in cols]])))
        out["action_minus_state_max_abs"] = same
    ts = []
    for e in session.episodes():
        rows = session.rows(e)
        ts.append(np.diff(session.timestamp[rows]))
        if not np.array_equal(session.frame[rows], np.arange(len(rows))):
            out.setdefault("episodes_with_frame_gaps", []).append(int(e))
    dt = np.concatenate(ts) if ts else np.array([])
    out["dt"] = {"min": float(dt.min()), "max": float(dt.max())} if len(dt) else {}
    out["episode_lengths"] = quantiles([len(session.rows(e)) for e in session.episodes()])
    return out


def calibration_summary(session: layout.Session) -> dict:
    """Per side: device ids, calibration status/date counts from episodes_metadata.json."""
    out: Dict[str, dict] = {}
    for meta in session.episodes_metadata.values():
        cal = meta.get("calibration", {})
        if "calibration_info" in cal:  # single-device session
            side = str(meta.get("device_side", "")).lower()
            items = [(side, meta.get("device_id"), cal["calibration_info"])]
        else:
            items = [(s, meta.get(f"{s}_device_id"), cal.get(f"{s}_calibration_info", {})) for s in ("left", "right")]
        for side, dev, info in items:
            key = f"{side}:{dev}:{info.get('calibration_status')}:{info.get('calibration_date')}"
            out.setdefault(side, {}).setdefault(key, 0)
            out[side][key] += 1
        if not meta.get("exist_pose", True):
            out.setdefault("episodes_without_pose", 0)
            out["episodes_without_pose"] = out["episodes_without_pose"] + 1
    return out


def camera_intrinsics(session: layout.Session) -> dict:
    out = {}
    for key, feat in session.camera_features().items():
        intr = feat.get("intrinsics", {})
        for res, k in intr.items():
            placeholder = (k["fx"], k["fy"], k["ppx"], k["ppy"]) == (1000.0, 1000.0, 960.0, 540.0)
            out[key.split(".")[-1]] = {"resolution": res, "fx": k["fx"], "fy": k["fy"], "cx": k["ppx"], "cy": k["ppy"],
                                       "placeholder": placeholder,
                                       "has_distortion": "distortion_coeffs" in feat,
                                       "has_extrinsic": any(n in feat for n in ("imu_to_rgb_camera", "base_link_to_main_camera")),
                                       "codec": feat.get("info", {}).get("video.codec")}
    return out


def gyro_mount(session: layout.Session, side: str, min_rate: float = 0.5):
    """IMU-in-base_link rotation from the gyro: Kabsch between the pose-derived body angular velocity and the
    gyro, over moving frames. Returns (Rotation or None, residual angles deg, samples used)."""
    from scipy.spatial.transform import Rotation

    lay, s = session.layout, session.state
    gyro = s[:, lay.imu[side][3:]]
    w_body, w_imu = [], []
    for e in session.episodes():
        rows = session.rows(e)
        if len(rows) < 3:
            continue
        r = Rotation.from_quat(s[rows][:, lay.pose[side][3:]])
        w = (r[:-1].inv() * r[1:]).as_rotvec() * layout.FPS  # body rate between frames t and t+1
        g = 0.5 * (gyro[rows][:-1] + gyro[rows][1:])
        w_body.append(w)
        w_imu.append(g)
    if not w_body:
        return None, np.array([]), 0
    w_body, w_imu = np.vstack(w_body), np.vstack(w_imu)
    keep = (np.linalg.norm(w_body, axis=1) > min_rate) & (np.linalg.norm(w_imu, axis=1) > min_rate)
    keep &= layout.valid_mask(w_imu).all(axis=1)
    if keep.sum() < 50:
        return None, np.array([]), int(keep.sum())
    r_bi, _ = Rotation.align_vectors(w_body[keep], w_imu[keep])
    pred = r_bi.apply(w_imu[keep])
    cos = np.einsum("ij,ij->i", pred, w_body[keep]) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(w_body[keep], axis=1))
    return r_bi, np.degrees(np.arccos(np.clip(cos, -1, 1))), int(keep.sum())


def fit_gravity(session: layout.Session, side: str, iterations: int = 10, static_rate: float = 0.2) -> dict:
    """The IMU mount in base_link and each episode's world 'up' from the IMU.

    The mount comes from the gyro (`gyro_mount`): it needs no world. Static samples (|a| within 0.3 m/s^2 of
    g, |gyro| < 0.2 rad/s) then give each episode's up as the mean of R_wb(t) R_bi a(t) (specific force points
    up at rest); a few alternations with a Kabsch on those samples refine the mount. A gravity-aligned shared
    world would give one up for every episode; the spread says how far from it they are.
    """
    from scipy.spatial.transform import Rotation

    lay, s = session.layout, session.state
    acc = s[:, lay.imu[side][:3]]
    gyro = s[:, lay.imu[side][3:]]
    if not layout.valid_mask(acc).all():
        return {"status": "no imu"}
    static = (np.abs(np.linalg.norm(acc, axis=1) - GRAVITY) < 0.3) & (np.linalg.norm(gyro, axis=1) < static_rate)
    rows = np.flatnonzero(static)
    if len(rows) < 50:
        return {"status": "too few static samples", "static": int(len(rows))}
    r_wb = Rotation.from_quat(s[rows][:, lay.pose[side][3:]])
    a_hat = acc[rows] / np.linalg.norm(acc[rows], axis=1, keepdims=True)
    eps = session.episode[rows]
    r_gyro, gyro_resid, gyro_n = gyro_mount(session, side)
    r_bi = r_gyro if r_gyro is not None else Rotation.identity()
    ups = {}
    for i in range(iterations + 1):
        world = r_wb.apply(r_bi.apply(a_hat))
        ups = {}
        for e in np.unique(eps):
            m = eps == e
            if m.sum() >= 5:
                v = world[m].mean(axis=0)
                ups[int(e)] = v / np.linalg.norm(v)
        if i == iterations:
            break
        keep = np.isin(eps, list(ups))
        target = r_wb[keep].inv().apply(np.stack([ups[int(e)] for e in eps[keep]]))
        r_bi, _ = Rotation.align_vectors(target, a_hat[keep])
    keep = np.isin(eps, list(ups))
    world = r_wb[keep].apply(r_bi.apply(a_hat[keep]))
    resid = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", world, np.stack([ups[int(e)] for e in eps[keep]])), -1, 1)))
    up = np.stack(list(ups.values()))
    mean_up = up.mean(axis=0) / np.linalg.norm(up.mean(axis=0))
    spread = np.degrees(np.arccos(np.clip(up @ mean_up, -1, 1)))
    # base_link axes against up, over every frame of the episodes with an up estimate.
    all_rows = np.flatnonzero(np.isin(session.episode, list(ups)))
    r_all = Rotation.from_quat(s[all_rows][:, lay.pose[side][3:]])
    up_rows = np.stack([ups[int(e)] for e in session.episode[all_rows]])
    axis_up = {ax: quantiles(np.einsum("ij,ij->i", r_all.apply(np.eye(3)[i]), up_rows)) for i, ax in enumerate("xyz")}
    m = r_bi.as_matrix()
    gyro_vs_final = (float(np.degrees((r_gyro.inv() * r_bi).magnitude())) if r_gyro is not None else None)
    return {"static_samples": int(len(rows)), "episodes": len(ups),
            "gyro_mount_samples": gyro_n, "gyro_mount_residual_deg": quantiles(gyro_resid),
            "gyro_mount_vs_refined_deg": gyro_vs_final,
            "imu_in_base_matrix": m.round(3).tolist(),
            "imu_in_base_nearest_permutation": np.round(m).astype(int).tolist(),
            "imu_in_base_off_permutation_deg": float(Rotation.from_matrix(m @ _nearest_rotation(np.round(m)).T).magnitude() * 180 / np.pi),
            "residual_deg": quantiles(resid),
            "episode_up_spread_deg": quantiles(spread),
            "mean_up_in_world": mean_up.round(3).tolist(),
            "base_axis_dot_up": axis_up,
            "ups": {k: v.round(4).tolist() for k, v in ups.items()}}


def _nearest_rotation(m):
    u, _, vt = np.linalg.svd(np.asarray(m, dtype=float))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def dual_frame_check(session: layout.Session, gravity: Dict[str, dict]) -> dict:
    """Do the two hands of a dual session share a world? Same-episode start offsets and up vectors."""
    from scipy.spatial.transform import Rotation

    if session.hands != ["left", "right"]:
        return {}
    starts, ang, up_angle = [], [], []
    for e in session.episodes():
        rows = session.rows(e)
        pl, pr = session.pose("left", rows), session.pose("right", rows)
        starts.append(float(np.linalg.norm(pl[0, :3] - pr[0, :3])))
        ang.append(float(np.degrees((Rotation.from_quat(pl[0, 3:]).inv() * Rotation.from_quat(pr[0, 3:])).magnitude())))
        ul, ur = gravity["left"].get("ups", {}).get(int(e)), gravity["right"].get("ups", {}).get(int(e))
        if ul is not None and ur is not None:
            up_angle.append(float(np.degrees(np.arccos(np.clip(np.dot(ul, ur), -1, 1)))))
    d = np.linalg.norm(session.pose("left")[:, :3] - session.pose("right")[:, :3], axis=1)
    return {"first_frame_left_right_distance_m": quantiles(starts),
            "first_frame_left_right_angle_deg": quantiles(ang),
            "same_episode_up_angle_deg": quantiles(up_angle),
            "left_right_distance_all_frames_m": quantiles(d)}


def first_frame_spread(session: layout.Session, side: str) -> dict:
    from scipy.spatial.transform import Rotation

    first = np.stack([session.pose(side, session.rows(e))[0] for e in session.episodes()])
    r = Rotation.from_quat(first[:, 3:])
    mean = r.mean()
    origin_in_base = r.inv().apply(-first[:, :3])  # the world origin seen from base_link at frame 0
    forward = r.apply([0.0, 0.0, 1.0])
    yaw = np.degrees(np.arctan2(forward[:, 1], forward[:, 0]))
    return {"position_norm_m": quantiles(np.linalg.norm(first[:, :3], axis=1)),
            "origin_in_base_median": np.median(origin_in_base, axis=0).round(4).tolist(),
            "start_heading_yaw_deg": quantiles(yaw),
            "orientation_from_mean_deg": quantiles(np.degrees((mean.inv() * r).magnitude())),
            "position_min": first[:, :3].min(axis=0).round(3).tolist(),
            "position_max": first[:, :3].max(axis=0).round(3).tolist()}


# --- (b) motion envelopes ----------------------------------------------------------------------------------

def episode_motion(pose: np.ndarray, angle: np.ndarray, fps: float = layout.FPS, smooth: int = 0) -> dict:
    """Per-frame linear / angular speed and acceleration, gripper-angle rate, from one episode's poses.

    smooth > 0 applies a Savitzky-Golay filter (window `smooth`, order 2) before differencing.
    """
    from scipy.signal import savgol_filter
    from scipy.spatial.transform import Rotation

    p = pose[:, :3]
    q = pose[:, 3:]
    g = np.asarray(angle, dtype=float)
    if smooth and len(p) > smooth:
        p = savgol_filter(p, smooth, 2, axis=0)
        g = savgol_filter(g, smooth, 2)
    dt = 1.0 / fps
    v = np.diff(p, axis=0) / dt
    r = Rotation.from_quat(q)
    w = (r[:-1].inv() * r[1:]).as_rotvec() / dt  # body-frame angular velocity
    if smooth and len(w) > smooth:
        w = savgol_filter(w, smooth, 2, axis=0)
    out = {"speed": np.linalg.norm(v, axis=1), "angular_speed": np.linalg.norm(w, axis=1),
           "accel": np.linalg.norm(np.diff(v, axis=0) / dt, axis=1),
           "angular_accel": np.linalg.norm(np.diff(w, axis=0) / dt, axis=1),
           "grip_rate": np.abs(np.diff(g)) / dt}
    return out


def session_envelopes(session: layout.Session, smooth: int) -> Dict[str, Dict[str, np.ndarray]]:
    out = {}
    for side in session.hands:
        acc: Dict[str, List[np.ndarray]] = {}
        for e in session.episodes():
            rows = session.rows(e)
            if len(rows) < max(5, smooth + 2):
                continue
            m = episode_motion(session.pose(side, rows), session.state[rows, session.layout.gripper[side]], smooth=smooth)
            for k, v in m.items():
                acc.setdefault(k, []).append(v)
        out[side] = {k: np.concatenate(v) for k, v in acc.items()}
    return out


# --- (d) start poses ---------------------------------------------------------------------------------------

def start_poses(session: layout.Session, side: str, gravity: dict, tip=(0.0, 0.0, 0.11)) -> dict:
    """Start pose relative to the lowest fingertip height of its episode, with the gravity 'up' estimate.

    Without the board frames (not published) the table is approximated by the lowest fingertip point reached in
    the episode; the start height is the base_link height above that, the pitch is the angle of base_link +z
    (forward) below horizontal, the roll is the angle of base_link +x (up) from the vertical plane.
    """
    from scipy.spatial.transform import Rotation

    ups = gravity.get("ups", {})
    heights, tips_below, pitch, roll, travel = [], [], [], [], []
    for e in session.episodes():
        up = ups.get(int(e))
        if up is None:
            continue
        up = np.asarray(up)
        pose = session.pose(side, session.rows(e))
        r = Rotation.from_quat(pose[:, 3:])
        tip_w = pose[:, :3] + r.apply(np.asarray(tip))
        floor = float((tip_w @ up).min())
        heights.append(float(pose[0, :3] @ up - floor))
        tips_below.append(float(tip_w[0] @ up - floor))
        fwd, upax = r[0].apply([0, 0, 1.0]), r[0].apply([1.0, 0, 0])
        pitch.append(float(np.degrees(np.arcsin(np.clip(-fwd @ up, -1, 1)))))
        roll.append(float(np.degrees(np.arcsin(np.clip(np.cross(fwd, up) @ upax / max(np.linalg.norm(np.cross(fwd, up)), 1e-9), -1, 1)))))
        travel.append(float(np.ptp(pose[:, :3] @ up)))
    return {"episodes": len(heights),
            "base_height_above_lowest_tip_m": quantiles(heights),
            "start_tip_height_above_lowest_tip_m": quantiles(tips_below),
            "start_pitch_down_deg": quantiles(pitch),
            "start_roll_deg": quantiles(roll),
            "episode_vertical_travel_m": quantiles(travel)}


# --- drivers -----------------------------------------------------------------------------------------------

def analyse_session(root: Path, smooth: int = 7) -> dict:
    session = layout.load_session(root)
    out = {"session": "/".join(root.parts[-2:]), "frames": int(len(session.state)),
           "episodes": int(len(session.episodes())), "layout": check_layout(session),
           "calibration": calibration_summary(session), "intrinsics": camera_intrinsics(session)}
    gravity = {side: fit_gravity(session, side) for side in session.hands}
    out["gravity"] = {side: {k: v for k, v in g.items() if k != "ups"} for side, g in gravity.items()}
    out["first_frame"] = {side: first_frame_spread(session, side) for side in session.hands}
    out["dual"] = dual_frame_check(session, gravity)
    out["start"] = {side: start_poses(session, side, gravity[side]) for side in session.hands}
    out["gripper_angle"] = {side: quantiles(session.state[:, session.layout.gripper[side]]) |
                            {"min": float(session.state[:, session.layout.gripper[side]].min()),
                             "p1": float(np.quantile(session.state[:, session.layout.gripper[side]], 0.01))}
                            for side in session.hands}
    raw = session_envelopes(session, smooth=0)
    smoothed = session_envelopes(session, smooth=smooth)
    out["envelope_raw"] = {s: {k: quantiles(v) for k, v in d.items()} for s, d in raw.items()}
    out["envelope_smoothed"] = {s: {k: quantiles(v) for k, v in d.items()} for s, d in smoothed.items()}
    out["_pool"] = {"raw": raw, "smoothed": smoothed}
    return out


def run_data(base: Path, out_path: Path, smooth: int) -> dict:
    sessions = [p for p in layout.find_sessions(base) if any((p / "data").glob("chunk-*/file-*.parquet"))]
    results, pool = [], {"raw": {}, "smoothed": {}}
    for root in sessions:
        r = analyse_session(root, smooth=smooth)
        session_pool = r.pop("_pool")
        for kind in ("raw", "smoothed"):
            for side, d in session_pool[kind].items():
                for k, v in d.items():
                    pool[kind].setdefault(side, {}).setdefault(k, []).append(v)
        results.append(r)
        print(f"[{len(results)}] {r['session']}: {r['frames']} frames, hands {r['layout']['hands_with_pose']}")
    pooled = {kind: {side: {k: quantiles(np.concatenate(v)) for k, v in d.items()} for side, d in sides.items()}
              for kind, sides in pool.items()}
    report = {"base": base.name, "sessions": results, "pooled_envelopes": pooled, "smooth_window": smooth,
              "intrinsics_by_device": intrinsics_by_device(base)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def intrinsics_by_device(base: Path) -> dict:
    """device id -> the intrinsics its sessions publish, from every info.json + episodes_metadata.json pair."""
    out: Dict[str, dict] = {}
    for root in layout.find_sessions(base):
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
        meta_path = root / "episodes_metadata.json"
        if not meta_path.is_file():
            continue
        meta = next(iter(json.loads(meta_path.read_text(encoding="utf-8")).values()), {})
        for key, feat in info["features"].items():
            if not key.startswith("observation.images.") or "tactile" in key:
                continue
            cam = key.split(".")[-1]
            side = "left" if "left" in cam else "right"
            dev = meta.get("device_id") or meta.get(f"{side}_device_id")
            cal = meta.get("calibration", {})
            info_c = cal.get("calibration_info") or cal.get(f"{side}_calibration_info") or {}
            for res, k in feat.get("intrinsics", {}).items():
                entry = {"resolution": res, "fx": round(k["fx"], 3), "fy": round(k["fy"], 3),
                         "cx": round(k["ppx"], 2), "cy": round(k["ppy"], 2),
                         "calibration_status": info_c.get("calibration_status"),
                         "calibration_date": info_c.get("calibration_date")}
                keyed = out.setdefault(str(dev), {})
                sig = json.dumps(entry, sort_keys=True)
                keyed[sig] = keyed.get(sig, 0) + 1
    return {dev: [dict(json.loads(sig), sessions=n) for sig, n in sigs.items()] for dev, sigs in sorted(out.items())}


def run_cad(spec: dict, vendor_root) -> dict:
    """The spec's CAD numbers re-measured: URDF agreement, the pad-gap table (``jaw.map`` is its ``tcp_gap``),
    grasp points, mesh sizes and the merged links' mass properties."""
    model = kinematics.VendorModel(spec, vendor_root)
    q_hi = float(spec["jaw"]["joints"]["left"]["limit"][1])
    table = []
    for q in np.round(np.linspace(0.0, q_hi, 9), 6).tolist():
        g = model.pad_gaps(q)
        table.append([round(q, 6), round(g["min_gap"], 5), round(g["tcp_gap"], 5), round(g["tip_gap"], 5)])
    vendor = spec["extras"]["cad"]["vendor"]
    camera = kinematics.transform(model.joints()[vendor["camera"]]["xyz"],
                                  kinematics.rpy_matrix(spec["extras"]["cad"]["camera_link_rpy"]))
    merged = {spec["base_link"]: [("base_link", np.eye(4)), (vendor["camera"], camera)]}
    for side in kinematics.SIDES:
        pad = model.joints()[vendor[f"{side}_pad"]]["xyz"]
        merged[spec["jaw"]["joints"][side]["child"]] = [(vendor[f"{side}_joint"], np.eye(4)),
                                                         (vendor[f"{side}_pad"], kinematics.transform(pad, np.eye(3)))]
    inertials = {}
    for link, parts in merged.items():
        m, c, t = model.merged_inertial(parts)
        inertials[link] = {"mass_kg": round(m, 6), "com": c.round(6).tolist(),
                           "inertia": [float("%.4g" % t[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                                                           (1, 2))]}
    optical = kinematics.optical_from_camera_link(spec)
    return {"spec_vs_urdf_mismatches": model.spec_mismatches(),
            "gap_table": table,
            "spec_gap_table_max_diff_m": float(np.max(np.abs(np.asarray(table) - kinematics.gap_table(spec)[1]))),
            "mesh_sizes": model.mesh_sizes(),
            "links": inertials,
            "grasp_point_at_contact": model.grasp_point(q_hi).round(5).tolist(),
            "optical_quat_xyzw": kinematics.matrix_to_quat_xyzw(optical[:3, :3]).round(6).tolist(),
            "optical_axis_in_base": optical[:3, 2].round(4).tolist()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cad", help="measure the spec's CAD numbers from the vendor URDF/meshes")
    c.add_argument("--vendor-root", default=None, help=f"TacClaw-Infinity checkout (default ${kinematics.VENDOR_ENV})")
    c.add_argument("--spec", default=str(kinematics.SPEC_PATH))
    d = sub.add_parser("data", help="convention checks, envelopes and start poses over downloaded sessions")
    d.add_argument("--base", required=True, help="directory holding <backup>/<session>/meta/info.json")
    d.add_argument("--out", default="tmp/handheld/daimon/data_report.json")
    d.add_argument("--smooth", type=int, default=7, help="Savitzky-Golay window for the smoothed envelope")
    args = parser.parse_args(argv)
    if args.cmd == "cad":
        print(json.dumps(run_cad(kinematics.load_spec(args.spec), args.vendor_root), indent=1))
    else:
        report = run_data(Path(args.base), Path(args.out), args.smooth)
        print(json.dumps(report["pooled_envelopes"], indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
