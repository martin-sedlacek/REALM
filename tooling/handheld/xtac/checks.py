"""Checks of the TacVerse conventions, motion envelopes and start poses, on plain arrays.

Every function takes the columns of one LeRobot task (``observation.state``, ``action``,
``episode_index``, ``frame_index``, ``timestamp``, optionally ``observation.tracker_confidence``)
as numpy arrays and returns JSON-ready dicts, so the tests run them on small synthetic fixtures and
``analyze.py`` on the downloaded sample.

State layout (card section 5.2): per hand ``[x, y, z, r1..r6, gripper.pos]``, left at 0..9, right at
10..19; the head-view subset appends ``[x, y, z, r1..r6]`` of the headset at 20..28.
"""
from __future__ import annotations

import numpy as np

from tooling.handheld.xtac.geometry import axis_rotation, log_so3, rot6d_residuals, rot6d_to_matrix

HANDS = {"left": 0, "right": 10}
HEAD = 20
STATE_NAMES = [f"{side}_{name}" for side in ("left", "right") for name in
               ("tcp.x", "tcp.y", "tcp.z", "tcp.r1", "tcp.r2", "tcp.r3", "tcp.r4", "tcp.r5", "tcp.r6", "gripper.pos")]
HEAD_NAMES = ["head.x", "head.y", "head.z", "head.r1", "head.r2", "head.r3", "head.r4", "head.r5", "head.r6"]
PERCENTILES = (50, 90, 95, 99, 99.9)


def hand_position(state, side):
    return np.asarray(state[:, HANDS[side]:HANDS[side] + 3], dtype=np.float64)


def hand_rotation(state, side):
    return rot6d_to_matrix(state[:, HANDS[side] + 3:HANDS[side] + 9])


def hand_opening(state, side):
    return np.asarray(state[:, HANDS[side] + 9], dtype=np.float64)


def has_head(state):
    return state.shape[1] >= HEAD + 9


def episodes(episode_index, frame_index=None):
    "``{episode: row indices}``, each sorted by ``frame_index`` when given."
    out = {}
    for ep in np.unique(episode_index):
        rows = np.flatnonzero(episode_index == ep)
        if frame_index is not None:
            rows = rows[np.argsort(frame_index[rows], kind="stable")]
        out[int(ep)] = rows
    return out


def _stats(values, percentiles=PERCENTILES):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    out = {"n": int(values.size), "min": float(values.min()), "mean": float(values.mean())}
    for p in percentiles:
        out[f"p{p:g}"] = float(np.percentile(values, p))
    out["max"] = float(values.max())
    return out


def check_names(names, head):
    "The feature names of ``observation.state`` against the card's layout."
    expected = STATE_NAMES + (HEAD_NAMES if head else [])
    return {"ok": list(names) == expected, "expected_dim": len(expected), "dim": len(names),
            "mismatches": [(i, a, b) for i, (a, b) in enumerate(zip(names, expected)) if a != b]}


def check_rot6d(state, tol=1e-5):
    "Max deviation from unit, orthogonal columns per hand (and head), against ``tol``."
    out = {}
    parts = dict(HANDS)
    if has_head(state):
        parts["head"] = HEAD
    for name, start in parts.items():
        n1, n2, dot = rot6d_residuals(state[:, start + 3:start + 9])
        det = np.linalg.det(rot6d_to_matrix(state[:, start + 3:start + 9]))
        out[name] = {"max_norm_c1": float(n1.max()), "max_norm_c2": float(n2.max()),
                     "max_dot": float(dot.max()), "min_det": float(det.min()), "max_det": float(det.max()),
                     "ok": bool(max(n1.max(), n2.max(), dot.max()) <= tol)}
    out["tol"] = tol
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    return out


def check_action_shift(state, action, episode_index, frame_index):
    """``action[t] == state[t+1]`` within an episode (``exact``), and whether the last action holds the final
    state as the card says (``last_holds_final_state``) or is one more sample beyond it."""
    within, last, last_step, worst = 0.0, 0.0, 0.0, None
    for ep, rows in episodes(episode_index, frame_index).items():
        if len(rows) > 1:
            diff = np.abs(action[rows[:-1]].astype(np.float64) - state[rows[1:]].astype(np.float64))
            if diff.max() > within:
                within = float(diff.max())
                t, j = np.unravel_index(np.argmax(diff), diff.shape)
                worst = {"episode": ep, "frame": int(frame_index[rows[t]]), "dim": int(j)}
        last = max(last, float(np.abs(action[rows[-1]].astype(np.float64) - state[rows[-1]]).max()))
        if len(rows) > 1:   # the size of an ordinary step, to compare a non-held last action with
            last_step = max(last_step, float(np.abs(state[rows[-1]].astype(np.float64) - state[rows[-2]]).max()))
    return {"max_abs_within_episode": within, "max_abs_last_frame": last, "worst": worst,
            "exact": within == 0.0, "last_holds_final_state": last == 0.0,
            "max_abs_last_step": last_step}


def check_timing(timestamp, episode_index, frame_index, fps):
    "Frame indices 0..n-1 without gaps; timestamps at ``1/fps`` from 0 within each episode."
    worst_dt, worst_t0, gaps, lengths = 0.0, 0.0, 0, []
    for _, rows in episodes(episode_index, frame_index).items():
        frames = frame_index[rows]
        gaps += int(np.sum(np.diff(frames) != 1)) + int(frames[0] != 0)
        ts = timestamp[rows].astype(np.float64)
        worst_t0 = max(worst_t0, abs(float(ts[0])))
        if len(ts) > 1:
            worst_dt = max(worst_dt, float(np.abs(np.diff(ts) - 1.0 / fps).max()))
        lengths.append(len(rows))
    return {"fps": fps, "frame_gaps": gaps, "max_abs_dt_error_s": worst_dt, "max_abs_first_timestamp_s": worst_t0,
            "episode_frames": _stats(lengths, (50,)), "ok": gaps == 0 and worst_dt < 1e-4}


def check_gripper(state):
    "Range of ``gripper.pos`` per hand: inside [0, 1], how often at the ends, percentiles."
    out = {}
    for side in HANDS:
        g = hand_opening(state, side)
        out[side] = {**_stats(g, (1, 5, 50, 95, 99)), "below_0": int(np.sum(g < 0)), "above_1": int(np.sum(g > 1)),
                     "at_0": int(np.sum(g == 0)), "at_1": int(np.sum(g == 1)), "ok": bool(g.min() >= 0 and g.max() <= 1)}
    return out


def check_axes(state, episode_index=None, frame_index=None):
    """Statistics that tell the TCP axis conventions apart (card section 5.4).

    * ``z_up``: world-z component of each hand's TCP +Z. ``mirrored-v1`` in the standard grip (wrist
      camera up) gives right +Z up and left +Z down; ``same-axes-v0`` gives both up.
    * ``y_left``: world-y component of each TCP +Y (right: left, +; left: right, -).
    * ``x_forward``: world-x component of the tool axis +X (both forward).
    * ``tool_axis_away_from_head`` (head-view subset): fraction of frames whose tool axis points away
      from the headset, under the card's column reading of ``r1..r6`` and under a row reading; the
      card's reading must win by a wide margin.
    * ``left_of_right``: fraction of frames with the left TCP at larger world y than the right.
    """
    out = {}
    for side in HANDS:
        rot = hand_rotation(state, side)
        out[side] = {"x_forward": _stats(rot[:, 0, 0], (5, 50, 95)), "y_left": _stats(rot[:, 1, 1], (5, 50, 95)),
                     "z_up": _stats(rot[:, 2, 2], (5, 50, 95)),
                     "frac_z_up": float(np.mean(rot[:, 2, 2] > 0)), "frac_y_left": float(np.mean(rot[:, 1, 1] > 0))}
        if has_head(state):
            away = hand_position(state, side) - state[:, HEAD:HEAD + 3].astype(np.float64)
            away /= np.linalg.norm(away, axis=1, keepdims=True)
            columns = np.einsum("ni,ni->n", rot[:, :, 0], away)     # +X = first column
            rows = np.einsum("ni,ni->n", rot[:, 0, :], away)        # +X if r1..r6 were rows
            out[side]["tool_axis_away_from_head"] = {"columns": float(np.mean(columns > 0)),
                                                     "rows": float(np.mean(rows > 0))}
    zl, zr = hand_rotation(state, "left")[:, :, 2], hand_rotation(state, "right")[:, :, 2]
    out["left_z_dot_right_z"] = _stats(np.einsum("ni,ni->n", zl, zr), (5, 50, 95))
    out["left_of_right"] = float(np.mean(hand_position(state, "left")[:, 1] > hand_position(state, "right")[:, 1]))
    # mirrored-v1 vs same-axes-v0 verdict from the standard grip: the right TCP Z up, the left down.
    out["mirrored_v1"] = bool(out["right"]["z_up"]["p50"] > 0.5 and out["left"]["z_up"]["p50"] < -0.5)
    out["same_axes_v0"] = bool(out["right"]["z_up"]["p50"] > 0.5 and out["left"]["z_up"]["p50"] > 0.5)
    return out


def to_same_axes(state):
    "``mirrored-v1`` -> ``same-axes-v0``: the card's rule, negate ``left_tcp.r4..r6`` (rotate the left 180 deg about X)."
    out = np.array(state, dtype=np.float64, copy=True)
    out[:, HANDS["left"] + 6:HANDS["left"] + 9] *= -1.0
    return out


def check_world_anchor(state, episode_index, frame_index):
    """Where the headset is at each episode's first frame (head-view subset only).

    The card says the world frame is set once per collection session; the newer exports'
    ``xumi_collection_devices.json`` say ``world_frame: head_yaw_at_episode_start``. Per-episode
    anchoring shows as the same head start position and heading in every episode.
    """
    if not has_head(state):
        return {"available": False}
    eps = episodes(episode_index, frame_index)
    first = np.array([rows[0] for rows in eps.values()])
    pos = state[first, HEAD:HEAD + 3].astype(np.float64)
    rot = rot6d_to_matrix(state[first, HEAD + 3:HEAD + 9])
    # heading: the yaw of whichever head axis lies most horizontal on average
    horiz = np.linalg.norm(rot[:, :2, :], axis=1).mean(axis=0)
    axis = int(np.argmax(horiz))
    yaw = np.degrees(np.arctan2(rot[:, 1, axis], rot[:, 0, axis]))
    return {"available": True, "episodes": len(first), "head_start_position_mean": pos.mean(axis=0).tolist(),
            "head_start_position_std": pos.std(axis=0).tolist(), "heading_axis": axis,
            "heading_deg_mean": float(yaw.mean()), "heading_deg_std": float(yaw.std()),
            "per_episode_anchor": bool(pos.std(axis=0).max() < 0.02 and yaw.std() < 2.0)}


def _velocities(position, rotation, ts):
    "Central-difference linear velocity and world-frame angular velocity, then their rates."
    dt = np.diff(ts)
    lin = np.diff(position, axis=0) / dt[:, None]
    rel = np.einsum("nij,nkj->nik", rotation[1:], rotation[:-1])     # R_{t+1} R_t^T: world-frame step
    ang = log_so3(rel) / dt[:, None]
    mid = 0.5 * (ts[1:] + ts[:-1])
    dmid = np.diff(mid)
    return lin, ang, np.diff(lin, axis=0) / dmid[:, None], np.diff(ang, axis=0) / dmid[:, None]


def _smooth(x, window):
    if window <= 1 or len(x) < window:
        return x
    from scipy.signal import savgol_filter
    return savgol_filter(x, window, 2, axis=0)


def envelopes(state, timestamp, episode_index, frame_index, confidence=None, smooth_window=9, min_confidence=1.0):
    """Linear/angular speed and acceleration of each TCP, and the opening rate, as percentiles and maxima.

    Finite differences on the 30 Hz samples (``raw``), and after a Savitzky-Golay filter (window
    ``smooth_window`` frames, order 2) on position, rotation vector increments and opening
    (``smoothed``): raw accelerations are dominated by tracker noise, the smoothed ones are what a
    controller has to follow. Steps touching a frame whose tracker confidence is below
    ``min_confidence`` are dropped when ``confidence`` is given.
    """
    out = {}
    eps = episodes(episode_index, frame_index)
    for side_index, side in enumerate(HANDS):
        acc = {k: {"raw": [], "smoothed": []} for k in ("lin_speed", "ang_speed", "lin_acc", "ang_acc", "open_rate")}
        dropped = 0
        for rows in eps.values():
            if len(rows) < 4:
                continue
            ts = timestamp[rows].astype(np.float64)
            pos = hand_position(state[rows], side)
            rot = hand_rotation(state[rows], side)
            u, _, vt = np.linalg.svd(rot)                          # nearest rotation before differencing
            rot = u @ vt
            opening = hand_opening(state[rows], side)
            good = np.ones(len(rows), dtype=bool)
            if confidence is not None:
                good = confidence[rows, side_index] >= min_confidence
            step_ok = good[1:] & good[:-1]
            acc_ok = step_ok[1:] & step_ok[:-1]
            dropped += int(np.sum(~step_ok))
            for mode in ("raw", "smoothed"):
                if mode == "raw":
                    p, r, g = pos, rot, opening
                else:
                    p, g = _smooth(pos, smooth_window), _smooth(opening, smooth_window)
                    # smooth the rotation through its per-step increments, then re-integrate
                    inc = log_so3(np.einsum("nij,nkj->nik", rot[1:], rot[:-1]))
                    inc = _smooth(inc, smooth_window)
                    r = [rot[0]]
                    for w in inc:
                        angle = np.linalg.norm(w)
                        r.append((axis_rotation(w, angle) if angle > 0 else np.eye(3)) @ r[-1])
                    r = np.stack(r)
                lin, ang, lin_a, ang_a = _velocities(p, r, ts)
                acc["lin_speed"][mode].append(np.linalg.norm(lin, axis=1)[step_ok])
                acc["ang_speed"][mode].append(np.linalg.norm(ang, axis=1)[step_ok])
                acc["lin_acc"][mode].append(np.linalg.norm(lin_a, axis=1)[acc_ok])
                acc["ang_acc"][mode].append(np.linalg.norm(ang_a, axis=1)[acc_ok])
                acc["open_rate"][mode].append(np.abs(np.diff(g) / np.diff(ts))[step_ok])
        out[side] = {k: {mode: _stats(np.concatenate(v[mode]) if v[mode] else []) for mode in v} for k, v in acc.items()}
        out[side]["dropped_low_confidence_steps"] = dropped
    out["units"] = {"lin_speed": "m/s", "ang_speed": "rad/s", "lin_acc": "m/s^2", "ang_acc": "rad/s^2",
                    "open_rate": "gripper.pos per s"}
    out["smooth_window_frames"] = smooth_window
    return out


def start_poses(state, episode_index, frame_index):
    """Per hand: TCP pose and opening at each episode's start, and the lowest TCP height per episode.

    Heights are world z (the card: gravity-aligned, Z up; the origin is where the world frame was
    anchored, at the headset, so tables sit at negative z). With the head-view subset they are also
    given relative to the headset at the episode start. The per-episode minimum TCP height is an
    upper bound on the table height wherever the fingertips touch the table.
    """
    eps = episodes(episode_index, frame_index)
    first = np.array([rows[0] for rows in eps.values()])
    out = {}
    for side in HANDS:
        pos = hand_position(state, side)
        rot = hand_rotation(state, side)
        tool = rot[first][:, :, 0]
        pitch_down = np.degrees(np.arcsin(np.clip(-tool[:, 2], -1, 1)))   # tool axis below horizontal
        mins = np.array([pos[rows, 2].min() for rows in eps.values()])
        entry = {"start_xyz_mean": pos[first].mean(axis=0).tolist(), "start_xyz_std": pos[first].std(axis=0).tolist(),
                 "start_xyz_min": pos[first].min(axis=0).tolist(), "start_xyz_max": pos[first].max(axis=0).tolist(),
                 "start_tool_pitch_down_deg": _stats(pitch_down, (50,)),
                 "start_opening": _stats(hand_opening(state, side)[first], (50,)),
                 "episode_min_z": _stats(mins, (5, 50, 95))}
        if has_head(state):
            head = state[first, HEAD:HEAD + 3].astype(np.float64)
            entry["start_minus_head_mean"] = (pos[first] - head).mean(axis=0).tolist()
            entry["start_minus_head_std"] = (pos[first] - head).std(axis=0).tolist()
            hmins = np.array([pos[rows, 2].min() - state[rows[0], HEAD + 2] for rows in eps.values()])
            entry["episode_min_z_below_head"] = _stats(hmins, (5, 50, 95))
        out[side] = entry
    return out
