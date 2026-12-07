"""Recorded handheld trajectories for the replay hook: load, resample to the control rate, convert to the pair's
canonical actions through the policy wire (``realm.inference.handheld_client.HandheldWire``), and score tracking.

A trajectory file is an ``.npz`` with ``t`` (T,) [s] and per side ``<side>_pose`` (T, 7) (the dataset's TCP pose,
``[x, y, z]`` then the quaternion in the spec's ``dataset.quat_order``) and ``<side>_opening`` (T,) (the dataset's
opening [m]): exactly what a policy would answer, so a replay drives the controller as a policy would. Host-only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SIDES = ("left", "right")


def load(path) -> dict:
    "A trajectory ``.npz`` -> {t, <side>_pose, <side>_opening} (float arrays, checked)."
    data = dict(np.load(Path(path)))
    keys = ["t", *(f"{s}_{k}" for s in SIDES for k in ("pose", "opening"))]
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"{path}: a handheld trajectory needs {keys}; missing {missing}")
    out = {k: np.asarray(data[k], float) for k in keys}
    if (np.diff(out["t"]) <= 0).any():
        raise ValueError(f"{path}: t must increase")
    for side in SIDES:
        if out[f"{side}_pose"].shape != (len(out["t"]), 7) or out[f"{side}_opening"].shape != (len(out["t"]),):
            raise ValueError(f"{path}: {side} pose (T, 7) and opening (T,) for T = {len(out['t'])}")
    return out


def resample(trajectory: dict, rate_hz: float, quat_order: str = "xyzw") -> dict:
    "The trajectory at ``rate_hz`` from its first to its last time: positions and openings linear, rotations slerped."
    t = trajectory["t"]
    times = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate_hz)
    out = {"t": times}
    for side in SIDES:
        pose = trajectory[f"{side}_pose"]
        quat = pose[:, 3:7] if quat_order == "xyzw" else pose[:, [4, 5, 6, 3]]
        rotation = Slerp(t, Rotation.from_quat(quat))(times).as_quat()
        rotation = rotation if quat_order == "xyzw" else rotation[:, [3, 0, 1, 2]]
        position = np.stack([np.interp(times, t, pose[:, k]) for k in range(3)], axis=1)
        out[f"{side}_pose"] = np.concatenate([position, rotation], axis=1)
        out[f"{side}_opening"] = np.interp(times, t, trajectory[f"{side}_opening"])
    return out


def wire_rows(trajectory: dict) -> np.ndarray:
    "(T, 16) policy wire rows: per side the pose (7) and the opening."
    return np.concatenate([np.c_[trajectory[f"{s}_pose"], trajectory[f"{s}_opening"]] for s in SIDES], axis=1)


def canonical_actions(robot, trajectory: dict, state) -> np.ndarray:
    "(T, 14) canonical actions of a trajectory at the control rate, continuous with the canonical ``state``."
    from realm.inference.handheld_client import HandheldWire

    return HandheldWire(robot).actions(wire_rows(trajectory), state)


def start_state(robot, trajectory: dict) -> np.ndarray:
    "The canonical vector of the trajectory's first sample (a replay starts there, not at the spec's start)."
    first = {k: v[:1] for k, v in trajectory.items()}
    return canonical_actions(robot, first, robot.start_canonical())[0]


def tracking(commanded, measured) -> dict:
    """Position [m] and rotation [deg] errors between (T, 4, 4) commanded and measured TCP poses: mean, p95, max."""
    commanded, measured = np.asarray(commanded, float), np.asarray(measured, float)
    position = np.linalg.norm(commanded[:, :3, 3] - measured[:, :3, 3], axis=1)
    relative = np.einsum("tji,tjk->tik", commanded[:, :3, :3], measured[:, :3, :3])
    angle = np.degrees(Rotation.from_matrix(relative).magnitude())
    summary = {}
    for name, values in (("position_m", position), ("rotation_deg", angle)):
        summary[name] = dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)), max=float(values.max()))
    return summary


# --- jump filter --------------------------------------------------------------------------------------------------

#: Above this TCP speed [m/s] a recorded sample is a tracking jump, not motion (handheld p99.9 is below 1 m/s).
JUMP_SPEED = 2.0


def jump_filter(times, poses, max_speed=JUMP_SPEED) -> tuple:
    """((n, 4, 4) poses with every jump repaired, (n,) bool kept): a sample is dropped when reaching it from the last
    kept one needs more than ``max_speed``; dropped positions are interpolated linearly between the kept neighbours
    (held at the ends) and their rotations taken from the nearer kept sample. A jump and its return are both
    dropped: the test is always against the last kept sample, never the previous raw one."""
    times, poses = np.asarray(times, float), np.array(poses, float)
    kept = np.zeros(len(times), bool)
    kept[0] = True
    last = 0
    for i in range(1, len(times)):
        step = np.linalg.norm(poses[i, :3, 3] - poses[last, :3, 3])
        if step <= max_speed * (times[i] - times[last]):
            kept[i], last = True, i
    good = np.flatnonzero(kept)
    for k in range(3):
        poses[:, k, 3] = np.interp(times, times[good], poses[good, k, 3])
    for i in np.flatnonzero(~kept):
        nearest = good[np.argmin(np.abs(times[good] - times[i]))]
        poses[i, :3, :3] = poses[nearest, :3, :3]
    return poses, kept


# --- placement replays (the device lanes' exports) ----------------------------------------------------------------

def load_placement(path) -> dict:
    """A placement replay ``.npz`` (``tooling.handheld.xtac.export_replay``'s, or any with these keys): ``t``;
    per side ``<side>_T_in_world`` (n, 4, 4: the REALM TCP in the side's recorded world) and ``<side>_finger_angle``
    (n,: the driven finger's joint value) or ``<side>_opening`` (n,: the pad separation [m]); optional
    ``<side>_video_time``. A ``.json`` header next to it is read as ``meta``."""
    import json

    path = Path(path)
    data = {k: np.asarray(v) for k, v in np.load(path).items()}
    for side in SIDES:
        if f"{side}_T_in_world" not in data or not ({f"{side}_finger_angle", f"{side}_opening"} & set(data)):
            raise ValueError(f"{path}: a placement replay needs {side}_T_in_world and {side}_finger_angle or "
                             f"{side}_opening")
    header = path.with_suffix(".json")
    data["meta"] = json.loads(header.read_text()) if header.is_file() else {}
    return data


def _heading(pose):
    "The horizontal heading [rad] of a TCP's approach axis (+z)."
    return np.arctan2(pose[1, 2], pose[0, 2])


def _turn(yaw):
    out = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    out[:2, :2] = [[c, -s], [s, c]]
    return out


def placements(robot, replay, mode: str, table_top_z=None) -> dict:
    """{side: 4x4} taking each side's recorded world into the torso frame, gravity kept (worlds are +z up):

    - ``shared`` (one world for both hands, XTac): one offset; x, y put the mean frame-0 TCP of the two hands at the
      mean of the spec's start positions, z puts the episode's lowest TCP on the table top;
    - ``per_hand`` (each hand its own frame-0 world, Daimon): each world turned about +z so the hand's frame-0
      heading (its TCP +z, horizontally) is the spec start's, its frame-0 TCP at its spec start x, y, and dropped
      along gravity until its own lowest TCP rests on the table top.

    ``table_top_z``: in the torso frame (default the robot's table)."""
    top = robot.table_z_in_torso() if table_top_z is None else float(table_top_z)
    tcps = {s: np.asarray(replay[f"{s}_T_in_world"], float) for s in robot.sides}
    starts = {s: robot.start_pose(s) for s in robot.sides}
    if mode == "shared":
        first = np.mean([tcps[s][0, :3, 3] for s in robot.sides], axis=0)
        target = np.mean([starts[s][:3, 3] for s in robot.sides], axis=0)
        lowest = min(float(tcps[s][:, 2, 3].min()) for s in robot.sides)
        offset = np.eye(4)
        offset[:3, 3] = [target[0] - first[0], target[1] - first[1], top - lowest]
        return {s: offset for s in robot.sides}
    if mode != "per_hand":
        raise ValueError(f"placement mode shared or per_hand, got {mode!r}")
    out = {}
    for s in robot.sides:
        turn = _turn(_heading(starts[s]) - _heading(tcps[s][0]))
        turned = np.einsum("ij,njk->nik", turn, tcps[s])
        offset = np.eye(4)
        offset[:2, 3] = starts[s][:2, 3] - turned[0, :2, 3]
        offset[2, 3] = top - float(turned[:, 2, 3].min())
        out[s] = offset @ turn
    return out


def placement_actions(robot, replay, mode: str, table_top_z=None, max_speed=JUMP_SPEED) -> tuple:
    """((n, 14) canonical actions, {side: (n,) kept by the jump filter}, {side: (n, 4, 4) placed TCP targets}) of a
    placement replay. The jaw: the driven finger's joint value through the map (the finger ``dataset.opening_angle``
    names, else the right one), commanded ``squeeze_offset_m`` wider so the free jaw sits at the recorded opening."""
    from realm.robots.handheld.frames import tcp_joints

    worlds = placements(robot, replay, mode, table_top_z)
    rows = robot.spec.jaw.map
    angle = robot.spec.dataset.opening_angle.get("left")
    finger = angle.finger if angle is not None else "right"
    column = np.asarray(rows, float)[:, 1 if finger == "left" else 2]
    order = np.argsort(column)
    n = len(replay[f"{robot.sides[0]}_T_in_world"])
    actions, kept, targets = np.zeros((n, robot.action_dim)), {}, {}
    reference = robot.start_canonical()
    for k, side in enumerate(robot.sides):
        poses, kept[side] = jump_filter(replay["t"], replay[f"{side}_T_in_world"], max_speed)
        targets[side] = np.einsum("ij,njk->nik", worlds[side], poses)
        if f"{side}_finger_angle" in replay:
            opening = np.interp(np.asarray(replay[f"{side}_finger_angle"], float), column[order],
                                np.asarray(rows, float)[order, 0])
        else:
            opening = np.asarray(replay[f"{side}_opening"], float)
        q = reference[7 * k:7 * k + 6]
        for t in range(n):
            q = actions[t, 7 * k:7 * k + 6] = tcp_joints(targets[side][t], q)
        actions[:, 7 * k + 6] = np.clip(robot.jaw.fraction(opening + robot.spec.jaw.squeeze_offset_m), 0.0, 1.0)
    return actions, kept, targets
