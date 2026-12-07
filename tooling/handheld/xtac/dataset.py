"""Read one TacVerse task directory (LeRobot v3.0): the low-dimensional columns and the metadata.

Only ``observation.state``, ``action``, the indices, the timestamp and the tracker confidence are
read from the data shards (the shards also carry ~1400 tactile floats per sensor per frame, which
these tools never touch). The metadata files are summarised by :func:`metadata`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COLUMNS = ("observation.state", "action", "episode_index", "frame_index", "timestamp", "observation.tracker_confidence")


def task_dirs(root, names=None):
    "Task directories (those holding ``meta/info.json``) under ``root``, sorted; ``names`` filters by suffix."
    root = Path(root)
    found = sorted(p.parent.parent for p in root.glob("**/meta/info.json"))
    if names:
        found = [p for p in found if any(p.name.endswith(n) for n in names)]
    return found


def load_columns(task):
    "``{column: array}`` over every data shard of ``task``, in file order."
    import pyarrow.parquet as pq

    shards = sorted(Path(task, "data").glob("chunk-*/file-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"{task}: no data/chunk-*/file-*.parquet")
    parts = {c: [] for c in COLUMNS}
    for shard in shards:
        present = set(pq.read_schema(shard).names)
        table = pq.read_table(shard, columns=[c for c in COLUMNS if c in present])
        for c in COLUMNS:
            if c in present:
                col = table.column(c).to_numpy(zero_copy_only=False)
                parts[c].append(np.stack(col) if col.dtype == object else col)
    return {c: np.concatenate(v) for c, v in parts.items() if v}


def _json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _extrinsic_records(extrinsics):
    "Per-episode records of ``taccap_extrinsics.json``: version 3 lists them inline, version 4 by profile name."
    if extrinsics is None:
        return []
    profiles = extrinsics.get("profiles", {})
    out = []
    for e in extrinsics.get("episodes", []):
        out.append({**profiles.get(e.get("profile"), {}), **e})
    return out


def metadata(task):
    """The facts these tools use from ``meta/``: info, calibration and provenance, per task."""
    meta = Path(task, "meta")
    info = _json(meta / "info.json")
    extrinsics = _json(meta / "taccap_extrinsics.json")
    devices = _json(meta / "xumi_collection_devices.json")
    records = _extrinsic_records(extrinsics)
    state = info["features"]["observation.state"]
    out = {"task": Path(task).name, "fps": info["fps"], "total_episodes": info["total_episodes"],
           "total_frames": info["total_frames"], "state_names": state["names"], "state_dim": state["shape"][0],
           "action_names": info["features"]["action"]["names"], "robot_type": info.get("robot_type"),
           "tcp_frame_convention": info.get("tcp_frame_convention"),
           "tracker_mount_revision": info.get("tracker_mount_revision"),
           "wrist_video": {k: v.get("info") for k, v in info["features"].items() if k.endswith("_wrist")},
           "extrinsics_version": extrinsics.get("version") if extrinsics else None,
           "gripper_open_rad": sorted({json.dumps(r.get("gripper_open_rad"), sort_keys=True) for r in records}),
           "tracker_to_ee": sorted({json.dumps(r.get("tracker_to_ee"), sort_keys=True) for r in records}),
           "flags": sorted({json.dumps([r.get("legacy_extrinsics"), r.get("legacy_world_pose"), r.get("poses_are_ee")])
                            for r in records}),
           "warnings": sorted({w for r in records for w in r.get("warnings", [])}),
           "sessions_json": (meta / "sessions.json").exists(), "hardware_json": _json(meta / "hardware.json")}
    if devices:
        out["devices_version"] = devices.get("version")
        out["legacy_episodes"] = devices.get("legacy_episodes")
        out["world_frame"] = sorted({e.get("world_frame") for e in devices.get("exports", {}).values()})
        out["initial_pose_bounds"] = devices.get("initial_pose_bounds")
        dev = list(devices.get("devices", {}).values()) + [e.get("devices") for e in devices.get("episodes", [])
                                                           if isinstance(e.get("devices"), dict)]
        out["wrist_camera_serials"] = sorted({c["serial_number"] for d in dev for c in d.get("cameras", [])
                                              if c.get("role") == "fisheye"})
        out["gripper_serials"] = sorted({g["serial_number"] for d in dev for g in d.get("grippers", {}).values()})
        # Every device record is searched for a calibration of the wrist (fisheye) camera; only the
        # headset (PICO) cameras carry intrinsics in the sample.
        out["wrist_intrinsics_present"] = any("intrinsic" in json.dumps(c).lower() for d in dev
                                              for c in d.get("cameras", []))
    return out
