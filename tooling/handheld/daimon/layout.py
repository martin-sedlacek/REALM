"""The Daimon-Infinity DM-DataClaw LeRobot v3 layout: state indices, the 9930 placeholder, session loading.

The dataset card (huggingface.co/datasets/daimonrobotics/Daimon-Infinity, README_en.md, "Observation.state
Dimension Details") numbers the 114 state dimensions from 1. Every session's meta/info.json names them, and
the names are the authority here: indices are resolved by name and checked against the card's table, so a
reordered release fails loudly instead of silently reading the wrong column.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PLACEHOLDER = 9930.0  # dataset card, "Placeholder Values": invalid / inactive dimension
STATE_DIM = 114
ACTION_DIM = 111
FPS = 30.0
ROBOT_TYPES = ("dual_ugripper", "ugripper_left", "ugripper_right")

# The card's table, 1-based inclusive ranges (README_en.md, "Observation.state Dimension Details (114-D)").
CARD_STATE_RANGES_1BASED = {
    "left_pose": (1, 7), "right_pose": (8, 14), "head_pose": (15, 21),
    "gripper": (64, 64), "gripper_left": (65, 65), "gripper_right": (66, 66),
    "left_imu": (103, 108), "right_imu": (109, 114),
}
POSE_FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw")
IMU_FIELDS = ("Acc_X", "Acc_Y", "Acc_Z", "Gyro_X", "Gyro_Y", "Gyro_Z")
# The card's 114 names in order (identical to every sampled session's info.json, README "Verification").
CARD_STATE_NAMES = tuple(
    [f"{p}_{f}" for p in ("left", "right", "head", "left_eye", "right_eye", "third") for f in POSE_FIELDS]
    + [f"arm_{s}_{i}" for s in ("left", "right") for i in range(1, 8)]
    + ["head_pitch", "head_yaw", "hip_pitch", "hip_yaw", "knee", "left_wheel", "right_wheel",
       "gripper", "gripper_left", "gripper_right"]
    + [f"finger{i}" for i in range(36)]
    + [f"{s}_{f}" for s in ("left", "right") for f in IMU_FIELDS])


@dataclass(frozen=True)
class StateLayout:
    """0-based column indices into observation.state, resolved from the feature names."""

    names: tuple
    pose: Dict[str, List[int]]      # side -> [x, y, z, qx, qy, qz, qw]
    gripper: Dict[str, int]         # side -> opening-angle column
    imu: Dict[str, List[int]]       # side -> [acc xyz, gyro xyz]

    @classmethod
    def from_names(cls, names) -> "StateLayout":
        names = tuple(names)
        if len(names) != STATE_DIM:
            raise ValueError(f"observation.state has {len(names)} names, the card documents {STATE_DIM}")
        where = {n: i for i, n in enumerate(names)}

        def cols(keys):
            missing = [k for k in keys if k not in where]
            if missing:
                raise ValueError(f"observation.state is missing {missing}")
            return [where[k] for k in keys]

        pose = {s: cols([f"{s}_{f}" for f in POSE_FIELDS]) for s in ("left", "right")}
        gripper = {s: cols([f"gripper_{s}"])[0] for s in ("left", "right")}
        imu = {s: cols([f"{s}_{f}" for f in IMU_FIELDS]) for s in ("left", "right")}
        return cls(names, pose, gripper, imu)

    def card_mismatches(self) -> List[str]:
        """Differences between the names' positions and the card's 1-based table (empty when they agree)."""
        found = {
            "left_pose": self.pose["left"], "right_pose": self.pose["right"],
            "gripper_left": [self.gripper["left"]], "gripper_right": [self.gripper["right"]],
            "left_imu": self.imu["left"], "right_imu": self.imu["right"],
        }
        out = []
        for key, idx in found.items():
            lo, hi = CARD_STATE_RANGES_1BASED[key]
            if [i + 1 for i in idx] != list(range(lo, hi + 1)):
                out.append(f"{key}: names put it at 0-based {idx[0]}..{idx[-1]}, the card at 1-based {lo}..{hi}")
        return out


def valid_mask(values: np.ndarray) -> np.ndarray:
    """True where a value is a measurement, False where it is the 9930 placeholder (or not finite)."""
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (values != PLACEHOLDER)


@dataclass
class Session:
    """One LeRobot v3 session directory of DM-DataClaw (one device, or a left/right pair)."""

    root: Path
    info: dict
    layout: StateLayout
    state: np.ndarray            # (N, 114)
    action: Optional[np.ndarray]  # (N, 111) or None
    episode: np.ndarray          # (N,)
    frame: np.ndarray            # (N,)
    timestamp: np.ndarray        # (N,)
    episodes_metadata: dict = field(default_factory=dict)

    @property
    def robot_type(self) -> str:
        return self.info.get("robot_type", "")

    @property
    def hands(self) -> List[str]:
        """Sides whose pose columns carry data (decided from the values, not from robot_type)."""
        return [s for s in ("left", "right") if valid_mask(self.state[:, self.layout.pose[s][0]]).any()]

    def episodes(self) -> np.ndarray:
        return np.unique(self.episode)

    def rows(self, episode: int) -> np.ndarray:
        return np.flatnonzero(self.episode == episode)

    def pose(self, side: str, rows=None) -> np.ndarray:
        idx = self.layout.pose[side]
        return self.state[:, idx] if rows is None else self.state[rows][:, idx]

    def camera_features(self) -> Dict[str, dict]:
        """observation.images.* wrist-camera features (tactile streams excluded)."""
        return {k: v for k, v in self.info.get("features", {}).items()
                if k.startswith("observation.images.") and "tactile" not in k}


def load_session(root, with_action: bool = True) -> Session:
    """Read meta/info.json, episodes_metadata.json and every data/chunk-*/file-*.parquet of one session."""
    import pandas as pd

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    layout = StateLayout.from_names(info["features"]["observation.state"]["names"])
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data/chunk-*/file-*.parquet under {root}")
    columns = ["observation.state", "episode_index", "frame_index", "timestamp"]
    if with_action:
        columns.append("action")
    frame = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    frame = frame.sort_values(["episode_index", "frame_index"], kind="stable").reset_index(drop=True)
    state = np.stack(frame["observation.state"].to_numpy()).astype(float)
    action = np.stack(frame["action"].to_numpy()).astype(float) if with_action else None
    meta_path = root / "episodes_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return Session(root, info, layout, state, action, frame["episode_index"].to_numpy(),
                   frame["frame_index"].to_numpy(), frame["timestamp"].to_numpy(dtype=float), meta)


def find_sessions(base) -> List[Path]:
    """Session directories (those holding meta/info.json) under a downloaded Daimon-Infinity tree."""
    return sorted(p.parent.parent for p in Path(base).rglob("meta/info.json"))
