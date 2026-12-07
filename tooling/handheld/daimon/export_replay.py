"""Export one DM-DataClaw pair episode as a placement replay for ``tooling.handheld.replay`` (host, no GPU).

    python -m tooling.handheld.daimon.export_replay --session <hf>/DM-DataClaw/datasets/<backup>/<pair_session> \
        --episode 0 --out tmp/handheld/daimon/dm_ep0.npz

Writes ``<out>.npz`` with the keys ``tooling.handheld.trajectory.load_placement`` reads:

- ``t`` (n,) [s], the recorded timestamps;
- ``<side>_T_in_world`` (n, 4, 4): the REALM TCP in that hand's own recorded world (``spec.tcp`` composed onto the
  recorded base_link pose; each hand's world is gravity aligned and anchored at its own start, so replay it with
  ``--worlds per_hand``);
- ``<side>_finger_angle`` (n,): the finger joint q = offset + scale a of the hand's unit (spec ``units``, else the
  shared ``dataset.opening_angle``), clipped to the joint limit;
- ``<side>_video_time`` (n,) [s]: the frame's time in that hand's wrist video file (the file's
  ``from_timestamp`` + the episode timestamp);

and ``<out>.json`` next to it: the session, episode, robot type, each hand's unit serial and whether the spec
calibrates it, the angle map used, the video file per hand, and the data licence. Only pair (``dual_ugripper``)
sessions export: the replay drives both hands. A placeholder (9930) pose in the episode is refused, not patched;
tracking jumps are left in (the replay's jump filter removes them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.handheld.daimon import kinematics, layout

LICENCE = "Daimon-Infinity: CC BY-NC-SA 4.0, research only"


def episode_units(session: layout.Session, episode: int) -> dict:
    "{side: device serial} of an episode, from episodes_metadata.json (None when absent)."
    meta = session.episodes_metadata.get(f"episode_{episode:06d}", {})
    side = str(meta.get("device_side", "")).lower()
    return {s: meta.get(f"{s}_device_id") or (meta.get("device_id") if side == s else None) for s in kinematics.SIDES}


def video_rows(session: layout.Session, episode: int) -> dict:
    "{side: (video path relative to the session, from_timestamp)} of an episode's wrist videos (meta/episodes)."
    import pandas as pd

    files = sorted((session.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        return {}
    table = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    row = table[table["episode_index"] == episode]
    if row.empty:
        return {}
    row = row.iloc[0]
    out = {}
    for key in session.camera_features():
        side = next((s for s in kinematics.SIDES if s in key.split(".")[-1]), None)
        prefix = f"videos/{key}"
        if side is None or f"{prefix}/chunk_index" not in row:
            continue
        path = session.info["video_path"].format(video_key=key, chunk_index=int(row[f"{prefix}/chunk_index"]),
                                                 file_index=int(row[f"{prefix}/file_index"]))
        out[side] = (path, float(row.get(f"{prefix}/from_timestamp", 0.0)))
    return out


def export(session_root, episode: int, spec: dict = None) -> tuple:
    "({npz keys: arrays}, header) of one pair episode."
    from scipy.spatial.transform import Rotation

    spec = spec or kinematics.load_spec()
    session = layout.load_session(session_root, with_action=False)
    if session.hands != list(kinematics.SIDES):
        raise ValueError(f"{session_root}: a placement replay needs both hands; this session has {session.hands} "
                         f"(robot_type {session.robot_type})")
    rows = session.rows(episode)
    if not len(rows):
        raise ValueError(f"{session_root}: no episode {episode}")
    t = session.timestamp[rows]
    tcp = kinematics.pose_matrix(spec["tcp"])
    q_lo, q_hi = spec["jaw"]["joints"]["left"]["limit"]
    units, videos = episode_units(session, episode), video_rows(session, episode)
    out, header_units = {"t": t.astype(float)}, {}
    for side in kinematics.SIDES:
        pose = session.pose(side, rows)
        if not layout.valid_mask(pose).all():
            raise ValueError(f"{session_root} episode {episode}: {side} pose has placeholder (9930) values")
        base = np.tile(np.eye(4), (len(rows), 1, 1))
        base[:, :3, :3] = Rotation.from_quat(pose[:, 3:]).as_matrix()   # xyzw; either sign
        base[:, :3, 3] = pose[:, :3]
        out[f"{side}_T_in_world"] = base @ tcp
        serial = units.get(side)
        known = serial in (spec.get("units") or {})
        angle = session.state[rows, session.layout.gripper[side]]
        q = kinematics.data_angle_to_q(spec, angle, serial if known else None)
        out[f"{side}_finger_angle"] = np.clip(q, q_lo, q_hi)
        path, start = videos.get(side, (None, 0.0))
        out[f"{side}_video_time"] = start + (t - t[0])
        lens = (spec.get("units") or {}).get(serial, {}).get("lens") if known else None
        header_units[side] = {"serial": serial, "in_spec_units": known, "calibrated_lens": bool(lens),
                              "angle_map": dict(zip(("offset", "scale"), kinematics.opening_angle(
                                  spec, serial if known else None))),
                              "angle_clipped_frames": int(((q < q_lo) | (q > q_hi)).sum()), "video": path}
    header = {"device": "dm_dataclaw", "session": "/".join(Path(session_root).parts[-2:]), "episode": int(episode),
              "robot_type": session.robot_type, "frames": int(len(rows)), "worlds": "per_hand",
              "replay_units": ",".join(f"{s}={header_units[s]['serial']}" for s in kinematics.SIDES
                                       if header_units[s]["in_spec_units"]),
              "units": header_units, "licence": LICENCE}
    return out, header


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", required=True, help="the .npz to write (a .json header goes next to it)")
    args = parser.parse_args(argv)
    data, header = export(args.session, args.episode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    out.with_suffix(".json").write_text(json.dumps(header, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in header.items() if k != "units"}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
