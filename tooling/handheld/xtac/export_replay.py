"""Export one TacVerse episode as a replay: per-frame body, TCP and REALM-TCP poses and the jaw, per hand.

    uv run --locked python -m tooling.handheld.xtac.export_replay --task <TacVerse task dir> --episode 0 \
        --out <dir>/replay_<task>_ep0.npz

The input of the staged real2sim replay: ``tooling.handheld.trajectory.load_placement`` reads it
(``t``, ``<side>_T_in_world``, ``<side>_finger_angle`` or ``<side>_opening``, ``<side>_video_time``), and
``tooling.handheld.replay --placement`` drives it. Arrays (``n`` frames; ``<side>`` is left / right):

* ``t`` (n,) seconds from the episode start; ``frame_index`` (n,)
* ``<side>_tcp_in_world`` (n, 4, 4): the recorded TCP (mirrored-v1 axes) in the dataset world
* ``<side>_body_in_world`` (n, 4, 4): ``tcp_in_world @ inv(T_body_tcp_data)`` (the spec's ``tcp_data``)
* ``<side>_T_in_world`` (n, 4, 4): the framework's REALM TCP (``realm_frames.T_in_body``)
* ``<side>_gripper_pos`` (n,) the recorded gripper.pos; ``<side>_finger_angle`` (n,) rad (the driven finger) and
  ``<side>_opening`` (n,) m (the pad separation) under the spec's ASSUMED linear opening map and the CAD width curve
* ``head_in_world`` (n, 4, 4) when the task has the head view
* ``<side>_video_time`` (n,) seconds into ``<side>_video_file`` (in the JSON header ``meta``)

World positions are the dataset's (anchored at the headset); ``meta.world_shift_for_table`` says how
far to lift them so the lowest fingertip of the episode lands on a table top at a given height.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac import checks, geometry as g
from tooling.handheld.xtac.dataset import load_columns
from tooling.handheld.xtac.spec import load_spec, opening_to_finger, opening_to_width


def _poses(position, rotation):
    out = np.tile(np.eye(4), (len(position), 1, 1))
    out[:, :3, :3] = rotation
    out[:, :3, 3] = position
    return out


def episode_replay(state, frame_index, timestamp, spec, fps):
    "The replay arrays for one episode's rows (already selected and ordered)."
    out = {"t": np.asarray(timestamp, dtype=np.float64), "frame_index": np.asarray(frame_index)}
    realm = spec["realm_frames"]["T_in_body"]
    body_T = g.transform(realm["xyz"]["value"], np.asarray(realm["R_body_T"]["value"], dtype=float))
    for side in checks.HANDS:
        hand = spec["hands"][side]
        rot = checks.hand_rotation(state, side)
        u, _, vt = np.linalg.svd(rot)                      # re-orthonormalise the float32 6D
        tcp = _poses(checks.hand_position(state, side), u @ vt)
        body_tcp = g.transform(hand["tcp_data"]["xyz"]["value"], np.asarray(hand["tcp_data"]["R_body_tcp"]["value"], dtype=float))
        body = tcp @ np.linalg.inv(body_tcp)
        opening = checks.hand_opening(state, side)
        out[f"{side}_tcp_in_world"] = tcp
        out[f"{side}_body_in_world"] = body
        out[f"{side}_T_in_world"] = body @ body_T
        out[f"{side}_gripper_pos"] = opening
        out[f"{side}_finger_angle"] = opening_to_finger(spec, opening)
        out[f"{side}_opening"] = opening_to_width(spec, opening)
    if checks.has_head(state):
        out["head_in_world"] = _poses(state[:, checks.HEAD:checks.HEAD + 3].astype(np.float64),
                                      g.rot6d_to_matrix(state[:, checks.HEAD + 3:checks.HEAD + 9]))
    return out


def video_times(task, episode, side):
    "``(video file relative to the task, from_timestamp)`` of one episode's wrist stream."
    import pyarrow.parquet as pq

    key = f"videos/observation.images.{side}_wrist"
    for shard in sorted(Path(task, "meta/episodes").glob("chunk-*/file-*.parquet")):
        eps = pq.read_table(shard).to_pandas()
        row = eps[eps["episode_index"] == episode]
        if len(row):
            row = row.iloc[0]
            rel = (f"videos/observation.images.{side}_wrist/chunk-{int(row[key + '/chunk_index']):03d}/"
                   f"file-{int(row[key + '/file_index']):03d}.mp4")
            return rel, float(row[key + "/from_timestamp"])
    raise KeyError(f"episode {episode} not in {task}/meta/episodes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--out", required=True, help=".npz path; a .json header is written next to it")
    args = parser.parse_args(argv)

    spec = load_spec()
    info = json.loads(Path(args.task, "meta/info.json").read_text())
    cols = load_columns(args.task)
    rows = checks.episodes(cols["episode_index"], cols["frame_index"]).get(args.episode)
    if rows is None:
        parser.error(f"episode {args.episode} not in {args.task}")
    replay = episode_replay(cols["observation.state"][rows], cols["frame_index"][rows], cols["timestamp"][rows], spec,
                            info["fps"])
    meta = {"task": Path(args.task).name, "episode": args.episode, "fps": info["fps"], "frames": int(len(rows)),
            "tcp_frame_convention": info.get("tcp_frame_convention"), "opening_map": "assumed linear (spec jaw.opening_to_finger_angle)"}
    for side in checks.HANDS:
        rel, t0 = video_times(args.task, args.episode, side)
        meta[f"{side}_video_file"] = rel
        replay[f"{side}_video_time"] = t0 + replay["t"]
    fingertip_z = min(float(replay[f"{s}_tcp_in_world"][:, 2, 3].min()) for s in checks.HANDS)
    meta["lowest_tcp_z"] = fingertip_z
    meta["world_shift_for_table"] = "add (table_top_z - lowest_tcp_z) to world z to rest the lowest TCP on the table"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **replay)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("XTAC_REPLAY " + json.dumps({"out": str(out), **{k: meta[k] for k in ("task", "episode", "frames", "lowest_tcp_z")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
