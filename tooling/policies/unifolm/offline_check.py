"""Compare UnifoLM chunks against recorded end-effector actions.

Runs UnifoLM-VLA's own server class in process (from the UnifoLM checkout: the current directory) on frames of
a recorded G1 LeRobot dataset and scores each predicted chunk against the recorded actions: tip position
error (against holding still), 6D rotation and gripper error, and for chunks where an arm moved the
predicted versus recorded motion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Server image key -> recorded camera.
CAMS = {
    "full_image": "head_stereo_left",
    "left_wrist": "wrist_left",
    "right_wrist": "wrist_right",
}
VIDEO_FPS = 30.0
CHUNK_ROWS = 25  # recorded actions compared with each chunk
QUERIES_PER_EPISODE = 8
MOVING_M = 0.03  # an arm moved over the chunk if its tip travelled further
# The 21-d end-effector vector (vec): left xyz + 6D, right xyz + 6D, right and left gripper, waist.
LEFT_XYZ, RIGHT_XYZ = [0, 1, 2], [9, 10, 11]
LEFT_R6, RIGHT_R6, GRIPPERS = slice(3, 9), slice(12, 18), slice(18, 20)


def load_recordings(root):
    "The dataset's frames, its episodes and its (single) task text."
    import pandas as pd

    root = Path(root)
    data = pd.concat([pd.read_parquet(f) for f in sorted(root.glob("data/**/file-*.parquet"))])
    episodes = pd.concat([pd.read_parquet(f) for f in sorted(root.glob("meta/episodes/**/*.parquet"))])
    task = json.loads((root / "meta/tasks.jsonl").read_text().splitlines()[0])["task"]
    return data, episodes, task


def load_server(ckpt, vlm, unnorm_key="g1_stack_block"):
    sys.path.insert(0, str(Path.cwd() / "deployment/model_server"))
    argv = sys.argv
    try:
        # Upstream constants select G1_EE_6D from an empty argument list.
        sys.argv = [argv[0]]
        from run_real_eval_server import Unifolm_VLA_Server
    finally:
        sys.argv = argv
    return Unifolm_VLA_Server(argparse.Namespace(ckpt_path=ckpt, vlm_pretrained_path=vlm, unnorm_key=unnorm_key,
                                                 use_bf16=True, center_crop=False))


def r6(rpy, conv="xyz"):
    "6D rotation (the matrix's first two columns) of Euler angles."
    matrix = Rot.from_euler(conv, rpy).as_matrix()
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], -1)


def vec(rows, prefix, frame):
    """The end-effector vector per row: ``observation.state`` or ``action`` poses in ``frame`` (e.g. torso),
    the gripper commands and the waist."""
    def column(name):
        return np.stack(rows[name].values).astype(np.float64)

    left = column(f"{prefix}.left_ee_pose_gripper_{frame}")
    right = column(f"{prefix}.right_ee_pose_gripper_{frame}")
    group = "observation.state" if prefix == "observation.state" else "action"
    left_gripper = column(f"{group}.left_gripper").reshape(-1, 1)
    right_gripper = column(f"{group}.right_gripper").reshape(-1, 1)
    waist = column(f"{group}.waist_state_joint") if group == "observation.state" else column("action.waist_action_joint")
    return np.concatenate([left[:, :3], r6(left[:, 3:]), right[:, :3], r6(right[:, 3:]), right_gripper, left_gripper,
                           waist], 1)


def frame_at(root, key, episode, t):
    "RGB frame ``t`` (30 Hz) of the episode's ``key`` camera."
    import av

    video = f"videos/observation.images.{key}"
    file_index, chunk_index = int(episode[f"{video}/file_index"]), int(episode[f"{video}/chunk_index"])
    timestamp = float(episode[f"{video}/from_timestamp"]) + t / VIDEO_FPS
    with av.open(str(root / f"{video}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")) as container:
        stream = container.streams.video[0]
        container.seek(int(max(0.0, timestamp - 1.0) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time >= timestamp - 1e-3:
                return frame.to_ndarray(format="rgb24")
    raise RuntimeError("frame not found")


def score(pred, truth, state):
    "One chunk against the recorded actions; ``motion`` lists the arms that moved."
    k = min(len(pred), len(truth))
    result = {
        "xyz_cm": float(100 * np.mean(np.linalg.norm(pred[:k, LEFT_XYZ] - truth[:k, LEFT_XYZ], axis=1) / 2
                                      + np.linalg.norm(pred[:k, RIGHT_XYZ] - truth[:k, RIGHT_XYZ], axis=1) / 2)),
        "r6": float(np.mean(np.abs(pred[:k, LEFT_R6] - truth[:k, LEFT_R6])) / 2
                    + np.mean(np.abs(pred[:k, RIGHT_R6] - truth[:k, RIGHT_R6])) / 2),
        "grip": float(np.mean(np.abs(pred[:k, GRIPPERS] - truth[:k, GRIPPERS]))),
        "hold_xyz_cm": float(100 * np.mean(np.linalg.norm(state[None, LEFT_XYZ] - truth[:k, LEFT_XYZ], axis=1))),
        "pred0": np.round(pred[0], 3).tolist(),
        "gt0": np.round(truth[0], 3).tolist(),
    }
    for arm, xyz in (("left", LEFT_XYZ), ("right", RIGHT_XYZ)):
        recorded, predicted = truth[k - 1, xyz] - truth[0, xyz], pred[k - 1, xyz] - pred[0, xyz]
        if np.linalg.norm(recorded) > MOVING_M:
            result.setdefault("motion", []).append({
                "arm": arm,
                "gt_cm": float(100 * np.linalg.norm(recorded)),
                "pred_cm": float(100 * np.linalg.norm(predicted)),
                "cos": float(recorded @ predicted / (np.linalg.norm(recorded) * np.linalg.norm(predicted) + 1e-9)),
            })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--vlm", required=True)
    parser.add_argument("--unnorm_key", default="g1_stack_block")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.data)
    data, episodes, task = load_recordings(root)
    server = load_server(args.ckpt, args.vlm, args.unnorm_key)
    frame = "torso"
    results = {frame: []}
    selected = episodes.iloc[np.linspace(0, len(episodes) - 1, args.episodes).astype(int)]
    for _, episode in selected.iterrows():
        start, length = int(episode["dataset_from_index"]), int(episode["length"])
        for t in [int(f * length) for f in np.linspace(0.05, 0.85, QUERIES_PER_EPISODE)]:
            rows = data.iloc[start + t: start + t + CHUNK_ROWS]
            images = {key: frame_at(root, camera, episode, t) for key, camera in CAMS.items()}
            state = vec(rows.iloc[:1], "observation.state", frame)[0].astype(np.float32)
            reply = server.get_server_action({"observations": [dict(images, instruction=task, state=state)]})
            result = score(np.asarray(json.loads(reply.body), np.float64), vec(rows, "action", frame), state)
            results[frame].append(result)
            print(f"ep {int(episode['episode_index'])} t {t} {frame}: xyz err {result['xyz_cm']:.1f} cm "
                  f"(hold {result['hold_xyz_cm']:.1f}), r6 {result['r6']:.3f}, grip {result['grip']:.2f}", flush=True)
    for frame, rows in results.items():
        print("SUMMARY", frame,
              {key: round(float(np.mean([r[key] for r in rows])), 3) for key in ("xyz_cm", "hold_xyz_cm", "r6", "grip")})
        moves = [m for r in rows for m in r.get("motion", [])]
        if moves:
            print("MOTION", frame,
                  f"{len(moves)} moving chunks: recorded {np.mean([m['gt_cm'] for m in moves]):.1f} cm, predicted "
                  f"{np.mean([m['pred_cm'] for m in moves]):.1f} cm, direction cosine median "
                  f"{np.median([m['cos'] for m in moves]):.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
