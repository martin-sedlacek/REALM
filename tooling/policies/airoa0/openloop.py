"""Open-loop A-0 on recorded end-effector data: a LeRobot dataset's frames through an AIRoA-0 policy server.

Written for LuteCorp/soft-yubi-100h: a handheld YUBI with longer soft fingertips matched to another
gripper, so not YUBI's geometry or look (wiki/Grippers.md). Runs against a running server
(``python -m a0_inference.serve --checkpoint ... --port P``):

    uv run --with av python -m tooling.policies.airoa0.openloop \
        --dataset data/external/soft_yubi/sft/box --port P --episodes 10 --tag box_pretrained

soft-yubi stores each hand's tool tip in the Quest tracking frame: ``hand_root`` moved by
TIP_XYZ (0.0784, 0, -0.0004) m and turned by rpy(0, pi/2, 0) (its z along the approach), the
opening normalized to [0, 1]. AIRoA's tip is ``hand_root`` moved 0.088 m along its x with
hand_root's axes (x along the approach), the opening in radians (0.7854 fully open). The same
recordings are fed under several conventions (`--variants`):

- ``airoa``: AIRoA's tip and openings, as realm.inference.airoa0_client sends them;
- ``raw_tip``: soft-yubi's tip frame as is (z along the approach);
- ``swap``: the arms and wrist views exchanged;
- ``inv_state``: the left tip in the right tip's frame instead of the reverse.

Every query (one per ``--stride`` frames, each episode one server session) is scored against what
the demonstrator did: row k of the chunk is due k / 20 s after the observation, the tip motion
over that interval is the ground truth. A convention the policy was trained in should predict
the motion best; ``hold`` (no motion) is the floor every variant must beat.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from realm.inference.airoa0_client import YUBI_OPEN_RAD as OPEN_RAD
from realm.inference.airoa0_client import from_rot6, pose, rot6

SOFT_TIP = (np.array([0.0784, 0.0, -0.0004]), Rotation.from_euler("xyz", [0.0, np.pi / 2, 0.0]).as_matrix())
AIROA_TIP = (np.array([0.088, 0.0, 0.0]), np.eye(3))  # AIRoA's tcp_offset_m along hand_root x
FPS = 30.0
# A soft-yubi state row per hand: xyz, 6D rotation, opening; left at column 0, right at 10.
HAND_COLUMNS = (0, 10)
OPENING_COLUMNS = [9, 19]
MIN_CHUNK_ROWS = 8  # every query leaves this many action rows of recorded future to score against
MOVING_MM = 20  # the cosine is averaged over motions longer than this


def tips(rows, convention):
    "Per frame and hand ([n, 2, 4, 4]) the tip pose in ``convention``, from soft-yubi state rows."
    out = np.zeros((len(rows), 2, 4, 4))
    soft = pose(SOFT_TIP[1], SOFT_TIP[0])
    airoa = pose(AIROA_TIP[1], AIROA_TIP[0])
    change = np.linalg.inv(soft) @ airoa  # soft tip -> hand_root -> AIRoA tip
    for hand, column in enumerate(HAND_COLUMNS):
        for i, row in enumerate(rows):
            T = pose(from_rot6(row[column + 3:column + 9]), row[column:column + 3])
            out[i, hand] = T @ change if convention != "raw_tip" else T
    return out


def at(T, t):
    "Tip poses [n, 4, 4] at fractional frame t (translation lerp, rotation slerp)."
    i = int(np.clip(np.floor(t), 0, len(T) - 2))
    s = float(np.clip(t - i, 0.0, 1.0))
    R = Slerp([0, 1], Rotation.from_matrix(T[[i, i + 1], :3, :3]))(s).as_matrix()
    return pose(R, (1 - s) * T[i, :3, 3] + s * T[i + 1, :3, 3])


def decode(path, start, stop):
    "RGB frames of ``path`` from ``start`` to before ``stop`` (seconds)."
    import av

    out = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            t = float(frame.time)
            if t < start - 1e-3:
                continue
            if t >= stop - 1e-3:
                break
            out.append(frame.to_ndarray(format="rgb24"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="one soft-yubi task (a LeRobot v3.0 dataset)")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--stride", type=int, default=12, help="frames between queries (12 = 0.4 s, one chunk)")
    parser.add_argument("--variants", default="airoa,raw_tip,swap,inv_state")
    parser.add_argument("--tag", default="openloop")
    parser.add_argument("--out", type=Path, default=Path("logs/airoa0/openloop"))
    args = parser.parse_args()
    url = f"http://localhost:{args.port}"
    meta = json.loads(urllib.request.urlopen(f"{url}/metadata", timeout=60).read())
    hz = float(meta.get("action_hz", 20.0))
    print("server", json.dumps(meta)[:400], flush=True)

    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(args.dataset / "data/*/*.parquet")))])
    episodes = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(args.dataset / "meta/episodes/*/*.parquet")))])
    key = "videos/observation.images.wrist_left"
    episodes = episodes[episodes[f"{key}/file_index"] == 0].head(args.episodes)
    variants = args.variants.split(",")
    records = []
    for _, episode in episodes.iterrows():
        ep = int(episode["episode_index"])
        rows = np.stack(data[data["episode_index"] == ep].sort_values("frame_index")["observation.state"].to_numpy())
        views = {}
        for camera in ("wrist_left", "wrist_right"):
            video = f"videos/observation.images.{camera}"
            chunk, file = int(episode[f"{video}/chunk_index"]), int(episode[f"{video}/file_index"])
            views[camera] = decode(args.dataset / f"{video}/chunk-{chunk:03d}/file-{file:03d}.mp4",
                                   float(episode[f"{video}/from_timestamp"]), float(episode[f"{video}/to_timestamp"]))
        n = min(len(rows), *(len(v) for v in views.values()))
        horizon = MIN_CHUNK_ROWS / hz * FPS
        for variant in variants:
            T = tips(rows[:n], variant)
            openings = rows[:n, OPENING_COLUMNS] * OPEN_RAD
            first = True
            for i in range(0, int(n - horizon - 1), args.stride):
                L, R = T[i]
                left, right = views["wrist_left"][i], views["wrist_right"][i]
                g = openings[i]
                if variant == "swap":
                    L, R, left, right, g = R, L, right, left, g[::-1]
                rel = np.linalg.inv(R) @ L if variant == "inv_state" else np.linalg.inv(L) @ R
                body = io.BytesIO()
                np.savez(body, left_wrist_0_rgb=left, right_wrist_0_rgb=right,
                         state=np.r_[rel[:3, 3], rot6(rel[:3, :3]), g].astype(np.float32),
                         timestamp=np.float64(i / FPS), session=np.str_(f"{args.tag}-{variant}-ep{ep}"), reset=np.bool_(first))
                first = False
                call = urllib.request.Request(f"{url}/infer", data=body.getvalue(), method="POST",
                                              headers={"Content-Type": "application/octet-stream"})
                reply = json.loads(urllib.request.urlopen(call, timeout=120).read())
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                actions = np.asarray(reply["actions"], float)
                for h, (a, b) in enumerate(((0, 9), (9, 18))):
                    src = (1 - h) if variant == "swap" else h  # the dataset hand this arm row drives
                    for k in range(len(actions)):
                        t = i + (k + 1) / hz * FPS
                        truth = np.linalg.inv(T[i, src]) @ at(T[:, src], t)
                        guess = pose(from_rot6(actions[k, a + 3:b]), actions[k, a:a + 3])
                        records.append(dict(
                            variant=variant, episode=ep, frame=i, hand=("left", "right")[src], row=k,
                            moved_mm=1000 * np.linalg.norm(truth[:3, 3]),
                            err_mm=1000 * np.linalg.norm(guess[:3, 3] - truth[:3, 3]),
                            pred_mm=1000 * np.linalg.norm(guess[:3, 3]),
                            cos=float(guess[:3, 3] @ truth[:3, 3] / (np.linalg.norm(guess[:3, 3]) * np.linalg.norm(truth[:3, 3]) + 1e-9)),
                            turned_deg=np.degrees(Rotation.from_matrix(truth[:3, :3]).magnitude()),
                            err_deg=np.degrees(Rotation.from_matrix(guess[:3, :3].T @ truth[:3, :3]).magnitude()),
                            open_err=abs(actions[k, 18 + h] - openings[min(int(round(t)), n - 1), src])))
        print(f"episode {ep}: {n} frames", flush=True)
    df = pd.DataFrame(records)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"{args.tag}.csv", index=False)
    last = df[df.row == df.row.max()]
    moving = last[last.moved_mm > MOVING_MM]
    summary = last.groupby("variant").agg(err_mm=("err_mm", "median"), moved_mm=("moved_mm", "median"),
                                          pred_mm=("pred_mm", "median"), err_deg=("err_deg", "median"),
                                          turned_deg=("turned_deg", "median"), open_err=("open_err", "median"))
    summary["cos_moving"] = moving.groupby("variant")["cos"].mean()
    summary["n"] = last.groupby("variant").size()
    print(f"OPENLOOP {args.tag} (row {int(df.row.max()) + 1} of the chunk, {(df.row.max() + 1) / hz:.2f} s ahead; "
          f"err vs hold = moved_mm / turned_deg; cos over moves > 2 cm)\n{summary.round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
