"""Scan a real YUBI wrist-camera dataset (LeRobot v3.0, joint state with per-arm gripper openings) for the
quantities the sim camera is tuned against.

    uv run --with av python -m tooling.grippers.real.scan \
        --dataset data/external/omakase_yubi_d1 --out data/external/omakase_yubi_d1/scan --workers 11

Per wrist camera:
- `frames_<side>.parquet`: per frame its episode, frame index, the gripper opening the frame shows (the
  state `--lag` frames earlier; OmakaseAI's video runs 4 frames behind its state), whether the gripper
  held still over the 6 frames before, exposure (mean, clipped fraction), and the red fingertip pads seen
  in the bottom band (pixel count, inner edges, top) and above it (another gripper in view);
- `bins_<side>.npz`: per opening bin (`--bin` rad) over the still frames, the per-pixel mean and variance
  of the RGB frame at half resolution. The gripper, rigid with the camera at a given opening, is where the
  variance stays low;
- `lag_<side>.json`: per episode the video lag that best aligns the pads' spread with the opening.
"""

from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SIDES = {"left": 7, "right": 15}  # the gripper's column in observation.state
BAND = 270  # px: the own fingertips' pads lie below this row
CENTRE_COLUMN = 320  # px: the image's middle, between the two jaws
VIDEO_FPS = 30.0
STILL_FRAMES = 6  # the opening held within STILL_TOLERANCE rad over this many frames before
STILL_TOLERANCE = 0.005
MIN_PAD_PX = 200  # fewer red pixels: the pads' spread is not measured on this frame
MAX_OPENING = 0.8  # rad, the bins' range
LAG_SEARCH = 12  # frames either way
MIN_LAG_CORRELATION = 0.7  # episodes counted in the printed lag histogram


def red(rgb):
    "The red fingertip pads' pixels."
    rgb = rgb.astype(np.int16)
    return (rgb[..., 0] > 110) & (rgb[..., 0] > rgb[..., 1] + 50) & (rgb[..., 0] > rgb[..., 2] + 40)


def scan_file(job):
    "One video file of one side: per-frame rows, still-frame sums per opening bin, the pads' spread per episode."
    import av

    root, side, file_index, episodes, lag, bin_width, nbins = job
    col = SIDES[side]
    key = f"videos/observation.images.{side}_wrist"
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    openings, starts = {}, []
    for episode in episodes:
        frames = data[data.episode_index == episode["episode_index"]].sort_values("frame_index")
        openings[episode["episode_index"]] = np.stack(frames["observation.state"].to_numpy())[:, col]
        starts.append((episode[f"{key}/from_timestamp"], episode[f"{key}/to_timestamp"], episode["episode_index"]))
    starts.sort()
    rows, spread = [], {ep: [] for ep in openings}
    s1 = np.zeros((nbins, 240, 320, 3))
    s2 = np.zeros((nbins, 240, 320, 3))
    count = np.zeros(nbins, int)
    path = f"{root}/{key}/chunk-000/file-{file_index:03d}.mp4"
    k = 0
    with av.open(path) as container:
        for frame in container.decode(video=0):
            t = float(frame.time)
            while k < len(starts) and t >= starts[k][1] - 1e-3:
                k += 1
            if k >= len(starts):
                break
            t0, t1, ep = starts[k]
            if t < t0 - 1e-3:
                continue
            i = int(round((t - t0) * VIDEO_FPS))
            g = openings[ep]
            a = frame.to_ndarray(format="rgb24")
            pads = red(a)
            ys, xs = np.nonzero(pads[BAND:])
            spread[ep].append(np.abs(xs - CENTRE_COLUMN).mean() if len(xs) > MIN_PAD_PX else np.nan)
            j = i - lag  # the state this frame shows
            if j < 0 or j >= len(g):
                continue
            still = j >= STILL_FRAMES and np.ptp(g[j - STILL_FRAMES:j + 1]) <= STILL_TOLERANCE
            left, right = xs < CENTRE_COLUMN, xs >= CENTRE_COLUMN
            rows.append(dict(episode=ep, frame=i, opening=float(g[j]), still=bool(still),
                             mean=float(a.mean()), clipped=float((a.max(2) >= 250).mean()),
                             pad_px=int(len(xs)), other_px=int(pads[:BAND].sum()),
                             left_inner=int(xs[left].max()) if left.any() else -1,
                             right_inner=int(xs[right].min()) if right.any() else -1,
                             pad_top=int(BAND + ys.min()) if len(ys) else -1))
            if still:
                b = min(int(g[j] / bin_width), nbins - 1)
                h = a[::2, ::2].astype(np.float64)
                s1[b] += h
                s2[b] += h * h
                count[b] += 1
    return side, rows, s1, s2, count, {ep: np.asarray(v) for ep, v in spread.items()}, openings


def best_lag(spread, g):
    "The video lag (frames) whose shifted pad spread correlates best with the opening, and that correlation."
    n = min(len(spread), len(g))
    out = {}
    for L in range(-LAG_SEARCH, LAG_SEARCH + 1):
        a = spread[max(0, L):n + min(0, L)]
        b = g[max(0, -L):n - max(0, L)]
        ok = ~np.isnan(a)
        if ok.sum() > 50 and np.std(b[ok]) > 1e-3:
            out[L] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    if not out:
        return None, None
    L = max(out, key=out.get)
    return L, out[L]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lag", type=int, default=4)
    parser.add_argument("--bin", type=float, default=0.04)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    episodes = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{args.dataset}/meta/episodes/*/*.parquet"))])
    nbins = int(np.ceil(MAX_OPENING / args.bin))
    jobs = []
    for side in SIDES:
        key = f"videos/observation.images.{side}_wrist"
        for f, group in episodes.groupby(f"{key}/file_index"):
            cols = ["episode_index", f"{key}/from_timestamp", f"{key}/to_timestamp"]
            jobs.append((str(args.dataset), side, int(f), group[cols].to_dict("records"), args.lag, args.bin, nbins))
    merged = {s: dict(rows=[], s1=0, s2=0, count=0, lags={}) for s in SIDES}
    with ProcessPoolExecutor(args.workers) as pool:
        for side, rows, s1, s2, count, spread, openings in pool.map(scan_file, jobs):
            m = merged[side]
            m["rows"] += rows
            m["s1"] = m["s1"] + s1
            m["s2"] = m["s2"] + s2
            m["count"] = m["count"] + count
            for ep, sp in spread.items():
                L, r = best_lag(sp, openings[ep])
                m["lags"][int(ep)] = dict(lag=L, corr=r)
            print(f"{side} file done: {len(rows)} frames", flush=True)
    for side, m in merged.items():
        pd.DataFrame(m["rows"]).to_parquet(args.out / f"frames_{side}.parquet")
        n = np.maximum(m["count"], 1)[:, None, None, None]
        mean = m["s1"] / n
        var = m["s2"] / n - mean**2
        np.savez_compressed(args.out / f"bins_{side}.npz", mean=mean.astype(np.float32), var=var.astype(np.float32),
                            count=m["count"], bin=args.bin)
        (args.out / f"lag_{side}.json").write_text(json.dumps(m["lags"], indent=1))
        lags = [v["lag"] for v in m["lags"].values() if v["lag"] is not None and v["corr"] > MIN_LAG_CORRELATION]
        print(f"SCAN {side}: {len(m['rows'])} frames, still per bin {m['count'].tolist()}, "
              f"lag over {len(lags)} episodes with corr > 0.7: {pd.Series(lags).value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
