"""Compare the sim YUBI wrist views with a real dataset's, per finger opening.

    uv run python -m tooling.grippers.real.compare \
        --scan data/external/omakase_yubi_d1/scan --sim logs/wrist_view/sweep1 --out logs/wrist_view/compare

Real: `tooling/grippers/real/scan.py` bins (per opening bin the per-pixel mean and variance over
still frames); the gripper is where the frame stays the same, std below `--std` (0-255). Sim:
`tooling/grippers/wrist_view.py` at the bin centres; the gripper is the robot's pixels under `--near` m.
Both at half resolution (320 x 240). Prints per side and bin the masks' IoU, the jaws' inner edges and
tops in each, and which sim opening matches the real bin best; writes overlay images.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


MIN_JAW_PX = 30  # fewer mask pixels in a half: no jaw there
REAL_ONLY, SIM_ONLY, BOTH_TINT = [255, 255, 0], [0, 255, 255], [0, 90, 0]  # overlay: yellow, cyan, green tint


def edges(mask):
    "Inner edges (x) and tops (y) of the left and right jaws in the bottom half, full-resolution px."
    h, w = mask.shape
    out = {}
    for name, cols in (("L", slice(0, w // 2)), ("R", slice(w // 2, w))):
        m = mask[h // 2:, cols]
        ys, xs = np.nonzero(m)
        if len(xs) < MIN_JAW_PX:
            continue
        xs = xs + (0 if name == "L" else w // 2)
        out[f"{name}_inner"] = 2 * int(np.percentile(xs, 99) if name == "L" else np.percentile(xs, 1))
        out[f"{name}_top"] = 2 * int(h // 2 + np.percentile(ys, 1))
    return out


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--std", type=float, default=18.0)
    parser.add_argument("--near", type=float, default=0.25)
    parser.add_argument("--min_frames", type=int, default=150)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for side in ("left", "right"):
        bins = np.load(args.scan / f"bins_{side}.npz")
        width = float(bins["bin"])
        sim_masks = {}
        for path in glob.glob(str(args.sim / f"{side}_*_depth.npy")):
            # the own gripper: robot pixels near the camera (the table is as near)
            opening = float(Path(path).name.split("_")[1])
            depth = np.load(path)[::2, ::2]
            robot = args.sim / f"{side}_{opening:.2f}_robot.npy"
            near = (depth > 0) & (depth < args.near)
            sim_masks[opening] = near & np.load(robot)[::2, ::2] if robot.exists() else near
        rows = []
        for b, n in enumerate(bins["count"]):
            if n < args.min_frames:
                continue
            centre = round((b + 0.5) * width, 2)
            std = np.sqrt(np.maximum(bins["var"][b], 0)).mean(-1)
            real = std < args.std
            real[: real.shape[0] // 3] = False  # the jaws are in the bottom two thirds; above, static scenery
            near = min(sim_masks, key=lambda o: abs(o - centre))
            best = max(sim_masks, key=lambda o: iou(real, sim_masks[o]))
            row = dict(bin=centre, frames=int(n), iou=round(iou(real, sim_masks[near]), 3), sim=near,
                       best_sim=best, best_iou=round(iou(real, sim_masks[best]), 3),
                       real_edges=edges(real), sim_edges=edges(sim_masks[near]))
            rows.append(row)
            print(side, json.dumps(row), flush=True)
            img = bins["mean"][b].clip(0, 255).astype(np.uint8).copy()
            img[real & ~sim_masks[near]] = REAL_ONLY
            img[sim_masks[near] & ~real] = SIM_ONLY
            img[real & sim_masks[near]] = (0.5 * img[real & sim_masks[near]] + BOTH_TINT).astype(np.uint8)
            Image.fromarray(img).save(args.out / f"{side}_{centre:.2f}.png")
        report[side] = rows
    (args.out / "compare.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
