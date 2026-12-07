"""Vignetting and exposure of a real fisheye wrist camera, from a LeRobot v3.0 dataset's videos.

    uv run --with av python -m tooling.grippers.real.photometry \
        --videos 'data/external/omakase_yubi_d1/videos/observation.images.*_wrist/chunk-000/*.mp4' \
        --out data/external/omakase_yubi_d1/scan/photometry.json --workers 11

Per sampled frame, in linear light (sRGB decoded), the top half of the image (the jaws are below):
the mean of each ring of `--ring` px about the lens centre, as a fraction of the central disc's
(r < 80 px). Frames whose centre is clipped or dark are skipped. A lens's falloff multiplies every
frame's profile; the scene adds its own, which varies frame to frame. Its upper percentiles approach
the lens's falloff (frames where the scene is as bright at the edge as in the middle); the median
also carries the usual scene (a bright work area in the middle). Also per frame: the sRGB mean and
the fraction of pixels at 250 or more in any channel, inside the image circle.
"""

from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from realm.robots.grippers import GRIPPERS
from realm.sim.camera_rules import srgb_to_linear

CX, CY = (GRIPPERS["yubi"].lens[key] for key in ("cx", "cy"))  # the lens centre (grippers.yaml kb4)
HEIGHT, WIDTH = 480, 640
TOP_ROWS = 230  # the profile's rows: above the jaws
CENTRE_RADIUS = 80  # px, the reference disc
MAX_RADIUS = 400  # px, the outermost ring's bound
IMAGE_CIRCLE_RADIUS = 387  # px
CLIPPED = 250  # sRGB value counted as clipped
CENTRE_CLIPPED = 235  # mean channel maximum in the disc above which a frame is skipped
CENTRE_DARK = 0.02  # linear disc mean below which a frame is skipped
PERCENTILES = (50, 75, 90, 95)


def linear(srgb):
    "uint8-range sRGB -> linear light."
    return srgb_to_linear(srgb / 255.0)


def scan(job):
    "One video: per sampled frame the ring profile (if the centre is usable), the sRGB mean and clipped fraction."
    import av

    path, stride, ring = job
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    r = np.hypot(xx + 0.5 - CX, yy + 0.5 - CY)
    top = yy < TOP_ROWS
    edges = np.arange(CENTRE_RADIUS, MAX_RADIUS + ring, ring)
    rings = [top & (r >= a) & (r < b) for a, b in zip(edges[:-1], edges[1:])]
    centre = r < CENTRE_RADIUS
    circle = r < IMAGE_CIRCLE_RADIUS
    ratios, means, clipped = [], [], []
    with av.open(path) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i % stride:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            means.append(float(rgb[circle].mean()))
            clipped.append(float((rgb[circle].max(1) >= CLIPPED).mean()))
            luminance = linear(rgb.astype(np.float32)).mean(2)
            centre_mean = luminance[centre].mean()
            if rgb[centre].max(1).mean() > CENTRE_CLIPPED or centre_mean < CENTRE_DARK:
                continue
            ratios.append([luminance[mask].mean() / centre_mean for mask in rings])
    return np.asarray(ratios), means, clipped, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--videos", required=True, help="glob of the wrist videos")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--ring", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = sorted(glob.glob(args.videos))
    ratios, means, clipped = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for r, m, c, edges in pool.map(scan, [(f, args.stride, args.ring) for f in files]):
            ratios.append(r)
            means += m
            clipped += c
            print(f"{len(m)} frames", flush=True)
    ratios = np.concatenate(ratios)
    radii = (0.5 * (edges[:-1] + edges[1:])).tolist()
    out = dict(files=files, frames=len(means), frames_with_profile=len(ratios), ring_centres_px=radii,
               **{f"falloff_p{q}": np.percentile(ratios, q, axis=0).round(4).tolist() for q in PERCENTILES},
               srgb_mean=dict(zip(("p10", "p50", "p90"), np.percentile(means, [10, 50, 90]).round(1).tolist())),
               clipped_fraction=dict(zip(("p10", "p50", "p90"), np.percentile(clipped, [10, 50, 90]).round(4).tolist())))
    args.out.write_text(json.dumps(out, indent=1))
    for q in PERCENTILES:
        print(f"falloff p{q}:", " ".join(f"{x:.0f}:{v:.2f}" for x, v in zip(radii, out[f'falloff_p{q}'])), flush=True)
    print("sRGB mean", out["srgb_mean"], "clipped", out["clipped_fraction"], flush=True)


if __name__ == "__main__":
    main()
