"""Measure a recorded XTac wrist view: where the gripper occludes it, and the fisheye image circle.

    uv run --locked --with av python -m tooling.handheld.xtac.wrist_video --side right \
        --task <TacVerse task dir> [--task <another> ...] --out <dir>/wrist_right.json \
        [--npz <dir>/wrist_right_means.npz] [--image-dir <dir>]

The gripper is rigid in its own camera, so its pixels barely change while the scene moves past.
Each frame is first scaled to a fixed median luma (the camera auto-exposes), then per-pixel temporal
mean and standard deviation are accumulated, grouped by the recorded ``gripper.pos`` (closed / mid /
open: the fingers move in the image as the jaw opens). Pooling several tasks matters: within one
task a plain table is as static as the gripper. The unlit border outside the lens's image circle is
removed by fitting a circle to the lit/dark edge in the upper half of the frame, where the gripper
never is. ``occluded`` = inside the circle and static. The fractions, the occluded region's box and
the circle are the targets a rendered wrist view must match (README, staged GPU commands). PyAV
decodes the video; nothing else here needs it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac import checks

# opening bins narrow enough that the fingers hardly move in the image within one
GROUPS = {f"{k / 10:.1f}-{(k + 1) / 10:.1f}": (k / 10, (k + 1) / 10 + (1e-4 if k == 9 else 0.0)) for k in range(10)}
MIN_TASKS = 2         # a bin fed by one task can count its static scene as gripper; its mask is flagged
STATIC_STD = 10.0     # luma levels after exposure normalisation: below this a pixel is "static"
DARK_MEAN = 16.0      # raw luma levels: below this (on average) a pixel is unlit
TARGET_MEDIAN = 128.0  # every frame is scaled so the median luma inside the central disc is this
MIN_FRAMES = 30


class RunningStats:
    "Per-pixel mean and variance by Welford's update, in float64."

    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape)
        self.m2 = np.zeros(shape)

    def add(self, frame):
        self.n += 1
        delta = frame - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (frame - self.mean)

    @property
    def std(self):
        return np.sqrt(self.m2 / max(self.n - 1, 1))


def fit_circle(points):
    "Least-squares circle ``(cx, cy, r)`` through ``(n, 2)`` points (algebraic fit)."
    x, y = np.asarray(points, dtype=np.float64).T
    a = np.stack([x, y, np.ones_like(x)], axis=1)
    sol = np.linalg.lstsq(a, x * x + y * y, rcond=None)[0]
    cx, cy = sol[0] / 2, sol[1] / 2
    return float(cx), float(cy), float(np.sqrt(sol[2] + cx * cx + cy * cy))


def image_circle(mean_luma, dark_mean=DARK_MEAN):
    """The lens's image circle from the mean raw luma: fitted to the outermost lit pixel of every row
    in the upper half (the gripper is in the lower half), ignoring rows lit to the frame edge."""
    h, w = mean_luma.shape
    points = []
    for y in range(h // 2):
        lit = np.nonzero(mean_luma[y] >= dark_mean)[0]
        if lit.size == 0:
            continue
        if lit[0] > 0:
            points.append((lit[0], y))
        if lit[-1] < w - 1:
            points.append((lit[-1], y))
    if len(points) < 10:
        return None
    return fit_circle(points)


def classify(norm_std, circle, shape, static_std=STATIC_STD):
    "``(occluded, outside)`` boolean masks: static pixels inside the image circle, and pixels outside it."
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    if circle is None:
        outside = np.zeros(shape, dtype=bool)
    else:
        cx, cy, r = circle
        outside = (xx - cx) ** 2 + (yy - cy) ** 2 > r * r
    return (norm_std < static_std) & ~outside, outside


def mask_summary(occluded, outside):
    "Fractions of the frame and of the image circle, and the occluded region's box ``[x0, y0, x1, y1]``."
    h, _ = occluded.shape
    inside = ~outside
    out = {"occluded_fraction_of_frame": float(occluded.mean()), "outside_circle_fraction": float(outside.mean()),
           "occluded_fraction_of_circle": float(occluded.sum() / max(inside.sum(), 1))}
    if occluded.any():
        ys, xs = np.nonzero(occluded)
        out["occluded_bbox_xyxy"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        out["occluded_top_row_frac"] = float(ys.min() / h)
        # the bottom band: rows with at least a quarter of their in-circle pixels occluded
        rows = occluded.sum(axis=1) / np.maximum(inside.sum(axis=1), 1)
        band = np.nonzero(rows >= 0.25)[0]
        out["occluded_band_top_row"] = int(band.min()) if band.size else None
    return out


def normalise_exposure(luma, centre_mask):
    "Scale a frame so the median luma inside ``centre_mask`` is ``TARGET_MEDIAN`` (gain clipped to 0.25..4)."
    median = float(np.median(luma[centre_mask]))
    return luma * float(np.clip(TARGET_MEDIAN / max(median, 1.0), 0.25, 4.0))


def group_of(opening):
    for name, (lo, hi) in GROUPS.items():
        if lo <= opening < hi:
            return name
    return None


def frame_openings(task, side):
    """``{video file: [(time s, gripper.pos)]}`` for one wrist stream, from ``meta/episodes`` and the data."""
    import pyarrow.parquet as pq

    from tooling.handheld.xtac.dataset import load_columns

    key = f"videos/observation.images.{side}_wrist"
    eps = pq.read_table(sorted(Path(task, "meta/episodes").glob("chunk-*/file-*.parquet"))[0]).to_pandas()
    cols = load_columns(task)
    fps = json.loads(Path(task, "meta/info.json").read_text())["fps"]
    opening = checks.hand_opening(cols["observation.state"], side)
    rows = checks.episodes(cols["episode_index"], cols["frame_index"])
    out = {}
    for _, ep in eps.iterrows():
        video = Path(task, "videos", f"observation.images.{side}_wrist",
                     f"chunk-{int(ep[key + '/chunk_index']):03d}", f"file-{int(ep[key + '/file_index']):03d}.mp4")
        r = rows[int(ep["episode_index"])]
        t0 = float(ep[key + "/from_timestamp"])
        out.setdefault(video, []).extend((t0 + cols["frame_index"][i] / fps, float(opening[i])) for i in r)
    return out, fps


def measure(tasks, side, max_frames=None, stride=1):
    import av

    raw, norm, sources = {}, {}, {}
    shape, centre = None, None
    for task in tasks:
        timeline, fps = frame_openings(task, side)
        for video, samples in timeline.items():
            if not video.exists():
                continue
            lookup = {int(round(t * fps)): g for t, g in samples}
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                for k, frame in enumerate(container.decode(stream)):
                    if k % stride or (max_frames and raw.get("all") and raw["all"].n >= max_frames):
                        continue
                    opening = lookup.get(int(round(float(frame.pts * stream.time_base) * fps)))
                    if opening is None:
                        continue
                    luma = frame.to_ndarray(format="gray").astype(np.float64)
                    if shape is None:
                        shape = luma.shape
                        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
                        centre = (xx - shape[1] / 2) ** 2 + (yy - shape[0] / 2) ** 2 < (0.4 * shape[0]) ** 2
                    scaled = normalise_exposure(luma, centre)
                    for name in ("all", group_of(opening)):
                        if name:
                            raw.setdefault(name, RunningStats(shape)).add(luma)
                            norm.setdefault(name, RunningStats(shape)).add(scaled)
                            sources.setdefault(name, set()).add(Path(task).name)
    if shape is None:
        raise FileNotFoundError(f"no decodable {side}_wrist frames in {[Path(t).name for t in tasks]}")
    circle = image_circle(raw["all"].mean)
    result = {"tasks": [Path(t).name for t in tasks], "side": side, "resolution": [shape[1], shape[0]],
              "static_std": STATIC_STD, "dark_mean": DARK_MEAN,
              "image_circle_px": None if circle is None else {"cx": round(circle[0], 1), "cy": round(circle[1], 1),
                                                               "r": round(circle[2], 1)},
              "groups": {}}
    votes, voters = np.zeros(shape), 0
    for name in sorted(norm):
        s = norm[name]
        entry = {"frames": s.n, "tasks": len(sources[name])}
        if s.n < MIN_FRAMES:
            result["groups"][name] = {**entry, "note": f"fewer than {MIN_FRAMES} frames"}
            continue
        occluded, outside = classify(s.std, circle, shape)
        entry.update(mask_summary(occluded, outside))
        if name != "all":
            entry["openings"] = list(GROUPS[name])
            if len(sources[name]) < MIN_TASKS:
                entry["note"] = "one task only: static scene may be counted as gripper"
            else:
                votes += occluded
                voters += 1
        result["groups"][name] = entry
    # the rigid housing: occluded in most bins fed by several tasks
    if voters:
        consensus = votes >= max(1, voters // 2 + 1)
        outside = classify(np.zeros(shape), circle, shape)[1]
        result["consensus"] = {"bins": voters, **mask_summary(consensus & ~outside, outside)}
        result["_consensus_mask"] = consensus
    return result, raw, norm, circle


def write_png(path, image):
    "8-bit greyscale ``(h, w)`` or RGB ``(h, w, 3)`` PNG with zlib only (no imaging library)."
    import struct
    import zlib

    data = np.clip(image, 0, 255).astype(np.uint8)
    h, w = data.shape[:2]
    rows = b"".join(b"\x00" + data[r].tobytes() for r in range(h))

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2 if data.ndim == 3 else 0, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", action="append", required=True, help="a TacVerse task directory (repeatable)")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--image-dir", help="write mean and mask PNGs per group")
    parser.add_argument("--npz", help="save the per-bin raw mean images (input of silhouette.py)")
    args = parser.parse_args(argv)
    result, raw, norm, circle = measure(args.task, args.side, args.max_frames, args.stride)
    consensus = result.pop("_consensus_mask", None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    if args.npz:
        np.savez_compressed(args.npz, **{f"{name}_mean": s.mean for name, s in raw.items()},
                            **{f"{name}_frames": np.array(s.n) for name, s in raw.items()},
                            circle=np.array(circle if circle else [np.nan] * 3))
    if args.image_dir:
        Path(args.image_dir).mkdir(parents=True, exist_ok=True)
        for name, s in norm.items():
            occluded, outside = classify(s.std, circle, s.mean.shape)
            write_png(Path(args.image_dir) / f"{args.side}_{name}_mean.png", raw[name].mean)
            write_png(Path(args.image_dir) / f"{args.side}_{name}_mask.png", occluded * 255 + outside * 96)
        if consensus is not None:
            write_png(Path(args.image_dir) / f"{args.side}_consensus_mask.png", consensus * 255)
    print("XTAC_WRIST " + json.dumps({"circle": result["image_circle_px"], "consensus": result.get("consensus", {}).get(
        "occluded_fraction_of_circle"), "bins": {g: [r["frames"], r["tasks"], round(r.get("occluded_fraction_of_circle", -1), 4)]
                                                 for g, r in result["groups"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
