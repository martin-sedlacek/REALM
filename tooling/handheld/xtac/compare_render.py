"""Compare a rendered XTac wrist view (from a GPU replay) with the recorded one, on the host.

    uv run --locked python -m tooling.handheld.xtac.compare_render --side right \
        --render <dir>/render_right.npz --means <dir>/wrist_right_means.npz --out <dir>/compare_right.json \
        [--image-dir <dir>]

``--render`` is what ``tooling.handheld.replay`` writes per side: ``rgb`` (n, H, W, 3) uint8 wrist
frames, ``gripper_mask`` (n, H, W) bool (the robot's pixels in the segmentation) and ``opening`` (n,) the
pad separation [m] each frame was rendered at, turned back into ``gripper.pos`` through the spec's maps
to pick the recorded bin.
``--means`` is ``wrist_video.py --npz`` for the recorded frames. Per opening bin it reports:

* **occlusion**: the rendered gripper's fraction of the frame and of the image circle;
* **camera pose / lens**: the pixel shift that best fits the rendered gripper outline onto the edges of
  the recorded mean image (``silhouette.fit_shift``), and the distance left after it;
* **field of view**: the rendered image circle (``wrist_video.image_circle`` on the mean rendered
  luma) against the recorded one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac.silhouette import edge_map, fit_shift, outline
from tooling.handheld.xtac.spec import load_spec, width_to_opening
from tooling.handheld.xtac.wrist_video import GROUPS, group_of, image_circle, write_png


def luma(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def compare(render, means, spec=None):
    rgb, mask = render["rgb"], render["gripper_mask"].astype(bool)
    opening = width_to_opening(spec or load_spec(), np.asarray(render["opening"], dtype=float))   # m -> gripper.pos
    h, w = mask.shape[1:]
    rec_circle = means["circle"]
    ren_circle = image_circle(luma(rgb).mean(axis=0))
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy, r = rec_circle
    valid = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.97 * r) ** 2 if np.isfinite(r) else np.ones((h, w), bool)
    out = {"frames": int(len(opening)), "recorded_circle_px": [float(v) for v in rec_circle],
           "rendered_circle_px": None if ren_circle is None else [round(v, 1) for v in ren_circle], "bins": {}}
    groups = np.array([group_of(g) for g in opening], dtype=object)
    for name in GROUPS:
        sel = groups == name
        if not sel.any() or f"{name}_mean" not in means:
            continue
        rendered = mask[sel].mean(axis=0) >= 0.5
        du, dv, before, after = fit_shift(outline(rendered), edge_map(means[f"{name}_mean"], valid))
        out["bins"][name] = {"frames": int(sel.sum()), "rendered_occluded_fraction": float(rendered.mean()),
                             "rendered_occluded_fraction_of_circle": float((rendered & valid).sum() / valid.sum()),
                             "best_shift_px": [du, dv], "outline_edge_distance_px": {"at_zero": before, "at_best": after},
                             "_mask": rendered}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--render", required=True)
    parser.add_argument("--means", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-dir")
    args = parser.parse_args(argv)
    means = np.load(args.means)
    result = compare(np.load(args.render), means)
    result["side"] = args.side
    for name, b in result["bins"].items():
        m = b.pop("_mask")
        if args.image_dir:
            Path(args.image_dir).mkdir(parents=True, exist_ok=True)
            base = means[f"{name}_mean"]
            rgb = np.stack([base] * 3, axis=-1)
            rgb[outline(m)] = [255.0, 0.0, 0.0]
            write_png(Path(args.image_dir) / f"compare_{args.side}_{name}.png", rgb)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("XTAC_COMPARE " + json.dumps({"side": args.side, "rendered_circle_px": result["rendered_circle_px"],
                                        "bins": {k: [round(v["rendered_occluded_fraction"], 4), v["best_shift_px"]]
                                                 for k, v in result["bins"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
