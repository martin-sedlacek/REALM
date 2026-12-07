"""Project the CAD pads (and fingers) through the wrist camera onto recorded DM-DataClaw frames (host, no GPU).

    uv run --with av python -m tooling.handheld.daimon.overlay \
        --session /path/to/<backup>/<pair_session> --episode 0 --side left --frames extremes \
        --vendor-root /path/to/TacClaw-Infinity --out tmp/handheld/daimon/overlay

For each chosen frame the recorded opening angle is mapped to the CAD finger angle (spec dataset.opening_angle),
the pad/finger meshes are posed, put in the optical frame (spec camera mount + optical_axes_in_mount) and
projected with the session's published intrinsics and the spec's working distortion (zero, equidistant).
Writes <side>_<frame>.png with the projected points drawn over the frame and prints one JSON line per frame
with the angle, q and the pad pixel box. A pad drawn on the recorded orange pad in both a closed and an open
frame checks the angle map, the camera mount and the lens model at once; it is a visual check, not a fit.
PyAV is not a project dependency: run with `uv run --with av`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.handheld.daimon import kinematics, layout

#: CAD mesh stems: the left pad / finger (+y) and the right pad / finger (-y).
COLOURS = {"Link7": (0, 255, 255), "Link6": (0, 255, 0), "Link5": (255, 255, 0), "Link4": (255, 0, 255)}


def project_links(spec, model, data_angle, k, dist):
    pose = kinematics.camera_optical_pose(spec)
    inv = np.linalg.inv(pose)
    out = {}
    for link, pts in model.link_points(data_angle=data_angle, stride=5).items():
        if link not in COLOURS:
            continue
        pc = pts @ inv[:3, :3].T + inv[:3, 3]
        pc = pc[pc[:, 2] > 0]
        out[link] = kinematics.project_equidistant(pc, k["fx"], k["fy"], k["ppx"], k["ppy"], dist)
    return out


def orange_pad_columns(rgb: np.ndarray, cx: float, row_band=(0.75, 1.0)):
    """Mean column of the orange pad pixels left and right of cx in the bottom band of a frame (None if absent).

    The DataClaw pads are orange (R > 190, 80 < G < 175, B < 90); the band keeps the scene above the jaw out.
    """
    h = rgb.shape[0]
    band = rgb[int(h * row_band[0]):int(h * row_band[1])].astype(int)
    r, g, b = band[..., 0], band[..., 1], band[..., 2]
    mask = (r > 190) & (g > 80) & (g < 175) & (b < 90) & (r - b > 120)
    cols = np.nonzero(mask)[1]
    left, right = cols[cols < cx], cols[cols >= cx]
    return (float(left.mean()) if len(left) > 200 else None, float(right.mean()) if len(right) > 200 else None)


def projected_pad_columns(spec, model, data_angle, k, dist, size, row_band=(0.75, 1.0), q=None):
    pose = kinematics.camera_optical_pose(spec)
    inv = np.linalg.inv(pose)
    pts = model.link_points(data_angle=data_angle, q=q, stride=3)
    out = []
    for link in (spec["extras"]["cad"]["vendor"]["right_pad"], spec["extras"]["cad"]["vendor"]["left_pad"]):
        pc = pts[link] @ inv[:3, :3].T + inv[:3, 3]
        uv = kinematics.project_equidistant(pc[pc[:, 2] > 0], k["fx"], k["fy"], k["ppx"], k["ppy"], dist)
        inside = (uv[:, 1] >= size[1] * row_band[0]) & (uv[:, 1] < size[1] * row_band[1]) & (uv[:, 0] >= 0) & (uv[:, 0] < size[0])
        out.append(float(uv[inside, 0].mean()) if inside.any() else None)
    return tuple(out)


def measure(spec, model, video, t0, angle, k, dist, every: int):
    """Recorded vs projected pad columns over an episode, and the angle-map offset that fits them best."""
    import av

    samples = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        start = round(t0 * layout.FPS)
        for i, frame in enumerate(container.decode(stream)):
            f = i - start
            if f < 0 or f % every:
                continue
            if f >= len(angle):
                break
            rgb = frame.to_ndarray(format="rgb24")
            seen = orange_pad_columns(rgb, k["ppx"])
            if None in seen:
                continue
            samples.append((f, float(angle[f]), seen[1] - seen[0]))
    if not samples:
        return {"samples": 0}
    size = (1920, 1080)
    # Projected separation as a function of q only: tabulate it once, then fit q = offset + scale * a.
    q_grid = np.linspace(-0.15, 0.55, 71)
    sep_q = []
    for q in q_grid:
        pl, pr = projected_pad_columns(spec, model, None, k, dist, size, q=float(q))
        sep_q.append(np.nan if pl is None or pr is None else pr - pl)
    sep_q = np.asarray(sep_q)
    ok = np.isfinite(sep_q)
    a = np.array([x[1] for x in samples])
    seen = np.array([x[2] for x in samples])
    best = (np.inf, None, None)
    grid = {}
    for scale in np.round(np.arange(0.3, 1.21, 0.05), 2):
        for off in np.round(np.arange(0.0, 0.70, 0.01), 2):
            q = off + scale * a
            if q.min() < q_grid[ok][0] or q.max() > q_grid[ok][-1]:
                continue
            rms = float(np.sqrt(np.mean((np.interp(q, q_grid[ok], sep_q[ok]) - seen) ** 2)))
            grid[(float(scale), float(off))] = rms
            if rms < best[0]:
                best = (rms, float(scale), float(off))
    fits = {"best": {"rms_px": best[0], "scale": best[1], "offset": best[2],
                     "angle_at_contact": (0.385773 - best[2]) / best[1] if best[1] else None}}
    for scale in (0.5, 1.0):
        row = {o: v for (sc, o), v in grid.items() if abs(sc - scale) < 1e-9}
        if row:
            o = min(row, key=row.get)
            fits[f"scale_{scale:g}"] = {"offset": o, "rms_px": row[o], "angle_at_contact": (0.385773 - o) / scale}
    spec_q = kinematics.opening_angle(spec)
    fits["spec_map_rms_px"] = grid.get((round(spec_q[1], 2), round(spec_q[0], 2)))
    return {"samples": len(samples), "angle_range": [min(s[1] for s in samples), max(s[1] for s in samples)],
            "separation_px_range": [min(s[2] for s in samples), max(s[2] for s in samples)], "fits": fits}


def main(argv=None) -> int:
    import av
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--frames", default="extremes", help="'extremes' (most open and most closed) or i,j,...")
    parser.add_argument("--vendor-root", default=None)
    parser.add_argument("--out", default="tmp/handheld/daimon/overlay")
    parser.add_argument("--measure", type=int, default=0,
                        help="also segment the orange pads every N frames and fit the angle-map offset")
    args = parser.parse_args(argv)

    spec = kinematics.load_spec()
    model = kinematics.VendorModel(spec, args.vendor_root)
    session = layout.load_session(args.session, with_action=False)
    rows = session.rows(args.episode)
    angle = session.state[rows, session.layout.gripper[args.side]]
    frames = ([int(np.argmin(angle)), int(np.argmax(angle))] if args.frames == "extremes"
              else [int(v) for v in args.frames.split(",")])
    cams = {k.split(".")[-1]: v for k, v in session.camera_features().items()}
    cam_key = next(k for k in cams if args.side in k)
    k = next(iter(cams[cam_key]["intrinsics"].values()))
    dist = kinematics.lens_of(spec)["k"]
    ep_table = sorted((Path(args.session) / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    import pandas as pd

    eps = pd.concat([pd.read_parquet(f) for f in ep_table])
    row = eps[eps["episode_index"] == args.episode].iloc[0]
    prefix = f"videos/observation.images.{cam_key}"
    video = Path(args.session) / session.info["video_path"].format(
        video_key=f"observation.images.{cam_key}", chunk_index=int(row[f"{prefix}/chunk_index"]),
        file_index=int(row[f"{prefix}/file_index"]))
    t0 = float(row.get(f"{prefix}/from_timestamp", 0.0))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = {round(t0 * layout.FPS) + f: f for f in frames}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            if i not in wanted:
                if i > max(wanted):
                    break
                continue
            f = wanted[i]
            image = Image.fromarray(frame.to_ndarray(format="rgb24"))
            draw = ImageDraw.Draw(image)
            proj = project_links(spec, model, float(angle[f]), k, dist)
            boxes = {}
            for link, uv in proj.items():
                for u, v in uv:
                    draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=COLOURS[link])
                if link in ("Link6", "Link7"):
                    boxes[link] = np.r_[uv.min(axis=0), uv.max(axis=0)].round(1).tolist()
            path = out / f"{args.side}_{f}.png"
            image.save(path)
            print(json.dumps({"frame": f, "angle": float(angle[f]), "q": float(kinematics.data_angle_to_q(spec, angle[f])),
                              "intrinsics": k, "pad_pixel_boxes": boxes, "png": str(path)}))
    if args.measure:
        print("MEASURE " + json.dumps(measure(spec, model, video, t0, angle, k, dist, args.measure)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
