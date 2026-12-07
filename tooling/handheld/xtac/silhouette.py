"""Project the CAD gripper into its wrist camera and compare it with the recorded view, on the host.

    uv run --locked python -m tooling.handheld.xtac.silhouette --description <XTac-UMI-Description clone> \
        --side left --means <dir>/wrist_left_means.npz --out <dir>/silhouette_left.json [--image-dir <dir>]

For every opening bin of ``wrist_video.py --npz`` (the recorded mean image of the frames whose
``gripper.pos`` falls in the bin), the master URDF's meshes are posed at the bin's centre opening
(under the spec's ASSUMED linear opening map), moved into the wrist camera's optical frame (the spec's
mount) and projected through the lens model (the SDK's reference 640x480 fisheye unless ``--lens``
names another JSON ``{fx, fy, cx, cy, k1..k4}``). The silhouette's outline is then slid over the edges
of the recorded mean image (where the rigid gripper is sharp and the moving scene is blurred) to find
the pixel shift that fits best. Reported per bin: the predicted occluded fraction of the frame, the
best shift ``(du, dv)`` and the mean outline-to-edge distance before and after it. A shift that is
the same in every bin is a camera mount or principal-point error; one that grows with the opening is
the opening map. Overlays (red = predicted silhouette) go to ``--image-dir``.

The dome window in front of the lens (the ``*lens*`` visual) is transparent and left out; by default only
the two fingers are projected (``--with-shell`` adds the body and puck, whose bezel the recordings never show).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac import cad, geometry as g
from tooling.handheld.xtac.spec import load_spec, opening_to_finger

SEARCH_PX = 40          # the shift search is +-SEARCH_PX in u and v
EDGE_QUANTILE = 0.92    # pixels above this gradient quantile (inside the image circle) are edges
MAX_THETA_DEG = 95.0    # rays further off axis than this are outside the lens (image circle ~91 deg)


def project_fisheye(points, lens):
    """OpenCV fisheye (Kannala-Brandt) projection of ``(n, 3)`` camera-frame points (OpenCV axes).

    Returns ``(u, v, theta)``; ``theta`` is the angle off the optical axis (rad)."""
    x, y, z = np.asarray(points, dtype=np.float64).T
    rho = np.hypot(x, y)
    theta = np.arctan2(rho, z)
    t2 = theta * theta
    theta_d = theta * (1 + lens["k1"] * t2 + lens["k2"] * t2 ** 2 + lens["k3"] * t2 ** 3 + lens["k4"] * t2 ** 4)
    scale = np.where(rho > 1e-12, theta_d / np.maximum(rho, 1e-12), 0.0)
    return lens["fx"] * scale * x + lens["cx"], lens["fy"] * scale * y + lens["cy"], theta


def link_points(urdf, package, side, fingers_only=True):
    """``{link: surface points in the link frame}`` for every visual link (the dome window left out), or only the
    two fingers: the shell's bezel sits 9-30 mm in front of the lens, where its sampled surface is imaged across
    the whole frame, while the recorded views show none of the shell (README)."""
    fingers = cad.finger_joints(urdf)
    out = {}
    for name, link in urdf["links"].items():
        if fingers_only and name not in fingers:
            continue
        visuals = [v for v in link["visuals"] if "lens" not in Path(v["mesh"]).name]
        if visuals:
            out[name] = cad._vertices(package, side, visuals)
    return out


def posed_points(urdf, points, finger_angle):
    "``link_points`` moved into the body frame with the driven finger at ``finger_angle``."
    driven, mimic = cad.finger_joints(urdf)
    out = []
    for name, pts in points.items():
        joint = urdf["joints"].get(name)
        if name in (driven, mimic):
            q = finger_angle if name == driven else joint["mimic"][1] * finger_angle + joint["mimic"][2]
            pose = g.transform(joint["origin"][:3, 3], joint["origin"][:3, :3] @ g.axis_rotation(joint["axis"], q))
        else:
            pose = g.link_pose(urdf, name)
        out.append(pts @ pose[:3, :3].T + pose[:3, 3])
    return np.concatenate(out)


def silhouette(points_body, body_camera, lens, size, max_theta_deg=MAX_THETA_DEG):
    "Boolean ``(h, w)`` mask of the pixels the points cover (sampling gaps closed, enclosed holes filled)."
    from scipy.ndimage import binary_closing, binary_fill_holes

    w, h = size
    inv = np.linalg.inv(body_camera)
    cam = points_body @ inv[:3, :3].T + inv[:3, 3]
    u, v, theta = project_fisheye(cam, lens)
    ok = theta < np.radians(max_theta_deg)
    ui, vi = np.round(u[ok]).astype(int), np.round(v[ok]).astype(int)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    mask = np.zeros((h, w), dtype=bool)
    mask[vi[inside], ui[inside]] = True
    # the surface samples leave pixel gaps at close range: close them, then fill what they enclose
    return binary_fill_holes(binary_closing(mask, iterations=3) | mask)


def edge_map(mean, valid, quantile=EDGE_QUANTILE):
    "Strong edges of a mean image inside ``valid``: gradient magnitude above its ``quantile``."
    gy, gx = np.gradient(np.asarray(mean, dtype=np.float64))
    mag = np.hypot(gx, gy)
    return valid & (mag >= max(float(np.quantile(mag[valid], quantile)), 1e-6)) & (mag > 0)


def outline(mask):
    "The mask's boundary pixels (inside pixels with an outside 4-neighbour)."
    from scipy.ndimage import binary_erosion
    return mask & ~binary_erosion(mask)


def fit_shift(outline_mask, edges, search=SEARCH_PX):
    """The integer shift ``(du, dv)`` of ``outline_mask`` that minimises its mean distance to ``edges``.

    Returns ``(du, dv, distance at (0, 0), distance at the best shift)`` in pixels."""
    from scipy.ndimage import distance_transform_edt

    dist = distance_transform_edt(~edges)
    h, w = edges.shape
    vs, us = np.nonzero(outline_mask)
    if len(us) == 0:
        return 0, 0, float("nan"), float("nan")

    def cost(du, dv):
        uu, vv = us + du, vs + dv
        ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
        return float(dist[vv[ok], uu[ok]].mean()) if ok.mean() > 0.5 else np.inf

    best = min(((cost(du, dv), du, dv) for du in range(-search, search + 1, 2) for dv in range(-search, search + 1, 2)))
    fine = min(((cost(du, dv), du, dv) for du in range(best[1] - 2, best[1] + 3) for dv in range(best[2] - 2, best[2] + 3)))
    return int(fine[1]), int(fine[2]), cost(0, 0), fine[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--description", required=True, help="XTac-UMI-Description clone")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--means", required=True, help="wrist_video.py --npz output for this side")
    parser.add_argument("--lens", help="JSON {fx, fy, cx, cy, k1..k4}; default the spec's SDK reference")
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-dir")
    parser.add_argument("--with-shell", action="store_true", help="also project the body shell and puck")
    args = parser.parse_args(argv)

    spec = load_spec()
    lens = json.loads(Path(args.lens).read_text()) if args.lens else \
        spec["wrist_camera_optics"]["intrinsics"]["reference_640x480"]["value"]
    size = spec["wrist_camera_optics"]["resolution"]["value"]
    package = Path(args.description) / cad.PACKAGE
    urdf = g.parse_urdf(package / "urdf" / f"taccap_g1_master_{args.side}.urdf")
    mount = spec["hands"][args.side]["wrist_camera"]["mount_in_body"]
    body_camera = g.transform(mount["xyz"]["value"], np.asarray(mount["R_body_optical"]["value"], dtype=float))
    means = np.load(args.means)
    cx, cy, r = means["circle"]
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w]
    valid = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.97 * r) ** 2 if np.isfinite(r) else np.ones((h, w), bool)
    result = {"side": args.side, "lens": lens, "lens_source": args.lens or "spec reference_640x480", "bins": {}}
    from tooling.handheld.xtac.wrist_video import GROUPS, write_png
    points = link_points(urdf, package, args.side, fingers_only=not args.with_shell)
    for name, (lo, hi) in GROUPS.items():
        key = f"{name}_mean"
        if key not in means or int(means[f"{name}_frames"]) < 30:
            continue
        opening = (lo + min(hi, 1.0)) / 2
        mask = silhouette(posed_points(urdf, points, float(opening_to_finger(spec, opening))), body_camera, lens, size)
        edges = edge_map(means[key], valid)
        du, dv, before, after = fit_shift(outline(mask), edges)
        result["bins"][name] = {"opening": opening, "frames": int(means[f"{name}_frames"]),
                                "predicted_occluded_fraction": float(mask.mean()),
                                "predicted_occluded_fraction_of_circle": float((mask & valid).sum() / valid.sum()),
                                "best_shift_px": [du, dv], "outline_edge_distance_px": {"at_zero": before, "at_best": after}}
        if args.image_dir:
            Path(args.image_dir).mkdir(parents=True, exist_ok=True)
            m = means[key]
            rgb = np.stack([m, m, m], axis=-1)
            rgb[mask] = 0.5 * rgb[mask] + np.array([127.0, 0.0, 0.0])
            vs, us = np.nonzero(outline(mask))
            vs, us = vs + dv, us + du
            ok = (vs >= 0) & (vs < h) & (us >= 0) & (us < w)
            rgb[vs[ok], us[ok]] = [0.0, 255.0, 0.0]                  # the outline at the best shift
            write_png(Path(args.image_dir) / f"silhouette_{args.side}_{name}.png", rgb)
    shifts = np.array([b["best_shift_px"] for b in result["bins"].values()], dtype=float)
    if len(shifts):
        result["shift_median_px"] = np.median(shifts, axis=0).tolist()
        result["shift_spread_px"] = (shifts.max(axis=0) - shifts.min(axis=0)).tolist()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("XTAC_SILHOUETTE " + json.dumps({"side": args.side, "shift_median_px": result.get("shift_median_px"),
                                           "bins": {k: [round(v["predicted_occluded_fraction"], 4), v["best_shift_px"],
                                                        round(v["outline_edge_distance_px"]["at_zero"], 2),
                                                        round(v["outline_edge_distance_px"]["at_best"], 2)]
                                                    for k, v in result["bins"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
