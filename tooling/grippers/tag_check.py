"""Detect the Specialist's AprilTags in simulator wrist frames and compare them with the model.

    uv run --with usd-core --with pupil-apriltags --with opencv-python-headless \
        python -m tooling.grippers.tag_check --frames logs/grippers/frames

Reads the frames `tests/test_gripper_smoke.py --frames DIR` saves (`<robot>_open_<side>_wrist.png`).
The detector runs twice on each Specialist wrist view: on the fisheye frame as rendered
(`detected_in_fisheye`, reported only) and on the frame rectified through the gripper's lens model
to a pinhole view aimed at the tags, which the verdict uses (a fisheye bends a near tag's edges
enough to flip bits of some ids). On the rectified view it detects
tagStandard41h12 tags, checks that the three ids of the gripper's hand are seen (2000-2002 left,
2003-2005 right or single arm), and compares each tag's detected centre with the pixel predicted
from the tag's place on the gripper, the camera pose and the open finger angle. Host only.
Prints one `TAGS {json}` line per view and a verdict.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FAMILY = "tagStandard41h12"
IDS = {"left": (2000, 2001, 2002), "right": (2003, 2004, 2005)}
BODIES = ("base", "left_finger", "right_finger")
MAX_ERROR_PX = 12.0  # of the rectified view: about 2 mm at the tags' distance
RECTIFIED = (960, 125.0)  # side [px] and field of view [deg] of the pinhole view


def tag_centres(gripper, hand, opening):
    "Tag centres in the gripper frame D with the fingers at `opening` [rad], from the module USD."
    from pxr import Usd, UsdGeom

    from realm.robots.grippers import MODULES

    stage = Usd.Stage.Open(str(MODULES / f"{gripper.name}.usd"))
    centres = {}
    for body, sign in zip(BODIES, (0.0, 1.0, -1.0)):
        group = stage.GetPrimAtPath(f"/{gripper.name}/{body}/visuals/tags_{hand}")
        group.SetActive(True)
        sticker = UsdGeom.Mesh(stage.GetPrimAtPath(f"{group.GetPath()}/sticker_white"))
        local = np.asarray(sticker.GetPointsAttr().Get()).mean(axis=0)
        hinge = np.asarray(gripper.measured["hinges"].get(body, [0.0, 0.0, 0.0]))
        # a positive angle opens the left finger about -x of D; the right finger mirrors it
        centres[body] = hinge + Rotation.from_rotvec([-sign * opening, 0.0, 0.0]).apply(local)
    return centres


def in_camera(gripper, points):
    "Points in D expressed in the gripper camera's frame (x right, y down, z forward)."
    camera = gripper.measured["camera"]
    w, x, y, z = camera["quat_wxyz"]
    return Rotation.from_quat([x, y, z, w]).inv().apply(np.asarray(points) - camera["position"])


def fisheye_pixels(gripper, rays):
    "Pixels of camera-frame rays through the gripper's OpenCV-fisheye lens."
    lens = gripper.lens
    across = np.maximum(np.linalg.norm(rays[..., :2], axis=-1), 1e-12)
    theta = np.arctan2(across, rays[..., 2])
    radius = gripper.lens_radius(theta)
    return np.stack([lens["cx"] + radius * rays[..., 0] / across, lens["cy"] + radius * rays[..., 1] / across], axis=-1)


def rectifier(gripper, target):
    """A pinhole view of the fisheye frame aimed at camera-frame point `target`.

    Returns (maps for cv2.remap, function from camera-frame points to rectified pixels)."""
    side, fov = RECTIFIED
    focal = 0.5 * side / np.tan(np.radians(0.5 * fov))
    forward = target / np.linalg.norm(target)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(forward, right), forward], axis=1)  # the view's axes in the camera frame
    u, v = np.meshgrid(np.arange(side) + 0.5, np.arange(side) + 0.5)
    rays = np.stack([(u - side / 2) / focal, (v - side / 2) / focal, np.ones_like(u)], axis=-1) @ axes.T
    maps = fisheye_pixels(gripper, rays).astype(np.float32) - 0.5

    def pixels(points):
        local = np.asarray(points) @ axes
        return np.stack([side / 2 + focal * local[:, 0] / local[:, 2], side / 2 + focal * local[:, 1] / local[:, 2]], axis=1)

    return maps, pixels


def main():
    import cv2
    from pupil_apriltags import Detector

    from realm.robots.manipulators import ROBOTS

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--annotate", type=Path, help="directory for frames with the detections drawn")
    args = parser.parse_args()
    detector = Detector(families=FAMILY, quad_decimate=1.0)
    failures, views = [], 0
    for name, factory in ROBOTS.items():
        robot = factory()
        gripper = getattr(robot, "gripper", None)
        if gripper is None or gripper.name != "specialist":
            continue
        for side, prefix in zip(robot.sides, robot.prefixes):
            path = args.frames / f"{name}_open_{side}_wrist.png"
            if not path.is_file():
                continue
            views += 1
            hand = "left" if prefix == "left_" else "right"
            centres = tag_centres(gripper, hand, gripper.parameters["open"])
            tags = in_camera(gripper, [centres[body] for body in BODIES])
            maps, pixels = rectifier(gripper, tags.mean(axis=0))
            frame = cv2.imread(str(path))
            raw = sorted(d.tag_id for d in detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
            image = cv2.remap(frame, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)
            found = {d.tag_id: d for d in detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))}
            predicted = pixels(tags)
            result = dict(view=path.name, hand=hand, expected=list(IDS[hand]), detected=sorted(found),
                          detected_in_fisheye=raw, error_px={})
            for body, tag, pixel in zip(BODIES, IDS[hand], predicted):
                if tag in found:
                    result["error_px"][body] = round(float(np.linalg.norm(found[tag].center - pixel)), 1)
                    if args.annotate:
                        cv2.polylines(image, [found[tag].corners.astype(np.int32)], True, (0, 255, 0), 2)
                        cv2.putText(image, str(tag), tuple(int(v) for v in found[tag].center + (8, -8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                if args.annotate:
                    cv2.drawMarker(image, tuple(int(v) for v in pixel), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            ok = (set(IDS[hand]) <= set(found) and not set(found) & set(IDS["right" if hand == "left" else "left"])
                  and max(result["error_px"].values()) <= MAX_ERROR_PX)
            result["ok"] = bool(ok)
            if not ok:
                failures.append(path.name)
            if args.annotate:
                args.annotate.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.annotate / path.name), image)
            print("TAGS " + json.dumps(result), flush=True)
    if not views or failures:
        print(f"FAILED -- {len(failures)} of {views} Specialist wrist views: {failures}", flush=True)
        raise SystemExit(1)
    print(f"PASSED -- {views} Specialist wrist views: the hand's three AprilTags detected where the model puts them",
          flush=True)


if __name__ == "__main__":
    main()
