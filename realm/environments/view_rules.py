"""Plan-time rules for what a policy camera can see, one implementation for every embodiment; numpy, no draw."""
from __future__ import annotations

import numpy as np

from realm.common import plan_math as pm
from realm.common.geometry import quat_to_matrix_xyzw_unnormalized as camera_rotation

#: Roles whose visibility defines whether a camera shows the task.
TASK_ROLES = ("main", "target")
#: Smallest distance (m) of a camera's optical centre from the robot or solid scenery.
MIN_CLEARANCE_M = 0.05
#: Share of the main object's 3x3x3 samples that must be in the delivered frame and unoccluded, centre included.
MIN_VISIBLE_FRACTION = 0.5
#: Largest share of the image on which the robot may be the first surface.
MAX_ROBOT_FRACTION = 0.30
#: Image rays cast for the robot's share of the frame (columns, rows).
IMAGE_GRID = (16, 12)
#: A sample point this close behind an obstacle's face counts as on it, not behind it.
SURFACE_TOLERANCE_M = 0.005
#: Default near clipping distance (m) of a camera that does not declare one.
DEFAULT_NEAR_M = 0.01
#: Index of the box centre in ``box_points``' 3x3x3 grid.
CENTRE = 13

#: Padding (m) of a robot body's collision box when attributing a rendered surface to it (visuals exceed colliders).
OWN_BODY_PAD_M = 0.02


def camera_pixels(points, position, orientation_opengl_xyzw, intrinsics):
    """(pixels (N, 2) in the sensor image, depth (N,)) of world points for an OpenGL camera (-z forward, y up)."""
    local = pm.matmul(np.asarray(points, float) - np.asarray(position, float), camera_rotation(orientation_opengl_xyzw))
    depth = -local[:, 2]
    k = np.asarray(intrinsics, float)
    safe = np.where(np.abs(depth) > 1e-9, depth, np.nan)
    return np.stack([k[0, 2] + k[0, 0] * local[:, 0] / safe, k[1, 2] - k[1, 1] * local[:, 1] / safe], 1), depth


def box_points(lower, upper):
    """The 3x3x3 sample grid of an axis-aligned box; index ``CENTRE`` is its centre."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    steps = np.array([0.0, 0.5, 1.0])
    grid = np.array([[a, b, c] for a in steps for b in steps for c in steps])
    return lower + grid * (upper - lower)


def in_frame(points, camera, near=DEFAULT_NEAR_M):
    """(inside (N,) bool, u, v in the delivered image, depth) for world ``points``."""
    pixels, depth = camera_pixels(points, camera["position"], camera["orientation"], camera["intrinsics"])
    top, left, height, width = camera["crop"]
    u, v = pixels[:, 0] - left, pixels[:, 1] - top
    return (depth > near) & (u >= 0) & (u < width) & (v >= 0) & (v < height), u, v, depth


def box_visibility(lower, upper, camera, near=DEFAULT_NEAR_M):
    """3x3x3 frustum coverage of an axis-aligned box in the delivered (cropped) image, occlusion ignored."""
    inside, u, v, depth = in_frame(box_points(lower, upper), camera, near)
    _, _, height, width = camera["crop"]
    return dict(centre_in_view=bool(inside[CENTRE]), fraction=float(inside.mean()),
                centre_pixel=_centre_pixel(u, v), centre_depth_m=float(depth[CENTRE]),
                image_size=[int(width), int(height)])


def _centre_pixel(u, v):
    return [float(u[CENTRE]), float(v[CENTRE])] if np.isfinite(u[CENTRE]) else None


def depth_visibility(lower, upper, camera, depth_image, near=DEFAULT_NEAR_M, own=()):
    """Occlusion of a box in a rendered depth buffer (H, W, m); points hidden inside ``own`` robot boxes counted apart."""
    points = box_points(lower, upper)
    inside, _, _, depth = in_frame(points, camera, near)
    pixels, _ = camera_pixels(points, camera["position"], camera["orientation"], camera["intrinsics"])
    image = np.asarray(depth_image, float)
    image = np.where(np.isfinite(image) & (image > 0), image, np.inf)
    slack = 0.5 * float(np.linalg.norm(np.asarray(upper, float) - np.asarray(lower, float))) + 0.01
    k = np.asarray(camera["intrinsics"], float)
    rotation = camera_rotation(camera["orientation"])
    free, behind_own = np.zeros(len(points), bool), np.zeros(len(points), bool)
    for index in np.flatnonzero(inside):
        column = int(np.clip(np.floor(pixels[index, 0]), 0, image.shape[1] - 1))
        row = int(np.clip(np.floor(pixels[index, 1]), 0, image.shape[0] - 1))
        seen = image[row, column]
        free[index] = seen >= depth[index] - slack
        if not free[index] and own:
            local = np.array([(column + 0.5 - k[0, 2]) / k[0, 0], -(row + 0.5 - k[1, 2]) / k[1, 1], -1.0]) * seen
            surface = np.asarray(camera["position"], float) + rotation @ local
            behind_own[index] = any((surface >= np.asarray(lo, float) - OWN_BODY_PAD_M).all()
                                    and (surface <= np.asarray(hi, float) + OWN_BODY_PAD_M).all() for lo, hi in own)
    return dict(centre_unoccluded=bool(free[CENTRE]), unoccluded_fraction=float(free.mean()),
                centre_behind_own=bool(behind_own[CENTRE]), own_fraction=float(behind_own.mean()))


def near_field_fraction(camera, depth_image, distance=0.10):
    """Share of the delivered image whose rendered surface is closer than ``distance`` (m)."""
    top, left, height, width = camera["crop"]
    image = np.asarray(depth_image, float)[top:top + height, left:left + width]
    return float(((image > 0) & (image < distance)).mean())


def task_visibility(boxes, cameras):
    """Per-object frustum coverage, and whether the main object's centre is inside some policy camera."""
    rows = []
    for name, box in boxes.items():
        for camera_name, camera in cameras.items():
            rows.append(dict(object=name, role=box["role"], camera=camera_name,
                             **box_visibility(box["lower"], box["upper"], camera)))
    seen = {role: sorted({r["camera"] for r in rows if r["role"] == role and r["centre_in_view"]})
            for role in TASK_ROLES if any(r["role"] == role for r in rows)}
    return dict(rows=rows, cameras_seeing=seen, main_visible=bool(seen.get("main")))


def aligned_box(name, lower, upper):
    return dict(name=name, pose=np.eye(4), lower=np.asarray(lower, float), upper=np.asarray(upper, float))


def _local(box, points):
    pose = np.asarray(box["pose"], float)
    return pm.matmul(np.asarray(points, float) - pose[:3, 3], pose[:3, :3])


def _cell_bounds(box):
    """(lower, upper) (M, 3) of the occupied cubes of a measured link, or None for a plain box."""
    cells = box.get("cells")
    if cells is None:
        return None
    return cells - box["cell_m"] / 2, cells + box["cell_m"] / 2


def box_distance(box, point) -> float:
    """Distance from a point to an oriented box or a measured link's nearest occupied cube (0 inside)."""
    local = _local(box, np.asarray(point, float)[None])[0]
    bounds = _cell_bounds(box) or (box["lower"], box["upper"])
    gap = np.maximum(np.maximum(bounds[0] - local, local - bounds[1]), 0.0)
    return float(pm.norm(np.atleast_2d(gap), axis=1).min())


def _slab_entry(lower, upper, start, delta):
    """Entry fraction of segments start + t * delta[i] into boxes [lower, upper] (broadcast)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (lower - start) / delta
        b = (upper - start) / delta
    parallel = np.abs(delta) < 1e-12
    outside = parallel & ((start < lower) | (start > upper))
    low = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
    high = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
    hit = (low <= high) & (high >= 0) & ~outside.any(axis=-1)
    return np.where(hit, np.maximum(low, 0.0), np.inf)


def ray_entry(box, origin, targets):
    """Entry fraction of segments origin -> targets[i] into an oriented box (inf: miss; 0: inside; may exceed 1)."""
    start = _local(box, np.asarray(origin, float)[None])[0]
    delta = _local(box, targets) - start
    entry = _slab_entry(box["lower"], box["upper"], start, delta)
    bounds = _cell_bounds(box)
    if bounds is None or not np.isfinite(entry).any():
        return entry
    rays = np.flatnonzero(np.isfinite(entry))
    fine = _slab_entry(bounds[0][None], bounds[1][None], start, delta[rays][:, None, :]).min(axis=1)
    out = np.full(len(delta), np.inf)
    out[rays] = fine
    return out


def _contains(box, points):
    local = _local(box, points)
    bounds = _cell_bounds(box)
    if bounds is None:
        return ((local >= box["lower"] - 1e-9) & (local <= box["upper"] + 1e-9)).all(axis=1)
    return ((local[:, None, :] >= bounds[0][None]) & (local[:, None, :] <= bounds[1][None])).all(axis=2).any(axis=1)


def line_of_sight(origin, points, obstacles):
    """(free (N,) bool, {obstacle: points it hides}); an obstacle containing a point cannot hide it."""
    points = np.asarray(points, float)
    free = np.ones(len(points), bool)
    hidden = {}
    lengths = pm.norm(points - np.asarray(origin, float), axis=1)
    for box in obstacles:
        entry = ray_entry(box, origin, points)
        blocks = (entry * lengths < lengths - SURFACE_TOLERANCE_M) & ~_contains(box, points)
        if blocks.any():
            hidden[box["name"]] = int(blocks.sum())
            free &= ~blocks
    return free, hidden


def image_rays(camera, grid=IMAGE_GRID, reach=10.0):
    """World end points of rays through a regular grid of the delivered image."""
    top, left, height, width = camera["crop"]
    k = np.asarray(camera["intrinsics"], float)
    u = left + (np.arange(grid[0]) + 0.5) * width / grid[0]
    v = top + (np.arange(grid[1]) + 0.5) * height / grid[1]
    u, v = (a.ravel() for a in np.meshgrid(u, v))
    local = np.stack([(u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -np.ones_like(u)], 1) * reach
    return np.asarray(camera["position"], float) + pm.matmul(local, camera_rotation(camera["orientation"]).T)


def robot_image_fraction(camera, robot, scene):
    """Share of the delivered image on which a robot box is the first surface."""
    if not robot:
        return 0.0
    ends = image_rays(camera)

    def first(boxes):
        "Per ray, where it first enters one of ``boxes`` (inf: none)."
        if not boxes:
            return np.full(len(ends), np.inf)
        return np.min([ray_entry(box, camera["position"], ends) for box in boxes], axis=0)

    robot_entry, scene_entry = first(robot), first(scene)
    return float((np.isfinite(robot_entry) & (robot_entry <= scene_entry)).mean())


def view_report(camera, task, robot=(), scene=(), near=None):
    """``dict(objects, clearance_m, nearest, robot_fraction)`` of one camera; a scene box named as a task object never hides it."""
    near = float(camera.get("near", DEFAULT_NEAR_M)) if near is None else near
    # A mounted camera is not hidden by the rigid assembly that carries it.
    robot = [box for box in robot if box["name"] not in camera.get("attached", ())]
    scene = list(scene)
    obstacles = robot + scene
    distances = [(box_distance(box, camera["position"]), box["name"]) for box in obstacles]
    clearance, nearest = min(distances, default=(float("inf"), None))
    objects = {}
    for name, box in task.items():
        points = box_points(box["lower"], box["upper"])
        inside, u, v, depth = in_frame(points, camera, near)
        free, hidden = line_of_sight(camera["position"], points, [o for o in obstacles if o["name"] != name])
        seen = inside & free
        objects[name] = dict(role=box["role"], centre_in_view=bool(inside[CENTRE]),
                             centre_visible=bool(seen[CENTRE]), in_frame_fraction=float(inside.mean()),
                             visible_fraction=float(seen.mean()), centre_pixel=_centre_pixel(u, v),
                             centre_depth_m=float(depth[CENTRE]), hidden_by=hidden)
    return dict(objects=objects, clearance_m=float(clearance), nearest=nearest,
                robot_fraction=robot_image_fraction(camera, robot, scene))


def object_visible(row) -> bool:
    return bool(row["centre_visible"] and row["visible_fraction"] >= MIN_VISIBLE_FRACTION)


def view_problems(report, require=("main",)) -> list:
    """Why a measured view cannot serve as a policy camera placement (empty: it can)."""
    problems = []
    if report["clearance_m"] < MIN_CLEARANCE_M:
        problems.append(f"camera {report['clearance_m']:.3f} m from {report['nearest']} "
                        f"(needs {MIN_CLEARANCE_M} m)")
    for name, row in report["objects"].items():
        if row["role"] not in require or object_visible(row):
            continue
        if not row["centre_in_view"]:
            problems.append(f"{row['role']} object {name} is outside the frame "
                            f"({row['in_frame_fraction']:.0%} of its box inside)")
        else:
            problems.append(f"{row['role']} object {name} is hidden ({row['visible_fraction']:.0%} visible; "
                            f"by {sorted(row['hidden_by'], key=row['hidden_by'].get, reverse=True)[:3]})")
    if report["robot_fraction"] > MAX_ROBOT_FRACTION:
        problems.append(f"the robot fills {report['robot_fraction']:.0%} of the image "
                        f"(limit {MAX_ROBOT_FRACTION:.0%})")
    return problems


def visible_in_any(reports, role="main") -> bool:
    """The task rule: some policy camera shows the ``role`` object(s) unobstructed."""
    names = {name for report in reports.values() for name, row in report["objects"].items() if row["role"] == role}
    return bool(names) and all(any(object_visible(report["objects"][name]) for report in reports.values())
                               for name in names)
