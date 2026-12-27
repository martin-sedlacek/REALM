"""V-VIEW: the external cameras take the calibrated camera pair of one real DROID episode; drawers pinned."""
from __future__ import annotations

import numpy as np

from realm.common import plan_math as pm
from realm.config.shared import DRAWER_TASK_TYPES, DRAWER_V_VIEW_KEYS, V_VIEW_MAX_ROLL_DEG
from realm.environments import view_rules, view_setup
from realm.environments.stream_preflight import UnsupportedCell
from realm.common.geometry import camera_pose_in_env

#: Draws before a cell is refused: 64 misses put the admissible share under 4.6 % at 95 % confidence.
V_VIEW_TRIES = 64

POOL_PREFIX = "droid_realm_"
CAM1, CAM2 = "_cam1", "_cam2"
#: ``{id(table): (table, pool)}``: the pool of the last extrinsics table seen.
_POOLS: dict = {}


def camera_roll_deg(rot_xyzw) -> np.ndarray:
    """Roll (deg) of cameras ``rot_xyzw`` (N, 4) in a z-up frame; USD axes -Z forward, +X right; 0 when vertical."""
    x, y, z, w = np.asarray(rot_xyzw, float).reshape(-1, 4).T
    right_z = 2.0 * (x * z - w * y)                      # z component of the camera's +X axis
    forward_z = -(1.0 - 2.0 * (x * x + y * y))           # z component of the camera's -Z axis
    horizontal = np.sqrt(np.clip(1.0 - forward_z ** 2, 0.0, None))
    ratio = np.divide(right_z, horizontal, out=np.zeros_like(right_z), where=horizontal > 1e-9)
    return np.degrees(pm.arcsin(np.clip(ratio, -1.0, 1.0)))


def droid_pool(extrinsics: dict) -> tuple:
    """Episode stems with both cameras level within V_VIEW_MAX_ROLL_DEG, in table order; cached per table."""
    key = id(extrinsics)
    if key not in _POOLS or _POOLS[key][0] is not extrinsics:
        stems = [name[:-len(CAM1)] for name in extrinsics
                 if name.startswith(POOL_PREFIX) and name.endswith(CAM1) and name[:-len(CAM1)] + CAM2 in extrinsics]
        if stems:
            roll = np.abs(camera_roll_deg([extrinsics[stem + cam]["rot"] for stem in stems for cam in (CAM1, CAM2)]))
            level = roll.reshape(-1, 2).max(axis=1) <= V_VIEW_MAX_ROLL_DEG
            stems = [stem for stem, keep in zip(stems, level) if keep]
        _POOLS.clear()
        _POOLS[key] = (extrinsics, tuple(stems))
    return _POOLS[key][1]


def admissible(spec, poses, rig, scene=None) -> list:
    """Why ``poses`` [(position, xyzw OpenGL), ...] cannot be this plan's views for ``rig``; empty when they can."""
    task, solid = scene or view_setup.scene_boxes(spec)
    problems = []
    for position, orientation in poses:
        report = view_rules.view_report(view_setup.posed(rig["camera"], position, orientation),
                                        task, rig["robot"], solid)
        problems += view_rules.view_problems(report)
    return problems


def v_view(spec, rng, ctx) -> None:
    extrinsics = ctx.camera_extrinsics
    external = [c for c in spec.cameras if not c.is_wrist]
    if len(external) > 2:
        raise ValueError(f"V-VIEW pairs two DROID cameras; {spec.task} has {len(external)} external cameras")
    if spec.task_type in DRAWER_TASK_TYPES:
        names = DRAWER_V_VIEW_KEYS
    else:
        pool = droid_pool(extrinsics)
        if not pool:
            raise ValueError("V-VIEW found no droid_realm_* episode pair in camera_extrinsics.yaml")
        rig = ctx.view_rig or view_setup.droid_rig(spec, ctx.full_res)
        scene = view_setup.scene_boxes(spec)

        def problems(stem):
            poses = [camera_pose_in_env(extrinsics[stem + cam]["pos"], extrinsics[stem + cam]["rot"], spec.robot)
                     for _, cam in zip(external, (CAM1, CAM2))]
            return admissible(spec, poses, rig, scene)

        rejected, found = 0, None
        # Redrawn from the same stream: an admissible first draw consumes exactly one draw.
        for _ in range(V_VIEW_TRIES):
            stem = pool[int(rng.integers(len(pool)))]
            found = problems(stem)
            if not found:
                break
            rejected += 1
        else:
            raise UnsupportedCell(f"V-VIEW: {V_VIEW_TRIES} drawn DROID camera placements in a row do not show "
                                  f"{spec.task} to {rig.get('viewer', 'DROID')} (last: {'; '.join(found)})")
        if rejected:
            spec.notes.append(f"redrawn V-VIEW: {rejected} drawn placement(s) did not show the task")
        names = (stem + CAM1, stem + CAM2)
    for cam, name in zip(external, names):
        cam.position, cam.orientation = camera_pose_in_env(extrinsics[name]["pos"], extrinsics[name]["rot"], spec.robot)
        spec.notes.append(f"V-VIEW: {cam.name} <- {name}")
