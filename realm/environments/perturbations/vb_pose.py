"""VB-POSE: switch dz then lateral (env y); otherwise the main's yaw (three normal draws) before its placement."""
from __future__ import annotations

import numpy as np

from realm.config.shared import (
    DISTRACTOR_MAX_DIM,
    DRAWER_TASK_TYPES,
    DRAWER_YAW_NOISE_MEAN,
    DRAWER_YAW_NOISE_STD,
    DRAWER_YAW_OFFSET_MAX,
    DRAWER_YAW_OFFSET_MIN,
    PLACEMENT_MAX_ATTEMPTS,
    SUPPORT_EDGE_MARGIN,
    SWITCH_DXY_RANGE,
    SWITCH_DZ_RANGE,
    TABLETOP_YAW_NOISE_STD,
)
from realm.environments.footprints import env_extent, fixed_obstacles, placement_region
from realm.environments.object_specs import apply_cfg_positions, object_cfgs
from realm.common.geometry import add_rotation_noise, compose_pose, euler_xyz_to_quat
from realm.common.placement import place_within


def vb_pose(spec, rng, ctx) -> None:
    workspace = getattr(ctx, "pose_workspace", None)
    if workspace is not None:
        spec.extras["pose_workspace"] = dict(workspace)
        spec.notes.append(f"VB-POSE: constrained to {workspace['robot']}'s recorded hand workspace")
    if spec.task_type == "push":
        _perturb_switch(spec, rng)
    else:
        _perturb_tabletop(spec, rng, workspace)


def _perturb_switch(spec, rng) -> None:
    delta_z = float(rng.uniform(-SWITCH_DZ_RANGE, SWITCH_DZ_RANGE))
    delta_lateral = float(rng.uniform(-SWITCH_DXY_RANGE, SWITCH_DXY_RANGE))
    main = spec.main_object()
    main.position = [main.position[0], main.position[1] + delta_lateral, main.position[2] + delta_z]
    spec.notes.append(f"VB-POSE: switch dz={delta_z:.3f} dlateral={delta_lateral:.3f}")


def _perturb_tabletop(spec, rng, workspace=None) -> None:
    main = spec.main_object()
    if spec.task_type in DRAWER_TASK_TYPES:
        noise = rng.normal(loc=np.asarray(DRAWER_YAW_NOISE_MEAN, float),
                           scale=np.asarray(DRAWER_YAW_NOISE_STD, float))
        noise = np.clip(noise, a_min=DRAWER_YAW_OFFSET_MIN, a_max=DRAWER_YAW_OFFSET_MAX)   # 1.x's offset window
        _, main.orientation = compose_pose([0, 0, 0], euler_xyz_to_quat(noise), [0, 0, 0], main.orientation)
        turned = f"yaw+={noise[2]:.3f}"
    else:
        main.orientation = add_rotation_noise(rng, main.orientation, TABLETOP_YAW_NOISE_STD)
        turned = "+ yaw noise"

    # A fixed-base main is not dropped: no edge margin for it.
    footprint = env_extent(main)
    region, support = placement_region(spec, margin=0.0 if main.fixed_base else SUPPORT_EDGE_MARGIN,
                                       grow=max(footprint[0], footprint[1]))
    if workspace is not None:
        # Clip every sampling rung, including the whole-support fallbacks.
        region = dict(region, x_min=max(region["x_min"], workspace["x_min"]),
                      x_max=min(region["x_max"], workspace["x_max"]),
                      y_min=max(region["y_min"], workspace["y_min"]),
                      y_max=min(region["y_max"], workspace["y_max"]))
        support = support.clipped(workspace["x_min"], workspace["x_max"],
                                  workspace["y_min"], workspace["y_max"])
    obstacles = fixed_obstacles(spec, support)
    movables = spec.movable_objects() + obstacles
    cfgs = object_cfgs(movables)         # env-frame footprints: the main's is the turned one
    keep = [o.name for o in spec.distractors()] + [o.name for o in obstacles]
    target = spec.target_object()
    if target is not None:
        keep.append(target.name)
    cfgs = place_within(region, cfgs, rng, main_object_names=keep,
                        max_attempts_per_object=PLACEMENT_MAX_ATTEMPTS,
                        maximum_dim=DISTRACTOR_MAX_DIM, support=support)
    apply_cfg_positions(spec, cfgs)
    what = "drawer" if spec.task_type in DRAWER_TASK_TYPES else "main"
    spec.notes.append(f"VB-POSE: {what} placed at {[round(v, 3) for v in main.position]} {turned}")
