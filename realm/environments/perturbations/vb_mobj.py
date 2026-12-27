"""VB-MOBJ: rescale the main object's asset-frame extent per axis, anchored to the authored extent."""
from __future__ import annotations

import numpy as np

from realm.config.shared import (
    DRAWER_BBOX_CLIP,
    DRAWER_TASK_TYPES,
    MAX_VOLUME_FACTOR,
    RESCALE_MAX_TRIES,
    RESCALE_RANGE,
    TABLETOP_BBOX_CLIP,
)
from realm.environments.footprints import crossing
from realm.environments.legalize import keep_on_support
from realm.environments.perturbations._context import refuse_if_unsupported


def draw_scale_factors(rng):
    "Three scalar draws per attempt until their product is at most MAX_VOLUME_FACTOR; else the last attempt."
    for _ in range(RESCALE_MAX_TRIES):
        factors = [rng.uniform(*RESCALE_RANGE) for _ in range(3)]
        if factors[0] * factors[1] * factors[2] <= MAX_VOLUME_FACTOR:
            break
    return np.array(factors, float)


def vb_mobj(spec, rng, ctx) -> None:
    refuse_if_unsupported("VB-MOBJ", spec.task_type, ctx.unsupported,
                          "the cabinet's resize is gated as in 1.x (USDObject branch).")
    factors = draw_scale_factors(rng)
    main = spec.main_object()
    orig = main.extent
    if orig is None:
        raise ValueError(f"VB-MOBJ: main object {main.name!r} has neither bounding_box nor native_extent")

    new_bbox = np.asarray(orig, float) * factors
    if main.kind != "primitive":
        clip = DRAWER_BBOX_CLIP if spec.task_type in DRAWER_TASK_TYPES else TABLETOP_BBOX_CLIP
        new_bbox = np.clip(new_bbox, a_min=clip[0], a_max=clip[1])
        if main.native_extent is None:
            raise ValueError(f"VB-MOBJ: {main.name!r} needs native_extent to be rescaled")
    if main.fixed_base:   # mounted (the switch on its panel): scale about the centre
        main.bounding_box = [float(v) for v in new_bbox]
    else:
        crossed_before = crossing(spec, main)
        main.resize([float(v) for v in new_bbox])
        keep_on_support(spec, main, crossed_before)
    spec.notes.append(f"VB-MOBJ: factors={[round(float(f), 3) for f in factors]} bbox={main.bounding_box}")
