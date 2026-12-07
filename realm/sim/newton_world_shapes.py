"""Newton builder edits that give a slot's variants one shape layout: padding added, shapes reordered."""
from __future__ import annotations

import functools

import numpy as np
import warp as wp
from newton import GeoType, Mesh, Model, ModelBuilder, ShapeFlags

from realm.sim.newton_world_layout import (PAD_LABEL, PAD_SIZE_M, SHAPE_LISTS, grown_fields, remap_pairs,
                                           shape_category, unclassified_shape_fields, variant_plan)


def _field_lengths(builder) -> dict:
    return {name: len(value) for name, value in vars(builder).items()
            if isinstance(value, (list, tuple, dict, np.ndarray))}


@functools.cache
def builder_shape_fields() -> frozenset:
    """Every ``ModelBuilder`` field that one added shape grows by one entry: Newton's per-shape data, by probing."""
    probe = ModelBuilder()
    body = probe.add_body()
    before = _field_lengths(probe)
    probe.add_shape_box(body, hx=0.01, hy=0.01, hz=0.01)
    return frozenset(grown_fields(before, _field_lengths(probe), 1))


def shape_fields(builder) -> set:
    """Per-shape fields of ``builder``: the probed ones plus any ``shape_*`` list as long as its shapes."""
    n = builder.shape_count
    return set(builder_shape_fields()) | {name for name, value in vars(builder).items()
                                          if name.startswith("shape_") and isinstance(value, list) and len(value) == n}


def _permute_shapes(builder, order) -> np.ndarray:
    """Reorder ``builder``'s shapes to ``order`` (new index -> old index); old -> new index."""
    n = builder.shape_count
    old_to_new = np.empty(n, dtype=np.int64)
    old_to_new[np.asarray(order, dtype=np.int64)] = np.arange(n)
    unknown = unclassified_shape_fields(shape_fields(builder))
    if unknown:
        raise NotImplementedError(f"Newton builder has per-shape lists REALM does not reorder: {unknown}")
    for name in SHAPE_LISTS:
        values = getattr(builder, name)
        setattr(builder, name, [values[i] for i in order])
    builder.body_shapes = {body: sorted(int(old_to_new[s]) for s in shapes) for body, shapes in builder.body_shapes.items()}
    builder.shape_collision_filter_pairs = remap_pairs(builder.shape_collision_filter_pairs, old_to_new)
    for name, attr in builder.custom_attributes.items():
        if attr.values is None:
            continue
        if attr.frequency == Model.AttributeFrequency.SHAPE:
            if isinstance(attr.values, dict):
                attr.values = {int(old_to_new[k]): v for k, v in attr.values.items()}
            else:
                attr.values = [attr.values[i] for i in order]
        if getattr(attr, "references", None) == "shape":
            remap = lambda v: int(old_to_new[v]) if isinstance(v, (int, np.integer)) and v >= 0 else v  # noqa: E731
            if isinstance(attr.values, dict):
                attr.values = {k: remap(v) for k, v in attr.values.items()}
            else:
                attr.values = [remap(v) for v in attr.values]
    return old_to_new


def _add_pad(builder, body: int, category: tuple, label: str) -> int:
    geo_type, collides, site = category
    cfg = ModelBuilder.ShapeConfig(density=0.0, collision_group=0, has_shape_collision=collides,
                                   has_particle_collision=False, is_visible=False)
    if site:
        cfg.mark_as_site()
    s = PAD_SIZE_M / 2
    src, scale = None, (s, s, s)
    if geo_type in (GeoType.MESH, GeoType.CONVEX_MESH):
        e = PAD_SIZE_M
        src = Mesh(np.array([[0, 0, 0], [e, 0, 0], [0, e, 0], [0, 0, e]], dtype=np.float32) - e / 4,
                   np.array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3], dtype=np.int32))
        scale = (1.0, 1.0, 1.0)
    elif geo_type not in (GeoType.SPHERE, GeoType.BOX, GeoType.CAPSULE, GeoType.CYLINDER, GeoType.CONE,
                          GeoType.ELLIPSOID):
        raise NotImplementedError(f"cannot pad Newton shapes of type {GeoType(geo_type).name}")
    return builder.add_shape(body=body, type=geo_type, xform=wp.transform(), cfg=cfg, scale=scale, src=src,
                             label=label)


def uniform_variant_shapes(builders: dict) -> dict:
    """Give one slot's single-body variant builders one shape layout in place; {source: old -> new index} if reordered."""
    collide, site = int(ShapeFlags.COLLIDE_SHAPES), int(ShapeFlags.SITE)
    categories = {src: [shape_category(f, t, collide, site) for f, t in zip(b.shape_flags, b.shape_type)]
                  for src, b in builders.items()}
    remaps = {}
    for src, (pads, order) in variant_plan(categories).items():   # variants already in the layout: untouched
        builder = builders[src]
        bodies = sorted({int(b) for b in builder.shape_body if b >= 0})
        if len(bodies) != 1 or builder.particle_count:
            raise NotImplementedError(f"Newton slot variant {src} is not one rigid body (bodies {bodies}); "
                                      "its worlds cannot be made identical")
        for k, category in enumerate(pads):
            _add_pad(builder, bodies[0], category, f"{src}/{PAD_LABEL}_{k}")
        remaps[src] = _permute_shapes(builder, order)
    return remaps
