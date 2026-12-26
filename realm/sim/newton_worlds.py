"""Structurally identical Newton worlds for waves whose envs hold different object variants: each slot's variant
builders get one shape layout (padding added, shapes reordered, ``realm.sim.newton_world_layout`` plans it)."""

from __future__ import annotations

import functools
import importlib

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
    for attr in builder.custom_attributes.values():
        if attr.values is None:
            continue
        if attr.frequency == Model.AttributeFrequency.SHAPE:
            if isinstance(attr.values, dict):
                attr.values = {int(old_to_new[k]): v for k, v in attr.values.items()}
            else:
                attr.values = [attr.values[i] for i in order]
        if getattr(attr, "references", None) == "shape":
            remap = lambda v: int(old_to_new[v]) if isinstance(v, (int, np.integer)) and v >= 0 else v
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


def variant_groups(plan, source_builders: dict) -> list:
    """Source paths that clone to the same per-env path in different world prototypes (groups of two or more)."""
    clone_path = importlib.import_module("isaaclab.cloner.path")   # at call time: the builder edits need only Newton
    sources = clone_path.get_asset_prototype_paths(plan)
    templates, _starts = clone_path.get_world_prototype_asset_templates(plan)
    by_template: dict = {}
    for asset, template in zip(plan.topology.world_prototypes, templates):
        source = sources[asset]
        if source is not None and source in source_builders:
            group = by_template.setdefault(template, [])
            if source not in group:
                group.append(source)
    return [group for group in by_template.values() if len(group) > 1]


def newton_uniform_worlds():
    """Wrap Isaac Lab's Newton ``replicate_builder_mapping`` so each slot's variants share one shape layout; once."""
    # the module that calls replicate_builder_mapping by its global name: replicate.py on isaaclab_newton 9.1.4 and 18.x
    replicate = importlib.import_module("isaaclab_newton.cloner.replicate")
    mapping = replicate.replicate_builder_mapping
    if getattr(mapping, "_realm_uniform", False):
        return

    def replicate_uniform(builder, plan, positions, quaternions, source_builders, **kwargs):
        sites = kwargs.get("source_site_indices") or {}
        for group in variant_groups(plan, source_builders):
            structure = {src: (source_builders[src].body_count, source_builders[src].joint_count) for src in group}
            if len(set(structure.values())) > 1:   # not paddable here; Newton refuses the wave (newton_world_error)
                print(f"[realm.sim.newton_worlds] variants differ in (bodies, joints): {structure}", flush=True)
                continue
            before = {src: source_builders[src].shape_count for src in group}
            remaps = uniform_variant_shapes({src: source_builders[src] for src in group})
            for src, old_to_new in remaps.items():
                key = id(source_builders[src])
                if key in sites:
                    sites[key] = {label: [int(old_to_new[i]) for i in idx] for label, idx in sites[key].items()}
            if remaps:
                after = source_builders[group[0]].shape_count
                print(f"[realm.sim.newton_worlds] {len(group)} variants of {group[0].rsplit('/', 2)[-2]}: "
                      f"shapes {sorted(set(before.values()))} -> {after} each", flush=True)
        return mapping(builder, plan, positions, quaternions, source_builders, **kwargs)

    replicate_uniform._realm_uniform = True
    replicate.replicate_builder_mapping = replicate_uniform
