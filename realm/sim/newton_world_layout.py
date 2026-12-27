"""Shape layout that makes a slot's Newton variants structurally identical, on plain values."""
from __future__ import annotations

from collections import Counter

#: Edge of the padding shapes (m): MuJoCo refuses mesh geoms below ~1e-15 m^3; a 1 cm tetrahedron is 1.7e-7.
PAD_SIZE_M = 0.01
PAD_LABEL = "RealmShapePad"
#: Per-shape list attributes of ``newton.ModelBuilder`` (Newton 1.9) that REALM reorders with the shapes.
SHAPE_LISTS = (
    "shape_label", "shape_transform", "shape_body", "shape_flags", "shape_type", "shape_scale",
    "shape_source", "shape_color", "shape_opacity", "shape_is_solid", "shape_margin",
    "shape_material_ke", "shape_material_kd", "shape_material_kf", "shape_material_ka",
    "shape_material_mu", "shape_material_mu_static", "shape_material_restitution", "shape_material_mu_torsional",
    "shape_material_mu_rolling", "shape_material_kh", "shape_gap", "shape_collision_group",
    "shape_collision_radius", "shape_world", "shape_sdf_narrow_band_range", "shape_sdf_target_voxel_size",
    "shape_sdf_max_resolution", "shape_force_sdf", "shape_sdf_texture_format", "shape_sdf_padding",
)
#: Shape containers REALM remaps by index instead of reordering (keyed by body / pairs of shape indices).
SHAPE_REMAPPED = frozenset({"body_shapes", "shape_collision_filter_pairs"})
#: Builder fields listed as env-invariant: not per-shape data, though their length can equal the shape count.
NOT_PER_SHAPE = frozenset({"shape_world_start"})


def grown_fields(before: dict, after: dict, added: int) -> set:
    """Fields (name -> length) that grew by exactly ``added`` entries: per-shape data when ``added`` shapes went in."""
    return {name for name, length in after.items() if length - before.get(name, 0) == added}


def unclassified_shape_fields(fields) -> list:
    """The per-shape fields REALM neither reorders, remaps nor lists as env-invariant, sorted."""
    return sorted(set(fields) - set(SHAPE_LISTS) - SHAPE_REMAPPED - NOT_PER_SHAPE)


def shape_category(flags: int, geo_type: int, collide_flag: int, site_flag: int) -> tuple:
    """(geometry type, collides, site): what must agree at one position in every world."""
    return int(geo_type), bool(int(flags) & int(collide_flag)), bool(int(flags) & int(site_flag))


def uniform_layout(categories: list) -> list:
    """[(category, count)]: every category in first-appearance order, as often as in the variant with the most."""
    counts = [Counter(c) for c in categories]
    order = list(dict.fromkeys(k for c in categories for k in c))
    return [(k, max(c[k] for c in counts)) for k in order]


def layout_order(categories: list, layout: list) -> list:
    """New-to-old shape order of one variant holding ``layout``: its shapes per category in order, padding after."""
    by_category: dict = {}
    for index, category in enumerate(categories):
        by_category.setdefault(category, []).append(index)
    order, next_pad = [], len(categories)
    for category, count in layout:
        own = by_category.get(category, [])
        order += own
        order += range(next_pad, next_pad + count - len(own))
        next_pad += count - len(own)
    if sorted(order) != list(range(next_pad)):
        raise ValueError(f"shape layout {layout} does not cover the variant's {len(categories)} shapes")
    return order


def padding(categories: list, layout: list) -> list:
    """The categories to append to a variant so it holds ``layout``, in layout order."""
    have = Counter(categories)
    return [category for category, count in layout for _ in range(count - have[category])]


def variant_plan(categories: dict) -> dict:
    """``{source: (padding categories, new-to-old order)}`` for the slot's variants not already in layout order."""
    layout = uniform_layout(list(categories.values()))
    full = [category for category, count in layout for _ in range(count)]
    return {src: (padding(own, layout), layout_order(own, layout))
            for src, own in categories.items() if own != full}


def remap_pairs(pairs, old_to_new) -> list:
    return [(int(old_to_new[a]), int(old_to_new[b])) for a, b in pairs]
