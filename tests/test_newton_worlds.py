"""Slot variants get one Newton shape layout: same count and the same (type, collides, site) at every
position in every world, real shapes first in each category. Host-side layout math only; the padding
of Newton builders is exercised on a GPU (realm.sim.newton_worlds, realm.sim.newton_world_shapes)."""

from __future__ import annotations

import pytest

from realm.sim.newton_world_layout import (NOT_PER_SHAPE, SHAPE_LISTS, SHAPE_REMAPPED, grown_fields, layout_order,
                                           padding, remap_pairs, shape_category, uniform_layout,
                                           unclassified_shape_fields)

MESH, CONVEX, SPHERE = 7, 8, 1
VIS = (MESH, False, False)          # a visual mesh
HULL = (CONVEX, True, False)        # a colliding convex piece
BALL = (SPHERE, True, False)


def expand(layout):
    return [category for category, count in layout for _ in range(count)]


def test_category_reads_the_collide_and_site_flags():
    assert shape_category(0b0011, CONVEX, 0b0010, 0b0100) == (CONVEX, True, False)
    assert shape_category(0b0001, MESH, 0b0010, 0b0100) == (MESH, False, False)
    assert shape_category(0b0100, SPHERE, 0b0010, 0b0100) == (SPHERE, False, True)


def test_layout_takes_the_most_of_each_category_in_first_seen_order():
    a = [VIS, HULL, HULL]                       # bowl variant: 1 visual, 2 pieces
    b = [VIS, VIS, HULL, HULL, HULL, HULL, BALL]
    assert uniform_layout([a, b]) == [(VIS, 2), (HULL, 4), (BALL, 1)]


@pytest.mark.parametrize("own", [
    [VIS, HULL, HULL],
    [HULL, VIS, HULL, VIS, HULL, HULL, BALL],
    [BALL],
    [],
])
def test_every_variant_ends_with_the_same_sequence(own):
    others = [[VIS, VIS, HULL, HULL, HULL, HULL, BALL], [HULL, VIS, HULL, VIS, HULL, HULL, BALL], [BALL]]
    layout = uniform_layout([own, *others])
    padded = own + padding(own, layout)
    order = layout_order(own, layout)
    assert sorted(order) == list(range(len(padded)))
    assert [padded[i] for i in order] == expand(layout)
    # real shapes first within each category, in their original order
    for category, _count in layout:
        mine = [i for i in order if padded[i] == category]
        real = [i for i in mine if i < len(own)]
        assert mine[:len(real)] == real == sorted(real)


def test_a_variant_already_in_layout_order_is_unchanged():
    own = [VIS, HULL, HULL, BALL]
    layout = uniform_layout([own, [VIS, HULL, BALL]])
    assert padding(own, layout) == []
    assert layout_order(own, layout) == [0, 1, 2, 3]


def test_layout_that_misses_a_shape_is_refused():
    with pytest.raises(ValueError, match="does not cover"):
        layout_order([VIS, HULL, HULL], [(VIS, 1), (HULL, 1)])


def test_filter_pairs_follow_the_reorder():
    old_to_new = [2, 0, 1]
    assert remap_pairs([(0, 1), (2, 0)], old_to_new) == [(2, 0), (1, 2)]


def test_fields_grown_by_the_added_shapes_are_per_shape():
    before = {"shape_body": 3, "shape_world_start": 1, "body_mass": 1, "joint_q": 0}
    after = {"shape_body": 4, "shape_world_start": 1, "body_mass": 1, "joint_q": 1, "shape_new": 1}
    assert grown_fields(before, after, 1) == {"shape_body", "joint_q", "shape_new"}
    assert grown_fields(before, after, 2) == set()


def test_every_per_shape_field_is_classified_and_an_unknown_one_is_named():
    assert "shape_material_mu_static" in SHAPE_LISTS                     # Newton 1.9
    assert not (set(SHAPE_LISTS) & (SHAPE_REMAPPED | NOT_PER_SHAPE)) and not SHAPE_REMAPPED & NOT_PER_SHAPE
    known = set(SHAPE_LISTS) | SHAPE_REMAPPED | NOT_PER_SHAPE
    assert unclassified_shape_fields(known) == []
    assert unclassified_shape_fields(known | {"shape_material_new", "shape_a"}) == ["shape_a", "shape_material_new"]
