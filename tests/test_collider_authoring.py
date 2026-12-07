"""A-R9: the carcass pattern rule of tooling/physics/collider_authoring.py on plain rows (host, no pxr)."""
from __future__ import annotations

from tooling.physics import collider_authoring as C


def _row(path, gprim, api, body, under=0, under_api=0):
    return dict(path=path, type="Mesh" if gprim else "Xform", gprim=gprim, collision_api=api, body=body,
                gprims_under=under, gprims_under_with_api=under_api, approximation=None)


def test_a_collision_api_on_an_xform_whose_meshes_carry_none_is_an_orphan():
    rows = [_row("/c/base_link", False, True, "/c/base_link", under=1),
            _row("/c/drawer", False, False, "/c/drawer", under=2, under_api=2),
            _row("/c/drawer/box", True, True, "/c/drawer")]
    assert [r["path"] for r in C.orphan_collision_prims(rows)] == ["/c/base_link"]


def test_an_xform_api_beside_meshes_with_their_own_api_or_with_no_gprim_is_not_an_orphan():
    rows = [_row("/a", False, True, "/a", under=3, under_api=1),   # the meshes collide themselves
            _row("/b", False, True, "/b", under=0)]                 # nothing to resolve to
    assert C.orphan_collision_prims(rows) == []


def test_body_summary_counts_authored_prims_orphans_and_parser_shapes():
    rows = [_row("/c/base_link", False, True, "/c/base_link", under=1), _row("/c/d/box", True, True, "/c/d"),
            _row("/c/d/handle", True, True, "/c/d")]
    shapes = [dict(path="/c/d/box", body="/c/d", enabled=True), dict(path="/c/d/handle", body="/c/d", enabled=False)]
    s = C.body_summary(rows, shapes)
    assert s["/c/base_link"] == dict(collision_prims=1, orphan_prims=1, shapes=0, enabled_shapes=0)
    assert s["/c/d"] == dict(collision_prims=2, orphan_prims=0, shapes=2, enabled_shapes=1)
