"""Spawn normaliser (realm/sim/spawn_normalize.py), host math: which collider maps need a bake, primitive surfaces."""

import numpy as np
import pytest

from realm.sim.spawn_rules import needs_bake, primitive_points


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])


def test_rigid_and_per_axis_scale_are_representable():
    assert not needs_bake(np.eye(3))
    assert not needs_bake(np.diag([1.0, 2.0, 3.0]))                 # per-axis scale in the part's own frame
    assert not needs_bake(np.diag([1.0, 2.0, 3.0]) @ rot_y(45))     # scale first, then a rotation (row vectors)
    assert not needs_bake(2.0 * rot_y(30))


def test_scale_over_a_rotated_part_is_shear():
    # part rotated 45 deg under a body scaled (1, 1, 3): p_body = p R S
    assert needs_bake(rot_y(45) @ np.diag([1.0, 1.0, 3.0]))
    assert not needs_bake(rot_y(45) @ np.diag([2.0, 2.0, 2.0]))     # uniform scale commutes


def test_reflection_needs_a_bake():
    assert needs_bake(np.diag([-1.0, 1.0, 1.0]))
    assert needs_bake(rot_y(20) @ np.diag([1.0, -2.0, 1.0]))


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_round_primitives_span_their_authored_extent(axis):
    k = "XYZ".index(axis)
    for kind, length in (("Cylinder", 0.10), ("Cone", 0.10), ("Capsule", 0.10 + 2 * 0.02)):
        pts = primitive_points(kind, radius=0.02, height=0.10, axis=axis)
        extent = pts.max(0) - pts.min(0)
        assert extent[k] == pytest.approx(length)
        assert np.delete(extent, k) == pytest.approx([0.04, 0.04], abs=1e-12)
        assert np.linalg.norm(np.delete(pts, k, axis=1), axis=1).max() == pytest.approx(0.02)


def test_cube_and_sphere():
    cube = primitive_points("Cube", size=0.1)
    assert len(cube) == 8 and np.abs(cube).max() == pytest.approx(0.05)
    sphere = primitive_points("Sphere", radius=0.03)
    assert np.linalg.norm(sphere, axis=1) == pytest.approx(np.full(len(sphere), 0.03))
    assert sphere.max(0) - sphere.min(0) == pytest.approx([0.06, 0.06, 0.06], abs=1e-12)
