"""A51: planned reset geometry (host). The V-SC / VB-POSE placement rules and the reset-geometry audit's gate sample.

The full audit (every robot x task x kind at the census seed) is a tier-2 row:
``uv run python -m tooling.physics.reset_geometry --out tmp/p8/reset_geometry --jobs 32`` (wiki/Verification-Protocol.md).
"""
from __future__ import annotations

import numpy as np
import pytest

from tooling.physics import reset_geometry as G


def test_sat_depth_of_boxes():
    eye = np.eye(3)
    a = (np.zeros(3), eye, np.full(3, 0.5))
    assert G.sat_depth(a, (np.array([0.9, 0.0, 0.0]), eye, np.full(3, 0.5))) == pytest.approx(0.1)
    assert G.sat_depth(a, (np.array([1.2, 0.0, 0.0]), eye, np.full(3, 0.5))) == pytest.approx(-0.2)
    turned = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4), 0], [np.sin(np.pi / 4), np.cos(np.pi / 4), 0], [0, 0, 1]])
    # a diamond's corner 0.5 * sqrt(2) from its centre reaches 0.5 * sqrt(2) - 0.6 + 0.5 into the box
    assert G.sat_depth(a, (np.array([1.2, 0.0, 0.0]), turned, np.full(3, 0.5))) == pytest.approx(np.sqrt(0.5) - 0.7)


def test_a_slab_inside_an_open_box_is_contained_not_a_violation():
    crate = G.body("crate", "dynamic", [(np.zeros(3), np.eye(3), np.array([0.1, 0.15, 0.07]))], container=True)
    part = G.body("part", "dynamic", [(np.array([0.0, 0.0, -0.04]), np.eye(3), np.full(3, 0.02))])
    rows = G.pair_rows([crate, part])
    assert len(rows) == 1 and rows[0]["exception"] == "contained"


def _box(name, kind, centre, half, **flags):
    return G.body(name, kind, [(np.asarray(centre, float), np.eye(3), np.full(3, half))], **flags)


def test_fixed_scenery_is_judged_against_the_robot_and_the_table_slab():
    """A robot link at its start pose inside a fixed object, or a fixed object authored into the table slab, is a
    violation; the floor under the robot, links welded to the root and scenery among scenery bounds are not."""
    link = _box("robot:elbow", "robot", (0, 0, 0), 0.05)
    rooted = dict(_box("robot:frame", "robot", (0, 0, 0), 0.05), rooted=True)
    stand = _box("stand", "static", (0.08, 0, 0), 0.05)
    table = _box("table", "static", (0, 0, -0.1), 0.06, surface=True, exact=True)
    floor = _box("floor", "static", (0, 0, 0), 0.05, ground=True)
    chair = _box("chair", "static", (0, 0, -0.08), 0.05)
    rows = {(r["a"], r["b"]): r for r in G.pair_rows([link, stand, table, floor, chair])}
    assert rows[("robot:elbow", "stand")]["pair"] == "robot-static" and rows[("robot:elbow", "stand")]["exception"] is None
    assert rows[("table", "chair")]["pair"] == "static-static" and rows[("table", "chair")]["exception"] is None
    assert ("robot:elbow", "floor") not in rows and ("stand", "chair") not in rows
    assert not G.pair_rows([rooted, stand])
    bound = dict(stand, bound=True)   # twin scenery: its box bounds a built model
    assert G.pair_rows([link, bound])[0]["exception"] == "scenery-bound"


def test_a_robot_link_is_refined_by_its_surface_cubes():
    "A frame's box bounds mostly empty space: only its surface cubes count."
    frame = _box("robot:frame", "robot", (0, 0, 0), 0.5)
    frame.update(cells=np.array([[-0.49, 0.0, 0.0]]), cell_m=0.02)   # one post at the far side
    stand = _box("stand", "static", (0.3, 0, 0), 0.1)
    assert G.depth(frame, stand) <= 0.0 and not G.pair_rows([frame, stand])
    frame["cells"] = np.array([[0.25, 0.0, 0.0]])
    assert G.depth(frame, stand) == pytest.approx(0.06)


#: The make-check sample of the audit (~10 s): a DROID twin cell. The full run is the tier-2 row.
SAMPLE = [("twin", "DROID", "put_green_block_into_bowl", "V-SC")]


@pytest.mark.parametrize("cell", SAMPLE, ids=["/".join(c[1:]) for c in SAMPLE])
def test_reset_geometry_sample_has_no_violation(cell):
    suite, robot, task, kind = cell
    row = G.audit_cell((suite, robot, task, kind, 1234, 4))
    assert row["status"] in ("ok", "refused"), row.get("reason")
    if row["status"] == "ok":
        assert row["violations"] == 0, row["worst"]
