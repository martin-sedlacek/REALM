"Twin builder: a scored object at the edge of the arm's reach is moved in, with its container, or the build fails."

import glob
import math

import numpy as np
import pytest
import yaml

bt = pytest.importorskip("tooling.twins.build_twins")

YAW0 = [0.0, 0.0, 0.0, 1.0]
TABLE = {"name": "table", "position": [0.7, 0.0, 0.4], "bounding_box": [0.8, 1.0, 0.8], "orientation": YAW0}


def obj(name, role, xy, size=(0.06, 0.06)):
    return {"name": name, "role": role, "position": [xy[0], xy[1], 0.85], "bounding_box": [*size, 0.1],
            "orientation": YAW0}


def test_objects_in_reach_stay_put():
    placed = [obj("cube", "main", (0.55, 0.1)), obj("bowl", "target", (0.6, -0.2), (0.15, 0.15))]
    before = [list(e["position"]) for e in placed]
    bt.pull_into_reach("t", placed, TABLE, {})
    assert [e["position"] for e in placed] == before


def test_far_object_moves_in_with_its_container_and_clear_of_others():
    pan = obj("pan", "immutable", (0.95, 0.0), (0.3, 0.2))
    bottle = obj("bottle", "main", (0.97, 0.0))
    lid = obj("lid", "distractor", (0.75, 0.0), (0.2, 0.2))
    placed = [pan, bottle, lid]
    bt.pull_into_reach("t", placed, TABLE, {"bottle": "pan"})
    assert math.hypot(*bottle["position"][:2]) <= bt.REACH_MAX_M
    assert np.allclose(np.subtract(bottle["position"], pan["position"]), [0.02, 0.0, 0.0])   # moved together
    assert lid["position"][:2] == [0.75, 0.0]
    assert not bt.footprints_overlap(bt.footprint_corners(pan, pad=bt.CLEARANCE_M - 1e-6), bt.footprint_corners(lid))


def test_no_room_fails_the_build():
    table = dict(TABLE, position=[0.95, 0.0, 0.4], bounding_box=[0.2, 0.2, 0.8])
    with pytest.raises(ValueError, match="fix the layout"):
        bt.pull_into_reach("t", [obj("bottle", "main", (0.95, 0.0))], table, {})


@pytest.mark.parametrize("path", sorted(glob.glob("realm/config/tasks/REALM_DROID10_TWIN/*/default.yaml")))
def test_built_twins_keep_scored_objects_in_reach(path):
    cfg = yaml.safe_load(open(path))
    for o in cfg["objects"]:
        if o["role"] in ("main", "target") and not o.get("fixed_base"):
            assert math.hypot(*o["position"][:2]) <= bt.REACH_MAX_M + 1e-6, o["name"]
