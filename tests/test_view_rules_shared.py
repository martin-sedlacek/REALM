"""Measured robot occupancy against the checked-in robot assets of the shared robots (moved from
tests/test_view_rules.py: it names robot assets the DROID release cut does not carry)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from realm.robots import occupancy


def test_measured_occupancy_matches_the_checked_in_robot_assets():
    for name, path in (("yam", "realm/robots/yam/yam.usd"), ("yam_bimanual", "realm/robots/yam/yam_bimanual.usd"),
                       ("yam_crank_bimanual", "realm/robots/yam/yam_crank_bimanual.usd")):
        assert occupancy.load(name)["sha256"] == hashlib.sha256(Path(path).read_bytes()).hexdigest(), name
    model = occupancy.load("yam")
    poses = occupancy.link_poses(model, {}, occupancy.pose_matrix([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(poses["base_link"][:3, 3], [1.0, 2.0, 3.0])
    assert {"base_link", "frame"} <= occupancy.rigid_group(model, "base_link")
    assert "link_6" not in occupancy.rigid_group(model, "base_link")
