"""One pad material per hand (realm/config/robots/grippers/pad_materials.yaml) and one finger-coupling time constant; host only."""
from __future__ import annotations

import pytest

from realm.config.engine import NEWTON_EQ_SOLREF
from realm.config.knobs import BimanualKnobs
from realm.robots import pad_materials
from tests._registered import profiles


@pytest.mark.parametrize("key", sorted(profiles()))
def test_every_shared_robot_maps_to_its_hand(key):
    robot = profiles()[key]()
    hand = pad_materials.hand(robot)
    if robot.family == "unitree":
        assert hand is None             # the official G1's hands keep their asset materials
    elif getattr(robot, "pad_hand", None):
        assert hand == robot.pad_hand and hand in pad_materials.table()   # a row kept with the robot's own config
    elif robot.gripper is not None:
        assert hand == robot.gripper.name
    elif robot.model == "yam_crank":
        assert hand == "yam_crank"                    # ABC's crank YAM: fingers of its own
    else:
        assert hand == pad_materials.FAMILY_HANDS[robot.family]


def test_one_coupling_time_constant():
    assert BimanualKnobs().newton_eq_solref == NEWTON_EQ_SOLREF == 0.004


def test_a_hand_may_carry_its_own_pad_contact():
    "YUBI's pads carry their own (softer) contact; the other hands keep the engine's."
    assert pad_materials.pad_contact("yubi") == (0.02, (0.9, 0.95, 0.001))
    for name in ("dex1", "yam", "robotiq_2f85", "specialist", "nonexistent"):
        assert pad_materials.pad_contact(name) == (None, None)
    for name, row in pad_materials.table().items():
        if "solref" in row or "solimp" in row:
            assert row["contact_source"].strip(), name


def test_colliders_authoring_their_contact_keep_it():
    "The engine's one contact skips exactly the geoms whose asset authors a mixing weight (mjc:solmix)."
    import numpy as np

    from realm.sim.newton_cfg import asset_contact_rows

    solmix = np.array([[1.0, 1000.0, 1.0, 1000.0]] * 2)
    assert asset_contact_rows(solmix).tolist() == [[False, True, False, True]] * 2
