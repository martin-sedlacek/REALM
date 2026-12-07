"""The pad-material table against the swappable grippers (realm/robots/grippers.py), moved out of
tests/test_pad_materials.py: a shared robot's module, so the DROID release cut leaves this file behind; host only."""
from __future__ import annotations

from realm.config.knobs import BimanualKnobs
from realm.robots import pad_materials
from realm.robots.grippers import GRIPPERS
from realm.sim.step_rules import pad_mu as shared_pad_mu


def test_every_hand_has_one_sourced_material():
    table = pad_materials.table()
    assert set(table) == {"dex1", "yam", "yam_crank", "robotiq_2f85", "handheld", *GRIPPERS}
    for name, row in table.items():
        assert row["mu"] > 0 and row["source"].strip(), name
        assert row["applied"] in ("pad_materials", "asset", "engine_default"), name


def test_the_table_keeps_newtons_values():
    "The unification changes no Newton coefficient: each row is what that hand had before."
    assert pad_materials.pad_mu("dex1") == shared_pad_mu(BimanualKnobs().pad_combine) == 2.0  # the one pad rule (step_rules.pad_mu)
    assert pad_materials.pad_mu("specialist") == GRIPPERS["specialist"].pad_friction == 1.0
    assert pad_materials.pad_mu("yubi") == GRIPPERS["yubi"].pad_friction == 4.0
    assert pad_materials.pad_mu("robotiq_2f85") == 1.0      # Newton's default shape friction (no material)
    assert pad_materials.pad_mu("yam_crank") == 2.0         # the crank's pads (YamRobot.configure_articulation)
