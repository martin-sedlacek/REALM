"""The stage side of REALM's mass rule (realm/sim/mass.py) on hand-made inputs, no pxr: a body's facts from its
colliders, the split of a body's mass over its colliders, the change count, the log line and the kept centre of
mass. The stage adapters (body_mass_facts, apply_mass_rule) are covered on synthetic stages in tests/test_mass_rule.py."""

import numpy as np
import pytest

from realm.assets.mass_rule import CLASSES, decide_body
from realm.sim.colliders.mass_properties import kept_com, mass_changed, mass_note, mass_shares, part_mass_geometry, part_weight, summarise_body


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return pts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def _part(lo, hi, key="", density=None, carrier=None):
    pts, faces = box(lo, hi)
    return key, part_mass_geometry(pts, faces), pts, density, carrier


def test_part_mass_geometry_of_a_closed_and_an_open_box():
    pts, faces = box([0, 0, 0], [0.1, 0.1, 0.1])
    g = part_mass_geometry(pts, faces)
    assert g["closed_m3"] == pytest.approx(1e-3) and g["hull_m3"] == pytest.approx(1e-3)
    assert g["solid_m3"] == pytest.approx(1e-3) and g["closed_area_m2"] == pytest.approx(0.06)
    assert g["open_area_m2"] == 0.0
    open_box = part_mass_geometry(pts, faces[2:])                    # one face missing: open
    assert open_box["closed_m3"] == 0.0 and open_box["open_area_m2"] == pytest.approx(0.05)
    assert open_box["solid_m3"] == pytest.approx(1e-3)                 # the hull stands in


def test_summarise_body_sums_groups_and_reads_authored_mass():
    blade = _part([0, 0, 0], [0.1, 0.02, 0.01], "steel", carrier=("/a", 0.2))
    handle = _part([0.2, 0, 0], [0.3, 0.02, 0.01], "wood", density=700.0, carrier=("/b", 0.1))
    facts = summarise_body([blade, handle], materials={"m_wood", "m_metal"})
    assert sorted(facts["groups"]) == ["steel", "wood"]
    assert facts["groups"]["steel"]["closed_m3"] == pytest.approx(2e-5)
    assert facts["hull_m3"] == pytest.approx(0.3 * 0.02 * 0.01)        # one hull over both colliders
    assert facts["authored_kg"] == pytest.approx(0.3)                   # every collider carries one: the sum
    assert facts["authored_density"] == 700.0 and facts["materials"] == ["m_metal", "m_wood"]
    assert facts["convex_pieces"] is False                              # two parts: no decomposition
    # the body's own mass wins; a collider without a carrier leaves the body without an authored mass
    assert summarise_body([blade, handle], authored_kg=2.0)["authored_kg"] == 2.0
    assert summarise_body([blade, _part([0.2, 0, 0], [0.3, 0.02, 0.01])])["authored_kg"] is None
    # one carrier holding two colliders counts once
    shared = [_part([0, 0, 0], [0.1, 0.1, 0.1], carrier=("/body/mass", 0.5)),
              _part([0.2, 0, 0], [0.3, 0.1, 0.1], carrier=("/body/mass", 0.5))]
    assert summarise_body(shared)["authored_kg"] == 0.5
    # the body's density only when no collider has one; same-key parts accumulate
    assert summarise_body(shared, body_density=900.0)["authored_density"] == 900.0
    assert summarise_body(shared)["groups"][""]["closed_m3"] == pytest.approx(2e-3)


def test_four_closed_hulls_are_a_convex_decomposition():
    pieces = [_part([x, 0, 0], [x + 0.01, 0.01, 0.01]) for x in (0.0, 0.02, 0.04, 0.06)]
    assert summarise_body(pieces)["convex_pieces"] is True
    assert summarise_body(pieces[:3])["convex_pieces"] is False


def _decision(groups, mass_kg, authored=None, decision="estimate", estimate=None):
    return dict(groups=groups, mass_kg=mass_kg, authored_kg=authored, decision=decision,
                estimate_kg=mass_kg if estimate is None else estimate)


def test_mass_shares_follow_the_estimate():
    blade = part_mass_geometry(*box([0, 0, 0], [0.1, 0.02, 0.01]))
    handle = part_mass_geometry(*box([0.2, 0, 0], [0.3, 0.02, 0.01]))
    d = _decision([dict(group="steel", **{"class": "steel"}, density=7850.0),
                   dict(group="wood", **{"class": "wood"}, density=700.0)], mass_kg=1.0)
    shares = mass_shares(d, [("steel", blade), ("wood", handle)])
    assert sum(shares) == pytest.approx(1.0) and shares[0] / shares[1] == pytest.approx(7850 / 700)
    # contents classes weigh by hull, for every group ("*")
    can = _decision([dict(group="*", **{"class": "liquid_filled"}, density=1000.0)], mass_kg=0.4)
    assert mass_shares(can, [("aluminium", blade), ("", handle)]) == pytest.approx([0.2, 0.2])
    assert part_weight(blade, "liquid_filled", 1000.0) == pytest.approx(blade["hull_m3"])
    assert part_weight(blade, "steel", 7850.0) == pytest.approx(7850 * 2e-5)
    # nothing weighs anything: by hull volume
    empty = dict(closed_m3=0.0, closed_area_m2=0.0, open_area_m2=0.0, solid_m3=0.0, hull_m3=0.0)
    assert mass_shares(_decision([dict(group="", **{"class": "steel"}, density=7850.0)], 1.0),
                       [("", empty), ("", empty)]) == [0.5, 0.5]


def test_mass_shares_agree_with_decide_body():
    blade = part_mass_geometry(*box([0, 0, 0], [0.1, 0.02, 0.01]))
    handle = part_mass_geometry(*box([0.2, 0, 0], [0.3, 0.02, 0.01]))
    facts = dict(groups=dict(steel=blade, wood=handle), hull_m3=6e-5, authored_kg=None, authored_density=None)
    decision = decide_body(facts, ("knife",))
    assert sum(mass_shares(decision, [("steel", blade), ("wood", handle)])) == pytest.approx(decision["mass_kg"])
    assert decision["mass_kg"] == pytest.approx((CLASSES["steel"][0] + CLASSES["wood"][0]) * 2e-5)


def test_change_count_note_and_kept_com():
    assert mass_changed(1.0, None) and mass_changed(1.0, 1.1) and not mass_changed(1.0, 1.0 + 1e-8)
    d = _decision([dict(**{"class": "steel"}), dict(**{"class": "plastic"})], 0.123456, authored=1.5, estimate=0.12)
    assert mass_note("hammer", d) == "hammer 1.5 -> 0.1235 kg (plastic+steel, estimate; estimate 0.12)"
    assert mass_note("cup", _decision([dict(**{"class": "ceramic"})], 0.3, decision="authored", authored=None)) \
        .startswith("cup none -> 0.3 kg (ceramic, authored")
    assert kept_com(["inertia_bound"], (0.0, 0.1, 0.0)) == (0.0, 0.1, 0.0)
    assert kept_com(["com_outside"], (0.0, 0.1, 0.0)) is None
    assert kept_com([], None) is None and kept_com([], (float("-inf"),) * 3) is None
