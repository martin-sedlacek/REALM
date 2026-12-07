"""The stage rules before the scoring package (Simulation-Truth S1-S4, S8), for the refactor-equivalence tests.

The tests that compare the one ladder with the legacy and frozen scorers (main 91ca724, 056dcf5, 0f62d46) pin the
ladder walk, holds, references and per-stage values; those references score LIFT on the main object's position and
PLACE_INTO / PLACE_ONTO on world boxes released as "not grasped". :func:`pre_package_rules` puts exactly those rules back for one test, so the
comparisons keep checking the machinery (the references threshold contact through ``predicates.contact``'s default,
the one ``CONTACT_FORCE_EPS``, as the live scorers do); the package's rules are tested in
``tests/test_scoring_package.py``.
"""
from __future__ import annotations

from realm.config.shared import CONTAINER_RIM_MARGIN, CONTAINER_WALL_MARGIN
from realm.environments import ladder
from realm.environments import predicates as P


def _lift(stage):
    thresholds = ladder.LIFT_THRESHOLDS[stage]

    def check(x, ref, r, pending):
        return P.lift_and_distance(x.main_position(), ref.require(pending).pos0, *thresholds)
    return check


def _placement(stage):
    def check(x, ref, r, pending):
        tbox, mbox = x.target_box(), x.main_box()
        lo, hi, olo = tbox[..., 0, :], tbox[..., 1, :], mbox[..., 0, :]
        centre = x.main_centre()
        mode = r.opts.get("place_check")
        rim = float(r.opts.get("rim_margin", CONTAINER_RIM_MARGIN))
        if stage == "PLACE_ONTO" or mode == "on":
            wall = CONTAINER_WALL_MARGIN if stage == "PLACE_INTO" else 0.0
            on = P.on_top_aabb(olo, centre, lo, hi, margin=wall)
            if mode == "on":
                on = on & x.supported()
            return P.placed_into(on, False, x.grasped())
        if mode == "inside":
            return P.placed_into(False, P.sunk_into(olo, centre, lo, hi, rim=rim), x.grasped())
        if mode == "seated_strict":
            return P.placed_into(False, P.seated_in(olo, centre, lo, hi, rim=rim), x.grasped())
        return P.placed_into(P.on_top_aabb(olo, centre, lo, hi), P.inside_aabb(olo, centre, lo, hi), x.grasped())
    return check


def pre_package_rules(monkeypatch) -> None:
    "Score with the rules before the scoring package for the rest of this test (see the module docstring)."
    for stage in ladder.LIFT_THRESHOLDS:
        monkeypatch.setitem(ladder.STAGE_CHECKS, stage, _lift(stage))
        monkeypatch.setitem(ladder.STAGE_INPUTS, stage, frozenset({"main"}))
    for stage in ("PLACE_INTO", "PLACE_ONTO"):
        monkeypatch.setitem(ladder.STAGE_CHECKS, stage, _placement(stage))
        monkeypatch.setitem(ladder.STAGE_INPUTS, stage, frozenset({"boxes", "contact"}))
    monkeypatch.setitem(ladder.STAGE_INPUTS, "GRASP", frozenset({"contact"}))
    monkeypatch.setattr(ladder, "PLACEMENT_GEOMETRY", {})      # placed(): the stage's own value
    monkeypatch.setattr(ladder.Scorer, "_track_motion", lambda self: None)   # no at-rest term before the package
