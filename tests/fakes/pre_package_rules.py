"""The stage rules before the scoring package (Simulation-Truth S1-S4, S8), for the refactor-equivalence tests.

The tests that compare the one ladder with the legacy and frozen scorers (main 91ca724, 056dcf5, 0f62d46) pin the
ladder walk, holds, references and per-stage values; those references score LIFT on the main object's position,
PLACE_INTO / PLACE_ONTO on world boxes released as "not grasped", the shared hands' GRASP without a closure term,
and shared positions at object origins. :func:`pre_package_rules` puts exactly those rules back for one test, so the
comparisons keep checking the machinery (the references threshold contact through ``predicates.contact``'s default,
the one ``CONTACT_FORCE_EPS``, as the live scorers do); the package's rules are tested in
``tests/test_scoring_package.py``.
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np

from realm.config.shared import CONTAINER_RIM_MARGIN, CONTAINER_WALL_MARGIN
from realm.environments import ladder, shared_reader
from realm.environments import predicates as P
from realm.environments.shared_scoring import LinkContactInputs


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


def _shared_hand_grasps(self, name=None):
    name = name or self.main_name
    if name not in self.grasps:
        self.grasps[name] = np.stack([P.grasping(f) for f in self._finger_contacts(name).values()], axis=1)
    return self.grasps[name]


def _shared_main_position(self):
    return self.s.main_pose[0]


def _shared_target_position(self):
    return None if self.s.target_pose is None else self.s.target_pose[0]


def _wave_facts(original):
    """``shared_reader.wave_facts`` with the main box read only for placements, HUNG and YUBI_EVAL (LIFT_* read
    positions; YUBI_EVAL, defined since, reads the main box as it always did)."""
    def wave_facts(spec, robot, objects):
        facts = original(spec, robot, objects)
        stages = ladder.stage_lists()[spec["task_type"]]
        if not facts.reads_main_box or any(s in stages for s in ("PLACE_INTO", "PLACE_ONTO", "HUNG", "YUBI_EVAL")):
            return facts
        extra = shared_reader._named_extras(spec.get("rubric") or {})
        return dataclasses.replace(facts, reads_main_box=False, extra_boxes=tuple(
            n for n in extra if not (n == facts.target and facts.reads_target_box)))
    return wave_facts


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
    monkeypatch.setattr(LinkContactInputs, "hand_grasps", _shared_hand_grasps)
    monkeypatch.setattr(LinkContactInputs, "main_position", _shared_main_position)
    monkeypatch.setattr(LinkContactInputs, "target_position", _shared_target_position)
    from tests.fakes import shared_rubric

    from realm.environments import plan_coverage

    legacy = _wave_facts(shared_reader.wave_facts)
    for consumer in (shared_reader, shared_rubric, plan_coverage):
        monkeypatch.setattr(consumer, "wave_facts", legacy)
    env_module = sys.modules.get("realm.environments.env")    # imported (torch) only by the simulator-side tests
    if env_module is not None:
        monkeypatch.setattr(env_module, "wave_facts", legacy)
