"""Scoring cases (tests/fakes/scoring_cases.py): the cheapest state satisfying each twin stage, a synthetic snapshot
scored by the one ladder through DROID's input adapter (host)."""
from __future__ import annotations

import pytest

from tests.fakes import scoring_cases as A


@pytest.mark.parametrize("case", A.CASES, ids=[f"{c.stage}:{c.state[:40]}" for c in A.CASES])
def test_case_outcome(case):
    assert case.run() is case.expect


def test_every_twin_stage_is_audited():
    from realm.environments.ladder import stage_lists

    stages = {s for t in A.TWIN_TYPES for s in stage_lists()[t]}
    assert stages <= {c.stage for c in A.CASES}
    assert set(A.cheapest(A.results())) == stages       # every stage has a credited case: its cheapest state


def test_round_container_box_corner_is_outside_the_bowl():
    "The PLACE_INTO corner case's block is outside the bowl's rim circle, entirely."
    import math

    nearest = [c - A.BLOCK[0] / 2 for c in A.CORNER]
    assert math.hypot(*nearest) > A.BOWL[0] / 2
