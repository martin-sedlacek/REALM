"""P8.4.3 predicate audit (tooling/physics/predicate_audit.py): every row of the wiki's per-stage tables is a
synthetic snapshot scored by the one ladder through an engine's input adapter (host)."""
from __future__ import annotations

import pytest

from tooling.physics import predicate_audit as A


@pytest.mark.parametrize("case", A.CASES, ids=[f"{c.stage}:{c.state[:40]}" for c in A.CASES])
def test_case_outcome(case):
    assert case.run() is case.expect


def test_every_twin_stage_is_audited():
    from realm.environments.ladder import stage_lists

    stages = {s for t in A.TWIN_TYPES for s in stage_lists()[t]}
    assert stages <= {c.stage for c in A.CASES}
    assert set(A.cheapest(A.results())) == stages       # every stage has a credited case: its cheapest state


def test_every_twin_stage_names_its_thresholds_and_their_source():
    from realm.environments.ladder import stage_lists

    rows = A.threshold_rows()
    assert all(r["value"] is not None and r["source"].startswith(("1.x", "chosen")) for r in rows)
    for stage in {s for t in A.TWIN_TYPES for s in stage_lists()[t]}:
        assert any(stage in r["stages"] or (stage.startswith("LIFT") and "LIFT_*" in r["stages"]) for r in rows), stage
    page = A.release_page()
    assert "## Thresholds and their sources" in page and "`REST_SPEED_MPS` | 0.05" in page


def test_markdown_has_one_table_per_stage():
    text = A.markdown()
    assert text.count("#### ") == len({c.stage for c in A.CASES})
    assert "| question | engine | state | credited |" in text


def test_round_container_box_corner_is_outside_the_bowl():
    "The PLACE_INTO corner case's block is outside the bowl's rim circle, entirely."
    import math

    nearest = [c - A.BLOCK[0] / 2 for c in A.CORNER]
    assert math.hypot(*nearest) > A.BOWL[0] / 2
