"""tooling/twins/recipe.yaml (what the prepare step builds the twins' assets from) is what the twin builder derives
from the twin specs: a spec edit that is not rebuilt fails here, not in a user's prepared asset root."""
from __future__ import annotations

import pytest

from tooling.twins import build_twins as bt
from tooling.twins import prepare as P

#: The drawer twins' support table is sized under the cabinet's 1.x pose, read from the cabinet USD with pxr.
NEEDS_PXR = {"open_drawer", "close_drawer"}


@pytest.mark.parametrize("task", sorted(P.load_recipe()))
def test_the_committed_recipe_is_the_builders(task):
    if task in NEEDS_PXR:
        pytest.importorskip("pxr")
    assert bt.recipes([task]) == {task: P.load_recipe()[task]}
