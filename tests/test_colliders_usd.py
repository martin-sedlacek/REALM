"""Spawn-time collider rules on the installed shared-engine registry (container: pxr and the asset tree).

The host half of the rules is tests/test_colliders.py; these cases read ``REALM_BIMANUAL_ROOT``, which the host
guard of tests/conftest.py removes for host files.
"""
import os
from pathlib import Path

import pytest

pytest.importorskip("pxr")

from pxr import Usd  # noqa: E402

from realm.paths import host_asset_root  # noqa: E402
from realm.sim.colliders import precise_manipulated_colliders  # noqa: E402


@pytest.mark.parametrize("key,decomposed", [("food_beverage_bottledWater_c01", False), ("food_produce_banana_b01", True)])
def test_registry_assets(key, decomposed):
    root = Path(os.environ.get("REALM_BIMANUAL_ROOT", host_asset_root(os.environ) / "bimanual"))
    from realm.assets.registry import registry
    from realm.sim.wrapper_usd import wrapper_file

    if not (root / "assets/third_party").is_dir():
        pytest.skip(f"no registry sources under {root} (set REALM_BIMANUAL_ROOT to the installed asset root)")
    path = wrapper_file(key, registry()[key], root=root)
    stage = Usd.Stage.Open(str(path))
    assert (precise_manipulated_colliders(stage.GetDefaultPrim() or stage.GetPseudoRoot()) > 0) == decomposed
