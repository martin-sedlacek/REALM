"""CPU OpenUSD audit: every SimReady prop keeps its rigid bodies and colliders on Newton.

SimReady packages switch physics through variant sets (PhysX / Newton / MuJoCo) on their root.
Newton runs select the Newton variants (DROID: ``UsdFileCfg.variants``; shared engine:
``spawn_normalize.select_simready_variants`` below REALM's wrappers). A package whose Newton variant drops
bodies or colliders would load as a ghost, with no contacts and no contact-sensor counterpart.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from realm.assets.catalog import Catalog  # noqa: E402
from realm.sim.spawn_rules import SIMREADY_VARIANTS  # noqa: E402

CATALOG = Catalog.load()


def _physics(path, family, *, nested=False):
    """(rigid bodies, enabled colliders) of ``path`` with ``family``'s SimReady variants selected."""
    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    wanted = SIMREADY_VARIANTS[family]
    prims = list(Usd.PrimRange(root)) if nested else [root]
    for prim in prims:
        sets = prim.GetVariantSets()
        if set(wanted) <= set(sets.GetNames()):
            for name, choice in wanted.items():
                sets.GetVariantSet(name).SetVariantSelection(choice)
    bodies = colliders = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        bodies += prim.HasAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Gprim):
            colliders += UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
    return bodies, colliders


def _catalogue_paths():
    paths = [(package, CATALOG.resolve_usd(package)) for package in CATALOG._packages]
    present = [(package, path) for package, path in paths if os.path.isfile(path)]
    if not present:
        pytest.skip("SimReady catalogue not fetched (./setup.sh --assets)")
    return present


def test_every_catalogue_package_keeps_its_bodies_and_colliders_on_newton():
    present = _catalogue_paths()
    broken = []
    for package, path in present:
        entry = CATALOG.get(package)
        physx, newton = _physics(path, "physx"), _physics(path, "newton")
        if newton != physx or newton[1] == 0 or newton[0] != int(entry.bodies):
            broken.append((package, dict(physx=physx, newton=newton, catalogue_bodies=entry.bodies)))
    missing = len(CATALOG._packages) - len(present)
    assert not broken, f"{len(broken)} SimReady packages differ on Newton: {broken[:10]}"
    assert missing == 0, f"{missing} catalogue packages are not fetched"


def test_every_shared_engine_registry_asset_keeps_its_colliders_on_newton():
    """REALM's wrappers reference SimReady below their own root (``spawn_normalize.select_simready_variants``)."""
    from realm.assets.wrappers import is_built, source_usd
    from realm.paths import DATA_ROOT
    from realm.environments.task_specs import registry
    from realm.sim.wrapper_usd import wrapper_file

    entries = registry()
    paths = {}
    for key, entry in entries.items():    # the wrappers are built from their rows, in source axes
        if is_built(entry) and not entry.get("procedural") and source_usd(entry["source"], DATA_ROOT) is not None:
            paths[key] = wrapper_file(key, entry)
    if not paths:
        pytest.skip("shared-engine assets not prepared (scripts/prepare_assets.sh)")
    broken = []
    for key, path in sorted(paths.items()):
        physx, newton = _physics(path, "physx", nested=True), _physics(path, "newton", nested=True)
        if newton != physx or newton[0] == 0 or newton[1] == 0:
            broken.append((key, dict(physx=physx, newton=newton)))
    assert not broken, f"{len(broken)} registry assets differ on Newton: {broken[:10]}"
