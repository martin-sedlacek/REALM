"""Plan masses equal spawn masses on the installed shared-engine registry (container: pxr and the asset tree).

The rest of the mass rule is tests/test_mass_rule.py; these cases read the asset root, which the host guard of
tests/conftest.py removes for host files.
"""
from pathlib import Path

import pytest

pytest.importorskip("pxr")

from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from realm.assets.catalog import asset_root  # noqa: E402
from realm.environments.masses import plan_mass  # noqa: E402
from realm.environments.spec import ObjectSpec  # noqa: E402
from realm.sim.colliders import apply_mass_rule  # noqa: E402


@pytest.mark.parametrize("key,hints,scale", [
    ("kitchenware_spoon_b01", ("teaspoon", "teaspoon"), (1.0, 1.0, 1.0)),
    ("dishware_glass_wine_a01", ("wine glass", "wineglass"), (0.8, 0.8, 0.9)),
    ("food_beverage_can_b01", ("can", "can_of_soda"), (1.42, 1.42, 1.42)),
    ("food_produce_banana_b01", ("banana", "banana"), (1.1, 0.9, 1.0)),
])
def test_plan_mass_equals_spawn_mass(key, hints, scale):
    """The spawn step on the asset referenced into a stage at a spawn scale (as Isaac Lab spawns it) authors the
    mass the planner computes for the same object (realm.environments.masses.plan_mass)."""
    from realm.assets.registry import registry
    from realm.sim.wrapper_usd import wrapper_file

    root = Path(asset_root()) / "bimanual"
    if not (root / "assets/third_party").is_dir():
        pytest.skip(f"no registry sources under {root}")
    path = wrapper_file(key, registry()[key], root=root)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    prim = stage.DefinePrim("/World/envs/env_0/obj")
    prim.GetReferences().AddReference(str(path))
    xf = UsdGeom.Xformable(prim)
    xf.AddTranslateOp().Set(Gf.Vec3d(0.3, -0.2, 0.8))
    xf.AddOrientOp().Set(Gf.Quatf(0.7071068, 0.0, 0.0, 0.7071068))
    xf.AddScaleOp().Set(Gf.Vec3f(*scale))
    apply_mass_rule(prim, hints)
    spawned = sum(UsdPhysics.MassAPI(b).GetMassAttr().Get() for b in [prim] if b.HasAPI(UsdPhysics.MassAPI))
    native = [1.0, 1.0, 1.0]
    obj = ObjectSpec(name=hints[1], role="main", kind="usd", position=[0, 0, 0],
                     usd_path=f"${{REALM_ASSET_ROOT}}/bimanual/assets/objects/{key}/model.usda",
                     bounding_box=list(scale), native_extent=native, semantic_class=hints[0])
    assert plan_mass(obj) == pytest.approx(spawned, rel=1e-5)
