"""PhysX spawns registry stand-ins as their shipped SimReady packages (realm/assets/shipped.py); host only.

The pxr reads (wrapper rotation, package extent) are replaced by fixed facts; what is checked is the
mapping: same world geometry, engine keyed on the physics family actually selected, idempotent, the
plan object untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realm.assets import shipped  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from realm.sim.frames import aabb_bounds  # noqa: E402
from tests.fakes.catalog import FakeCatalog  # noqa: E402

#: The wrapper turned its source a quarter turn about z and another about x: axes permuted, signs mixed.
ROT = Rotation.from_euler("zx", [90, 90], degrees=True).as_matrix().round()


@pytest.fixture
def packages(monkeypatch):
    "Every registry stand-in wraps a package: wrapper axes = ROT @ package axes; a non-stand-in stays unknown."
    monkeypatch.delenv(shipped.SHIPPED_ENV, raising=False)
    extents = {}

    def facts(wrapper, root, size=None):
        return dict(token="${REALM_ASSET_ROOT}/simready/pkg/simready_usd/sm_pkg_01.usd", rot=ROT,
                    extent=extents[wrapper], origin_offset=[0.0, 0.0, 0.01], key=wrapper, pkg="pkg",
                    variants={}), f"{wrapper} -> pkg"

    monkeypatch.setattr(shipped, "_package_of", facts)

    def declare(plan):
        for spec in plan.env_specs:
            for obj in spec.objects:
                m = shipped.WRAPPER.search(obj.usd_path or "")
                if m:
                    extents[m.group(1)] = np.abs(ROT).T @ np.asarray(obj.native_extent, float)
        return plan

    return declare


def _plan(task="rotate_mug", perturbation="VB-POSE", num_envs=3):
    return build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", perturbation, num_envs, np.random.default_rng(1234),
                      catalog=FakeCatalog())


def test_physx_spawns_the_package_with_the_same_world_geometry(packages):
    plan = packages(_plan())
    before = plan.to_json()
    spawned = shipped.engine_plan(plan, "physx")
    assert plan.to_json() == before                                  # the plan itself is never edited
    assert spawned is not plan and spawned.run_ids == plan.run_ids
    changed = 0
    for planned, built in zip(plan.env_specs, spawned.env_specs):
        assert [o.name for o in built.objects] == [o.name for o in planned.objects]
        for old, new in zip(planned.objects, built.objects):
            if not shipped.WRAPPER.search(old.usd_path or ""):
                assert new is old                                    # primitives, catalogue packages
                continue
            changed += 1
            assert new.usd_path.endswith("simready/pkg/simready_usd/sm_pkg_01.usd") and new.kind == "usd"
            assert (new.name, new.role, new.position, new.physics) == (old.name, old.role, old.position, old.physics)
            # the geometry's world orientation: package axes through the wrapper rotation are the wrapper axes
            world = Rotation.from_quat(new.orientation).as_matrix() @ ROT.T
            assert np.allclose(world, Rotation.from_quat(old.orientation).as_matrix(), atol=1e-6)
            # the same box in the world, and the same per-axis scale of the asset
            for a, b in zip(aabb_bounds(old.position, old.extent, old.orientation),
                            aabb_bounds(new.position, new.extent, new.orientation)):
                assert np.allclose(a, b, atol=2e-5)
            assert np.allclose(np.abs(ROT).T @ np.asarray(old.scale), new.scale, rtol=1e-3)
            assert new.native_origin_offset == [0.0, 0.0, 0.01]
    assert changed >= 3
    assert shipped.engine_plan(spawned, "physx") is spawned          # idempotent: packages are left alone


def test_newton_and_the_off_switch_keep_the_registry_wrappers(packages, monkeypatch):
    plan = packages(_plan())
    assert shipped.engine_plan(plan, "newton") is plan
    assert (shipped.object_assets("physx"), shipped.object_assets("newton")) == ("shipped", "registry")
    monkeypatch.setenv(shipped.SHIPPED_ENV, "off")
    assert shipped.engine_plan(plan, "physx") is plan and shipped.object_assets("physx") == "registry"


def test_one_object_follows_engine_plan_on_both_engines_and_the_off_switch(packages, monkeypatch):
    "The shared twins take their objects through engine_object, so they honour REALM_SHIPPED_ASSETS like DROID."
    plan = packages(_plan(perturbation="Default", num_envs=1))
    objects = plan.env_specs[0].objects
    spawned = shipped.engine_plan(plan, "physx").env_specs[0].objects
    assert [shipped.engine_object(o, "physx") for o in objects] == spawned
    assert all(shipped.engine_object(o, "newton") is o for o in objects)
    monkeypatch.setenv(shipped.SHIPPED_ENV, "off")
    assert all(shipped.engine_object(o, "physx") is o for o in objects)
    twins = (Path(__file__).parents[1] / "realm/sim/shared_twins.py").read_text()
    assert "engine_object(ObjectSpec(**fields), backend.family)" in twins and "shipped_object" not in twins


def test_a_stand_in_without_a_package_or_with_another_size_is_kept(packages, monkeypatch):
    plan = packages(_plan(perturbation="Default", num_envs=1))
    monkeypatch.setattr(shipped, "_package_of", lambda wrapper, root, size=None: (None, "no package on disk"))
    assert shipped.engine_plan(plan, "physx") is plan
    monkeypatch.setattr(shipped, "_package_of", lambda wrapper, root, size=None: (
        dict(token="x.usd", rot=ROT, extent=np.array([9.0, 9.0, 9.0]), origin_offset=[0, 0, 0], key="k", pkg="p",
             variants={}), "k -> p"))
    assert shipped.engine_plan(plan, "physx") is plan                # extents disagree: not the same asset


def test_yaml_entry_and_object_spec_map_alike(packages):
    plan = packages(_plan(perturbation="Default", num_envs=1))
    obj = plan.env_specs[0].main_object()
    entry = dict(name=obj.name, role=obj.role, kind=obj.kind, usd_path=obj.usd_path, native_extent=obj.native_extent,
                 bounding_box=obj.bounding_box, position=obj.position, orientation=obj.orientation)
    new, _ = shipped.shipped_entry(entry)
    built = shipped.shipped_object(obj)
    for key in ("kind", "usd_path", "native_extent", "native_origin_offset", "bounding_box", "orientation"):
        assert new[key] == getattr(built, key)
    assert shipped.shipped_entry(dict(entry, kind="primitive"))[0] is None
