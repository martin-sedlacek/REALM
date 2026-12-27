"""Compose and re-measure REALM's custom USD assets with OpenUSD (script-style, prints a verdict).

    <python-with-pxr> -I tests/test_custom_assets_pxr.py

Needs `pxr` (pip install usd-core). The uv venv does not have it, so this is NOT collected by
pytest; tests/test_custom_assets.py covers the host-checkable half. Checks: both stages open, the
default prim carries PhysicsArticulationRootAPI, the task joints resolve with the documented
limits, every rigid body has a collider, and the measured extents equal the catalogue's `custom:`
entries. Prints `PASSED -- ...` or `FAILED -- N problem(s)`; the exit code is 1 on failure.
"""
from __future__ import annotations

import math
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)


def main() -> int:
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError:
        print("FAILED -- 1 problem(s): pxr (OpenUSD) is not importable in this interpreter")
        return 1
    from realm.assets.catalog import Catalog
    from realm.assets.usd_inspect import inspect_stage

    custom = Catalog.load().custom
    problems = []

    def check(cond, msg):
        if not cond:
            problems.append(msg)

    # ---- switch ---------------------------------------------------------------------------
    sw = custom["realm_switch"]
    sw_path = sw["path"].replace("${REALM_REPO}", PROJECT_ROOT)
    facts = inspect_stage(sw_path)
    print(f"[1] switch: {sw_path}")
    check(facts["up_axis"] == "Z" and facts["meters_per_unit"] == 1.0, "switch: not Z-up / metersPerUnit 1")
    check(facts["articulation_roots"] == ["/switch"], f"switch: articulation roots {facts['articulation_roots']}")
    check(len(facts["bodies"]) == 2, f"switch: bodies {facts['bodies']}")
    joints = {j["path"].rsplit("/", 1)[-1]: j for j in facts["joints"]}
    rj = joints.get("rocker_joint")
    check(rj is not None and rj["type"] == "PhysicsRevoluteJoint" and rj["axis"] == sw["articulation"]["axis"],
          f"switch: rocker_joint {rj} vs catalogue axis {sw['articulation']['axis']}")
    if rj:
        check(math.isclose(math.radians(rj["lower"]), sw["articulation"]["lower"], abs_tol=1e-4)
              and math.isclose(math.radians(rj["upper"]), sw["articulation"]["upper"], abs_tol=1e-4),
              f"switch: limits {rj['lower']}..{rj['upper']} deg vs catalogue {sw['articulation']}")
    wj = joints.get("world_joint")
    check(wj is not None and wj["body0"] == [] and wj["body1"] == ["/switch/base_link"], f"switch: world_joint {wj}")
    check(all(abs(a - b) < 1e-4 for a, b in zip(facts["extent"], sw["extent"])), f"switch: extent {facts['extent']} vs {sw['extent']}")
    check(all(abs(a - b) < 1e-4 for a, b in zip(facts["extent"], [0.025, 0.06, 0.12])), f"switch: extent must be [0.025, 0.06, 0.12], got {facts['extent']}")
    check(all(abs(a - b) < 1e-4 for a, b in zip(facts["origin_offset"], sw["origin_offset"])),
          f"switch: origin_offset {facts['origin_offset']} vs {sw['origin_offset']}")
    stage = Usd.Stage.Open(sw_path)
    check(not stage.GetRootLayer().GetCompositionAssetDependencies(), "switch: must be self-contained (no references)")
    for body in facts["bodies"]:
        prim = stage.GetPrimAtPath(body)
        colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        check(len(colliders) >= 1, f"switch: {body} has no collider")
        check(prim.HasAPI(UsdPhysics.MassAPI) and UsdPhysics.MassAPI(prim).GetMassAttr().Get() > 0, f"switch: {body} has no mass")
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/switch/rocker_joint"), "angular")
    check(bool(drive) and drive.GetDampingAttr().Get() > 0 and drive.GetStiffnessAttr().Get() < 0.01,
          "switch: angular drive must have small damping and ~zero stiffness")
    rocker = stage.GetPrimAtPath("/switch/rocker")
    com = UsdPhysics.MassAPI(rocker).GetCenterOfMassAttr().Get()
    check(com is not None and all(abs(c) < 1e-9 for c in com), f"switch: rocker centre of mass must sit at the pivot, got {com}")
    print(f"    extent={facts['extent']} offset={facts['origin_offset']} joints={sorted(joints)}")

    # ---- cabinet --------------------------------------------------------------------------
    cb = custom["impact_drawer"]
    cb_path = cb["path"].replace("${REALM_REPO}", PROJECT_ROOT)
    facts = inspect_stage(cb_path)
    print(f"[2] cabinet: {cb_path}")
    check(facts["up_axis"] == "Y" and facts["meters_per_unit"] == 1.0, f"cabinet: up {facts['up_axis']} mpu {facts['meters_per_unit']}")
    check(facts["default_prim"] == "/cabinet" and facts["articulation_roots"] == ["/cabinet"],
          f"cabinet: default prim {facts['default_prim']} roots {facts['articulation_roots']}")
    check(len(facts["bodies"]) == cb["bodies"], f"cabinet: {len(facts['bodies'])} bodies vs catalogue {cb['bodies']}")
    joints = {j["path"].rsplit("/", 1)[-1]: j for j in facts["joints"]}
    check(sorted(joints) == cb["joints"], f"cabinet: joints {sorted(joints)} vs {cb['joints']}")
    for name, j in joints.items():
        check(j["type"] == "PhysicsPrismaticJoint" and j["axis"] == "X" and j["lower"] == 0.0 and abs(j["upper"] - 0.3) < 1e-6,
              f"cabinet: {name} {j}")
    check(all(abs(a - b) < 1e-3 for a, b in zip(facts["extent"], cb["extent"])), f"cabinet: extent {facts['extent']} vs {cb['extent']}")
    check(all(abs(a - b) < 1e-3 for a, b in zip(facts["origin_offset"], cb["origin_offset"])),
          f"cabinet: origin_offset {facts['origin_offset']} vs {cb['origin_offset']}")
    # drawer_joint_00 must drive the TOP drawer (largest Y in the Y-up asset frame)
    stage = Usd.Stage.Open(cb_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    tops = {}
    for name, j in joints.items():
        body = stage.GetPrimAtPath(j["body1"][0])
        tops[name] = cache.ComputeWorldBound(body).ComputeAlignedRange().GetMax()[1]
    check(max(tops, key=tops.get) == cb["articulation"]["joint"], f"cabinet: top drawer is {max(tops, key=tops.get)}, catalogue says {cb['articulation']['joint']}")
    print(f"    extent={facts['extent']} offset={facts['origin_offset']} top-drawer={max(tops, key=tops.get)}")

    if problems:
        print(f"FAILED -- {len(problems)} problem(s):")
        for p in problems:
            print("   ", p)
        return 1
    print("PASSED -- switch.usda and cabinet.usd compose, their joints resolve and the catalogue extents match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
