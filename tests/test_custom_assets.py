"""REALM's two hand-authored USD assets: the rocker switch and the drawer cabinet.

Host part (always runs):  uv run python -m pytest -q tests/test_custom_assets.py
  - the files exist and the catalogue's `custom:` section describes them consistently
    (joint names, limits, extents, Y-up correction) with the task-facing facts in the USDA doc /
    README.
pxr part (skipped unless OpenUSD is importable, which it is not in the uv venv): composes both
stages and re-measures them. The same checks run as a script-style test under an OpenUSD python:
  python tests/test_custom_assets_pxr.py   (prints PASSED / FAILED -- see that file)
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.assets.catalog import Catalog  # noqa: E402

SWITCH = PROJECT_ROOT / "custom_assets" / "realm_switch" / "switch.usda"
CABINET = PROJECT_ROOT / "custom_assets" / "impact_drawer" / "usd" / "cabinet.usd"
README = PROJECT_ROOT / "custom_assets" / "impact_drawer" / "README.md"

SWITCH_LIMIT_RAD = 0.25
SWITCH_EXTENT = [0.025, 0.06, 0.12]   # x, y, z; rocker face toward -X
SWITCH_OFFSET = [-0.0125, 0.0, 0.0]
CABINET_EXTENT_YUP = [0.4347, 0.5508, 0.6195]
CABINET_OFFSET_YUP = [0.0199, 1.1508, -0.0088]


@pytest.fixture(scope="module")
def custom():
    return Catalog.load().custom


def test_files_exist():
    assert SWITCH.is_file() and CABINET.is_file() and README.is_file()


def test_switch_usda_text_contract():
    text = SWITCH.read_text()
    assert text.startswith("#usda 1.0")
    assert 'upAxis = "Z"' in text and "metersPerUnit = 1" in text
    assert 'def PhysicsRevoluteJoint "rocker_joint"' in text
    assert 'def PhysicsFixedJoint "world_joint"' in text
    assert "PhysicsArticulationRootAPI" in text
    assert 'prepend apiSchemas = ["PhysicsDriveAPI:angular"]' in text
    assert text.count("PhysicsCollisionAPI") == 2 and text.count("PhysicsMassAPI") == 2
    assert "UsdPreviewSurface" in text
    lo = float(re.search(r"physics:lowerLimit = (-?[\d.]+)", text).group(1))
    hi = float(re.search(r"physics:upperLimit = (-?[\d.]+)", text).group(1))
    assert math.isclose(math.radians(lo), -SWITCH_LIMIT_RAD, abs_tol=1e-4)
    assert math.isclose(math.radians(hi), SWITCH_LIMIT_RAD, abs_tol=1e-4)
    assert 'physics:axis = "Y"' in text
    assert "SWITCH_TOGGLE_FRACTION" in text   # the toggle rule is documented in the asset itself


def test_switch_catalogue_entry(custom):
    e = custom["realm_switch"]
    assert e["kind"] == "usd"
    assert e["path"] == "${REALM_REPO}/custom_assets/realm_switch/switch.usda"
    assert e["fixed_base"] is True
    art = e["articulation"]
    assert art["joint"] == "rocker_joint"
    assert math.isclose(art["lower"], -SWITCH_LIMIT_RAD) and math.isclose(art["upper"], SWITCH_LIMIT_RAD)
    assert art["init_pos"] == art["lower"] and art["axis"] == "Y"
    assert e["extent"] == pytest.approx(SWITCH_EXTENT, abs=1e-4)
    assert e["origin_offset"] == pytest.approx(SWITCH_OFFSET, abs=1e-4)
    assert e["up_axis"] == "Z" and e["bodies"] == 2


def test_cabinet_catalogue_entry(custom):
    e = custom["impact_drawer"]
    assert e["kind"] == "usd"
    assert e["path"] == "${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd"
    assert e["fixed_base"] is True and e["up_axis"] == "Y"
    art = e["articulation"]
    assert art["joint"] == "drawer_joint_00" and art["lower"] == 0.0 and math.isclose(art["upper"], 0.3)
    assert e["extent"] == pytest.approx(CABINET_EXTENT_YUP, abs=1e-3)
    assert e["origin_offset"] == pytest.approx(CABINET_OFFSET_YUP, abs=1e-3)
    q = e["up_axis_fix"]   # xyzw, Y-up -> Z-up = +90 deg about X
    assert q == pytest.approx([0.7071068, 0, 0, 0.7071068], abs=1e-6)
    assert e["extent_zup"] == pytest.approx([CABINET_EXTENT_YUP[0], CABINET_EXTENT_YUP[2], CABINET_EXTENT_YUP[1]], abs=1e-4)
    assert e["origin_offset_zup"] == pytest.approx(
        [CABINET_OFFSET_YUP[0], -CABINET_OFFSET_YUP[2], CABINET_OFFSET_YUP[1]], abs=1e-4)
    assert e["joints"] == [f"drawer_joint_0{i}" for i in range(5)]
    assert e["bodies"] == 6


def test_cabinet_readme_records_the_facts():
    text = README.read_text()
    for needle in ("Y", "drawer_joint_00", "TOP", "0.704416", "0.0616284", "0.4347", "0.5508", "0.6195",
                   "0.7071068", "drawer_joint_04", "0.3"):
        assert needle in text, needle


def test_legacy_quaternion_is_yup_fix_plus_small_yaw():
    # [0.704416, 0.0616284, 0.0616284, 0.704416] (xyzw) == R_z(yaw) * R_x(+90deg) with yaw ~ 10 deg.
    import numpy as np
    x, y, z, w = 0.704416, 0.0616284, 0.0616284, 0.704416
    assert math.isclose(x * x + y * y + z * z + w * w, 1.0, abs_tol=1e-5)
    # rotate the Y axis: it must land on +Z (Y-up -> Z-up) for any yaw
    v = np.array([0.0, 1.0, 0.0])
    q = np.array([x, y, z, w])
    t = 2 * np.cross(q[:3], v)
    rot = v + w * t + np.cross(q[:3], t)
    assert np.allclose(rot, [0, 0, 1], atol=1e-5)


def test_compose_and_remeasure_with_pxr():
    """The OpenUSD half: skipped where pxr is absent (the uv venv); the container and
    tests/test_custom_assets_pxr.py run it for real."""
    pytest.importorskip("pxr", reason="OpenUSD not importable; run tests/test_custom_assets_pxr.py with a pxr python")
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
    import test_custom_assets_pxr as script
    assert script.main() == 0
