"""The ABC ports' colours, host only.

1. scripts/build_abc_scene.py ``usd_rgb``: abc_sim's display rgba through the sRGB EOTF (IEC 61966-2-1), the linear
   values versor-tech/versor-abc-sim stores for the same abc_sim materials.
2. Every ABC task (seed layouts included) carries the real cell's tabletop as ``scene.table_rgba``.
3. ``BIMAN_LOOK=abc_sim`` (diagnostic): its table, arm and light constants are abc_sim's, and the table it draws.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.config.io import load_yaml
from realm.sim.camera_rules import srgb_to_linear
from realm.sim.scene_constants import (ABC_SIM_ARM_RGB, ABC_SIM_DOME_INTENSITY, ABC_SIM_KEY, ABC_SIM_LOOK,
                                       ABC_SIM_TABLE_RGB, LOOK_TABLE_RGB, STUDIO_TABLE, table_rgb)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABC_TASKS = PROJECT_ROOT / "realm/config/tasks/ABC"


def _build():
    spec = importlib.util.spec_from_file_location("build_abc_scene", PROJECT_ROOT / "scripts/build_abc_scene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _eotf(c):
    "IEC 61966-2-1, written out."
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


@pytest.mark.parametrize("rgba", [(0.0, 0.5, 1.0, 1.0), (0.04, 0.0405, 0.3, 0.45), (0.8, 0.204667, 0.04, 1.0)])
def test_usd_rgb_is_the_srgb_eotf_of_the_rgb(rgba):
    rgb = _build().usd_rgb(np.array(rgba))
    assert len(rgb) == 3 and all(isinstance(v, float) for v in rgb)
    np.testing.assert_allclose(rgb, [_eotf(c) for c in rgba[:3]], rtol=1e-12, atol=1e-15)


def test_usd_rgb_matches_versors_linear_abc_sim_colours():
    "versor-abc-sim's USD of abc_sim's bin (rgba 0.1 0.1 0.25) and white bottle (0.9): /World/Looks/colour_008, 005."
    usd_rgb = _build().usd_rgb
    np.testing.assert_allclose(usd_rgb((0.1, 0.1, 0.25, 1.0)), (0.010022826, 0.010022826, 0.050876088), rtol=1e-6)
    np.testing.assert_allclose(usd_rgb((0.9, 0.9, 0.9, 1.0)), (0.787412286,) * 3, rtol=1e-6)


def test_usd_rgb_clips_to_the_unit_range():
    assert _build().usd_rgb((-0.1, 1.2, 1.0)) == [0.0, 1.0, 1.0]


def _abc_task_files():
    return sorted(ABC_TASKS.glob("*.yaml")) + sorted(ABC_TASKS.glob("seeds/*.yaml"))


def test_every_abc_task_has_the_real_cells_table():
    build = _build()
    files = _abc_task_files()
    assert len(files) >= len(build.PORTS)
    for path in files:
        task = load_yaml(path.read_text())
        base = task["name"].rsplit("_s", 1)[0] if path.parent.name == "seeds" else task["name"]
        assert task["scene"]["table_rgba"] == [*build.PORTS[base]["table"], 1.0], path.name


def test_abc_sim_look_constants_are_abc_sims_rgba_in_linear():
    np.testing.assert_allclose(ABC_SIM_TABLE_RGB, srgb_to_linear(np.full(3, 0.97)), atol=5e-5)  # play_table
    np.testing.assert_allclose(ABC_SIM_ARM_RGB, srgb_to_linear(np.full(3, 0.30)), atol=5e-5)  # material "black"
    # the directional light (diffuse 0.3) over the headlight's ambient (0.4), an open upward surface's irradiance
    assert ABC_SIM_KEY["intensity"] / (math.pi * ABC_SIM_DOME_INTENSITY) == pytest.approx(0.3 / 0.4)


def test_the_abc_sim_look_is_a_knob_value():
    assert BimanualKnobs.from_env({"BIMAN_LOOK": "abc_sim"}).look == ABC_SIM_LOOK
    assert BimanualKnobs.from_env({}).look == ""


@pytest.mark.parametrize("scene, look, expected", [
    (None, "", STUDIO_TABLE["diffuse_color"]),
    ({}, "real", LOOK_TABLE_RGB),
    ({"table_rgba": [0.3564, 0.3544, 0.2788, 1.0]}, "", (0.3564, 0.3544, 0.2788)),
    ({"table_rgba": [0.3564, 0.3544, 0.2788, 1.0]}, "real", (0.3564, 0.3544, 0.2788)),
    ({"table_rgba": [0.3564, 0.3544, 0.2788, 1.0]}, ABC_SIM_LOOK, ABC_SIM_TABLE_RGB),
    (None, ABC_SIM_LOOK, ABC_SIM_TABLE_RGB),
])
def test_the_table_colour(scene, look, expected):
    assert table_rgb(scene, look) == tuple(expected)
