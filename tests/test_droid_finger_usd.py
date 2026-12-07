"""DROID finger points on franka.usd, through pxr; no GPU.

Pins the premise of droid.yaml ``finger_offsets``: franka.usd's Robotiq link frames all coincide with its base_link.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from realm.robots.definition import load_definition

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

ROBOTIQ = "Robotiq_2F_85_edit/Robotiq_2F_85/"


def _bodies(path, variant=None):
    stage = Usd.Stage.CreateInMemory()
    robot = stage.DefinePrim("/Robot")
    robot.GetReferences().AddReference(path)
    if variant:
        robot.GetVariantSets().GetVariantSet("Gripper").SetVariantSelection(variant)
    cache = UsdGeom.XformCache()
    out = {}
    for p in Usd.PrimRange(robot):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            out[str(p.GetPath()).split("/", 2)[2]] = cache.GetLocalToWorldTransform(p).RemoveScaleShear()
    return out


def _in_base(bodies, base, link):
    m = bodies[link] * bodies[base].GetInverse()
    return np.array(m.ExtractTranslation()), np.array(m.ExtractRotationMatrix())


@pytest.fixture(scope="module")
def assets():
    path = load_definition("droid").expanded_usd_path()
    if not os.path.isfile(path):
        pytest.skip(f"asset not available: {path}")
    return _bodies(path, "Robotiq_2F_85")


def test_franka_robotiq_link_frames_all_sit_on_the_base(assets):
    bodies = assets
    for side in ("left", "right"):
        for link in ("inner_finger", "outer_finger", "inner_knuckle", "outer_knuckle"):
            t, r = _in_base(bodies, ROBOTIQ + "base_link", ROBOTIQ + f"{side}_{link}")
            assert np.allclose(t, 0, atol=1e-6) and np.allclose(r, np.eye(3), atol=1e-6)

