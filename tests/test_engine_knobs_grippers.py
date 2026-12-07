"""The swappable grippers' engine knobs (realm/robots/grippers.py), moved out of tests/test_engine_knobs.py: a shared
robot's module, so the DROID release cut leaves this file behind and keeps test_engine_knobs (host only)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from realm.config.engine import EngineSettings

ROOT = Path(__file__).resolve().parents[1]


def test_grippers_read_no_environment_themselves():
    "Moved from test_engine_knobs.test_engine_modules_read_no_environment_themselves (its grippers file)."
    tree = ast.parse((ROOT / "realm/robots/grippers.py").read_text())
    reads = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in ("environ", "getenv")]
    assert reads == [], reads


def test_servo_variants():
    from realm.robots.grippers import servo_parameters

    plain = {"servo": {"stall": 1.0, "speed": 2.0}}
    variants = dict(plain, servo_variants={"fast": {"speed": 4.0}})
    assert servo_parameters("g", variants, None) == {"stall": 1.0, "speed": 2.0}
    assert servo_parameters("g", variants, "fast") == {"stall": 1.0, "speed": 4.0}
    assert servo_parameters("g", plain, "fast") == {"stall": 1.0, "speed": 2.0}   # no variants: ignored
    with pytest.raises(ValueError, match="no servo variant 'slow'"):
        servo_parameters("g", variants, "slow")


def test_default_jaw_mode_is_split():
    "Moved from test_engine_knobs.test_defaults_are_the_documented_constants (its one grippers assertion)."
    from realm.robots import grippers

    s = EngineSettings()
    assert grippers.physx_jaw_mode(s) == "split" and grippers.physx_split(s)


def test_jaw_modes():
    from realm.robots import grippers

    assert not grippers.physx_split(EngineSettings(gripper_physx="mimic"))
    assert grippers.physx_split(EngineSettings(gripper_physx="free"))
