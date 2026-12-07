"""Knob groups and the registry's import boundary (host only)."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from pathlib import Path
import subprocess
import sys

import pytest

from realm.config.knobs import BimanualKnobs, DebugKnobs, PlanKnobs, RenderKnobs, RobotKnobs

GROUPS = (PlanKnobs, RobotKnobs, RenderKnobs, DebugKnobs)


def test_groups_partition_the_flat_knobs():
    names = [f.name for group in GROUPS for f in fields(group)]
    assert len(names) == len(set(names)) == 41
    assert set(names) == {f.name for f in fields(BimanualKnobs)}
    assert {f.name for f in fields(PlanKnobs)} == {"asset_swap", "artic_scale", "object_scale", "block_size"}


def test_group_views_and_isinstance():
    knobs = BimanualKnobs(block_size=0.04, look="real", rubric_trace=5, torso_pitch=0.1)
    assert all(isinstance(knobs, group) for group in GROUPS)
    assert knobs.plan == PlanKnobs(block_size=0.04)
    assert knobs.render == RenderKnobs(look="real")
    assert knobs.debug == DebugKnobs(rubric_trace=5)
    assert knobs.robot == RobotKnobs(torso_pitch=0.1)
    merged = {**knobs.plan.as_dict(), **knobs.robot.as_dict(), **knobs.render.as_dict(), **knobs.debug.as_dict()}
    assert merged == knobs.as_dict()
    with pytest.raises(FrozenInstanceError):
        knobs.plan.block_size = 1.0


def test_group_from_env_reads_only_its_fields():
    environ = {"BIMAN_BLOCK_SIZE": "0.03", "BIMAN_LOOK_GAIN_HEAD": "1,2,3", "BIMAN_RUBRIC_TRACE": "5",
               "BIMAN_PHYS_AUDIT": "1", "BIMAN_GRASP_TRACE": "3",   # retired: not read
               "BIMAN_EXPERT_SPEED": "2", "BIMAN_ASSET_SWAP": ""}
    assert PlanKnobs.from_env(environ) == PlanKnobs(block_size=0.03)
    assert RenderKnobs.from_env(environ).look_gain_head == (1.0, 2.0, 3.0)
    assert DebugKnobs.from_env(environ) == DebugKnobs(rubric_trace=5)
    assert RobotKnobs.from_env(environ) == RobotKnobs(expert_speed=2.0)
    flat = BimanualKnobs.from_env(environ)
    assert flat.plan == PlanKnobs.from_env(environ) and flat.robot == RobotKnobs.from_env(environ)
    assert RenderKnobs(head_k=[1, 2, 3, 4]).head_k == (1, 2, 3, 4)


def _spec(*objects):
    return dict(name="t", objects=[dict(orientation_torso_xyzw=[0, 0, 0, 1], **o) for o in objects])


def test_assets_do_not_import_environments():
    code = "import sys, realm.assets.registry_fetch; print(any(m.startswith('realm.environments') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "False", out.stderr
