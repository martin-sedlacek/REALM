"""Host-side unit checks on realm/rollout.py: camera selection, gripper convention, render schedule.

`realm.rollout` is host-importable in 2.0 (numpy + scipy), so what used to need the container is a
plain pytest module now.

1. `wants_base_im_second` selects the SECOND exterior camera for the drawer task types only, and
   never when the second image is absent -- the openpi adapter resizes whatever it is handed, so
   None would be a crash, not a fallback. The task types are cross-checked against the configs.
2. `binarize_gripper` / `gripper_is_inverted`: the (0, 1) -> {1, -1} mapping per model_type.
3. `RenderSchedule`: renders when a buffer ran dry or the drift bound is hit, and nowhere else.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

from realm.sim.render_schedule import RenderSchedule
from realm.rollout import (
    DRAWER_TASK_TYPES,
    binarize_gripper,
    gripper_is_inverted,
    wants_base_im_second,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE = np.zeros((128, 128, 3), dtype=np.uint8)


def declared_task_types():
    declared = set()
    for path in sorted(PROJECT_ROOT.glob("realm/config/tasks/**/*.yaml")):   # every executable suite
        if "_legacy_1x" in path.parts:
            continue
        cfg = yaml.safe_load(path.read_text())
        if isinstance(cfg, dict) and isinstance(cfg.get("task_type"), str):
            declared.add(cfg["task_type"])
    return declared


def test_drawer_task_types_are_declared_and_complete():
    declared = declared_task_types()
    assert set(DRAWER_TASK_TYPES) <= declared, (DRAWER_TASK_TYPES, declared)
    assert {t for t in declared if "drawer" in t} == set(DRAWER_TASK_TYPES)


@pytest.mark.parametrize("task_type,second,expected", [
    ("open_drawer", IMAGE, True),
    ("close_drawer", IMAGE, True),
    ("put", IMAGE, False),
    ("push", IMAGE, False),
    ("open_drawer", None, False),       # the None guard
    ("close_drawer", None, False),
    (None, IMAGE, False),
    ("open_close_drawer", IMAGE, False),  # the 1.x bug string must select nothing
])
def test_wants_base_im_second(task_type, second, expected):
    assert bool(wants_base_im_second(task_type, second)) is expected


def test_every_declared_task_type_has_a_decision():
    for t in declared_task_types():
        assert bool(wants_base_im_second(t, IMAGE)) == (t in DRAWER_TASK_TYPES)


def test_gripper_convention():
    assert gripper_is_inverted("openpi") is True
    assert gripper_is_inverted("debug") is False
    assert gripper_is_inverted("dreamzero") is True
    with pytest.raises(NotImplementedError):
        gripper_is_inverted("not-a-model")
    assert binarize_gripper(0.9) == 1 and binarize_gripper(0.1) == -1
    assert binarize_gripper(0.9, inverted=True) == -1 and binarize_gripper(0.1, inverted=True) == 1
    assert binarize_gripper(0.5) == -1   # exactly half is "not open"


def test_render_schedule():
    s = RenderSchedule(n_pre_obs_renders=2)
    assert s.obs_is_fresh is True   # warmup rendered
    assert s.schedule(query_next=True) == (True, 2)
    assert s.obs_is_fresh is True
    # without a recorder nothing renders between queries, however long the chunk
    assert [s.schedule(False) for _ in range(40)] == [(False, 1)] * 40
    assert s.obs_is_fresh is False
    assert s.schedule(True) == (True, 2)


def test_render_schedule_recording_cadence():
    s = RenderSchedule(n_pre_obs_renders=2, record_every=4)
    # three blind steps, then the video is due a frame (one pass) on the fourth
    assert [s.schedule(False) for _ in range(3)] == [(False, 1)] * 3
    assert s.schedule(False) == (True, 1)
    assert s.obs_is_fresh is True
    assert s.schedule(False) == (False, 1)
    assert s.schedule(True) == (True, 2)   # a query resets the cadence
    assert [s.schedule(False) for _ in range(3)] == [(False, 1)] * 3
