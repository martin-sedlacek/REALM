"""The one engine layout, host only: every merged function equals its retired body exactly on the same inputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_the_registry_is_in_public_order():
    "The perturbation registry's order is --perturbation_id's (SUPPORTED_PERTURBATIONS)."
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.run.eval import SUPPORTED_PERTURBATIONS

    assert list(PERTURBATION_FNS) == SUPPORTED_PERTURBATIONS and len(set(PERTURBATION_FNS)) == 17


def _droid_render_533764e(rgb, augs):
    "RealmEnv._render at 533764e, one camera (a pinhole: no fisheye post), from the host copy of its RGB output on."
    from realm.environments.perturbations.v_aug import augment_frames

    images = rgb
    if images.dtype != np.uint8:
        images = np.clip(images * (255.0 if images.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    images = np.ascontiguousarray(images)
    raw = images
    return augment_frames(images, augs), raw


def test_droid_render_post_equals_the_retired_inline_chain(monkeypatch):
    "V-AUG draws on uint8 and float RGBA views."
    from realm.environments.perturbations import v_aug
    from realm.sim.camera_rules import post_process, to_uint8

    monkeypatch.setattr(v_aug, "augment_image", lambda image, sigma, alpha: np.clip(   # cv2 is not a host dependency
        np.asarray(image, np.float32)[..., :3] * alpha + sigma, 0, 255).astype(np.uint8))
    rng = np.random.default_rng(3)
    for kind in ("uint8", "unit_float", "byte_float"):
        rgba = {"uint8": rng.integers(0, 256, (3, 240, 320, 4), dtype=np.uint8),
                "unit_float": rng.random((3, 240, 320, 4), dtype=np.float32),
                "byte_float": rng.random((3, 240, 320, 4), dtype=np.float32) * 300}[kind]
        for augs in ([None] * 3, [v_aug.draw_image_aug(rng), None, v_aug.draw_image_aug(rng)]):
            images = np.ascontiguousarray(to_uint8(rgba[..., :3]))
            delivered, raw = post_process(images, augs=augs)
            want, want_raw = _droid_render_533764e(rgba[..., :3].copy(), augs)
            assert _same(delivered, want) and _same(raw, want_raw)


#: config/tasks/task_progressions.yaml at 533764e (the DROID file), in its order: the DROID ladders.
DROID_LADDERS_533764E = {
    "put": ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_INTO"],
    "pick": ["REACH", "GRASP", "LIFT_LARGE"],
    "rotate": ["REACH", "GRASP", "ROTATED"],
    "push": ["REACH", "TOUCH", "TOGGLED_ON"],
    "stack": ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_ONTO"],
    "open_drawer": ["REACH", "TOUCH_AND_MOVE_JOINT", "OPEN_JOINT_SMALL", "OPEN_JOINT_LARGE", "OPEN_JOINT_FULL"],
    "close_drawer": ["REACH", "TOUCH_AND_MOVE_JOINT", "CLOSE_JOINT_SMALL", "CLOSE_JOINT_LARGE", "CLOSE_JOINT_FULL"],
    "pour": ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "POUR"],
    "turn_faucet": ["REACH", "TOUCH_AND_MOVE_JOINT", "MOVE_JOINT_SMALL", "MOVE_JOINT_LARGE", "MOVE_JOINT_FULL"],
}


def test_droid_ladders_of_the_one_table_are_the_retired_droid_file():
    from realm.environments.ladder import unexecutable
    from realm.environments.scoring import DROID_TASK_TYPES, DroidInputs, droid_ladders
    from realm.environments.env_logic import task_progressions
    from realm.environments.ladder import load_task_progressions

    table = load_task_progressions()
    assert {k: list(v) for k, v in task_progressions().items()} == DROID_LADDERS_533764E
    assert list(task_progressions()) == list(DROID_LADDERS_533764E)
    assert {k: list(v) for k, v in droid_ladders(table).items()} == DROID_LADDERS_533764E
    # the table holds DROID's task types only, every one scorable from the DROID inputs
    scorable = {task for task, stages in table.items() if not unexecutable(task, stages, DroidInputs.PROVIDES)}
    assert scorable == DROID_TASK_TYPES == set(table)


def test_droid_plan_context_gets_the_retired_ladders(monkeypatch):
    from realm.environments import planner

    contexts = []

    def recording(**fields):
        contexts.append(fields["task_progressions"])
        return planner_context(**fields)

    planner_context = planner.PlanContext
    monkeypatch.setattr(planner, "PlanContext", recording)
    planner.build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "Default", 2, np.random.default_rng(0),
                       robot="DROID", control="joint")
    assert contexts == [DROID_LADDERS_533764E] and list(contexts[0]) == list(DROID_LADDERS_533764E)
