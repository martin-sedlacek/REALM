"""What the shared robots' env reads for its scorer: the wave's facts of a task spec and the lazily read extra objects.

The spec's facts (``rubric.WaveFacts``: roles, the articulated object, which poses and boxes a stage reads) decide what
the env's snapshot reads each step (``rubric.SharedSnapshot``); :class:`LazyReads` reads the other objects only when a
check reads them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Callable

from realm.environments.shared_scoring import ObjectFacts, RobotFacts, WaveFacts, success_sensors
from realm.environments.ladder import TaskSuccess, stage_lists

#: Task types whose articulated object is the main one (else the target), unless ``rubric.articulated`` says.
MAIN_ARTICULATED_TASK_TYPES = ("close_lid", "open_lid", "push", "turn_faucet")


def _named_extras(rub) -> list:
    "The objects a ``rubric:`` block's placements, pyramid and ``success`` predicate name, in order, once each."
    return list(dict.fromkeys([n for pl in rub.get("placements") or [] for n in pl[:2]] + (
        [rub["pyramid"]["top"], *rub["pyramid"]["bottom"]] if rub.get("pyramid") else [])
        + (TaskSuccess.of(rub).names if rub.get("success") else [])))


def stage_named(spec) -> frozenset:
    """Every object a stage predicate of the shared task ``spec`` reads: its main and target and every object its
    rubric's placements / pyramid name (the scorer's :func:`wave_facts`). Clutter substitution never touches them."""
    roles = [o["name"] for o in spec["objects"] if o["role"] in ("main", "target")]
    return frozenset(roles + _named_extras(spec.get("rubric") or {}))


def wave_facts(spec, robot: RobotFacts, objects: ObjectFacts) -> WaveFacts:
    "What a wave of the shared task ``spec`` reads: its ``rubric:`` block, roles, articulated object and stages."
    stages = stage_lists()[spec["task_type"]]
    rub = spec.get("rubric") or {}
    placement = any(s in stages for s in ("PLACE_INTO", "PLACE_ONTO"))
    main_box = placement or "HUNG" in stages or "YUBI_EVAL" in stages or any(s.startswith("LIFT") for s in stages)
    target_box = (placement or "ON_TARGET" in stages
                  or ("MOVE_CLOSE" in stages and rub.get("move_close_to") == "aabb"))
    main = next((o["name"] for o in spec["objects"] if o["role"] == "main"), None)
    target = next((o["name"] for o in spec["objects"] if o["role"] == "target"), None)
    role = rub.get("articulated", "main" if spec["task_type"] in MAIN_ARTICULATED_TASK_TYPES else "target")
    artic = {"main": main, "target": target}.get(role)
    art = objects.articulated.get(artic) or {}
    extra = _named_extras(rub)
    return WaveFacts(robot, objects, main, target, art.get("openable"), art.get("toggle"), main_box, target_box, artic,
                     tuple(n for n in extra if n not in (main, target)),
                     tuple(n for n in extra if not ((n == main and main_box) or (n == target and target_box))),
                     success_sensors(spec))


class LazyReads(Mapping):
    "``{name: read(name)}`` over ``names``, each read on first access and kept (one simulator read per step)."

    def __init__(self, names, read: Callable):
        self._names, self._read, self._values = tuple(names), read, {}

    def __getitem__(self, name):
        if name not in self._names:
            raise KeyError(name)
        if name not in self._values:
            self._values[name] = self._read(name)
        return self._values[name]

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)


def lazy_extras(wave: WaveFacts, object_pose: Callable, object_aabb: Callable, main_pose, target_pose) -> tuple:
    """The other objects' ``(poses, boxes)``, read only when a check reads them this step."""
    poses = LazyReads(wave.extra_poses, object_pose)

    def pose(name):
        return main_pose if name == wave.main else target_pose if name == wave.target else poses[name]

    return poses, LazyReads(wave.extra_boxes, lambda name: object_aabb(name, pose(name)))
