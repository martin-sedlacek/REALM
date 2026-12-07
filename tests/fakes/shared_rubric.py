"""The shared scorer built and fed from a fixture env, as the shared env builds and feeds it.

A fixture env is a namespace with the attributes the rubric used to read (``spec``, ``robot``, ``objects``,
``contact_cols``, ...); a frame is the dict ``Rubric._frame`` returned before the rubric stopped reading the env
(``mpos``, ``mquat``, ``mbox``, ``contact``, ``fingers``, ``openness``, ...).
"""
from __future__ import annotations

import copy

import numpy as np

from realm.environments.shared_reader import lazy_extras, wave_facts
from realm.environments.shared_scoring import ObjectFacts, PourFacts, RobotFacts, SharedSnapshot, shared_scorer
from realm.environments.ladder import WaveScorer


def rubric_of(env, cls=None):
    "``cls``: None for the live scorer (``shared_scorer``), or the frozen Rubric of tests/frozen_ladders.py."
    num_envs = env.num_envs
    origins = getattr(env, "origins", None)
    robot, objects = RobotFacts.of(env.robot), ObjectFacts(
        num_envs, articulated={name: obj.get("articulated") for name, obj in getattr(env, "objects", {}).items()},
        contact_cols=getattr(env, "contact_cols", {}), main_contact_n_target=getattr(env, "main_contact_n_target", 0),
        table_top_z=getattr(env, "table_top_z", 0.0),
        origin_z=None if origins is None else np.asarray(origins, float)[:, 2],
        pour=PourFacts.of(getattr(env, "fluid", None)), box_frames=getattr(env, "box_frames", {}),
        target_interiors=getattr(env, "target_interiors", None))
    return shared_scorer(env.spec, wave_facts(env.spec, robot, objects)) if cls is None else cls(env.spec, robot, objects)


def facts_of(rubric):
    "What the env reads for ``rubric``: the live scorer's ``WaveFacts``; the frozen Rubric kept them itself."
    return rubric.facts if isinstance(rubric, WaveScorer) else rubric


def extras_of(rubric, object_pose, object_aabb, main, target) -> tuple:
    "The other objects' lazy ``(poses, boxes)`` (``reader.lazy_extras``; the frozen Rubric's own)."
    if isinstance(rubric, WaveScorer):
        return lazy_extras(rubric.facts, object_pose, object_aabb, main, target)
    return rubric.lazy_extras(object_pose, object_aabb, main, target)


def reference_of(rubric, env) -> SharedSnapshot:
    "What ``SharedReader.reference`` reads at reset."
    fluid, r = getattr(env, "fluid", None), facts_of(rubric)
    return SharedSnapshot(main_pose=env.object_pose(r.main) if r.main else None,
                          hinge_q=env.joint_pos(r.artic, r.hinge["joint"]) if r.hinge else None,
                          fluid_counts=fluid.counts() if fluid is not None else None)


def snapshot_of(rubric, frame: dict, env=None, t: int = 0) -> SharedSnapshot:
    """What ``SharedReader.score_snapshot`` reads, from a frame dict; the other objects' poses and boxes from the fixture
    env's ``object_pose`` / ``object_aabb``."""
    r = facts_of(rubric)
    if r.hinge:   # the frame's openness is the hinge's position: fixtures open it from 0 to 1
        assert (r.hinge["closed"], r.hinge["open"]) == (0.0, 1.0)
    frame = copy.deepcopy(frame)
    main = (frame["mpos"], frame["mquat"]) if r.main else None
    target = (frame["tpos"], frame.get("tquat")) if r.target else None
    poses, boxes = extras_of(rubric, getattr(env, "object_pose", None), getattr(env, "object_aabb", None), main, target)
    pour = r.objects.pour if isinstance(rubric, WaveScorer) else r.pour
    return SharedSnapshot(
        t=t, contact=frame["contact"], fingers=frame.get("fingers", {}), main_pose=main,
        main_box=frame["mbox"] if r.reads_main_box else None, target_pose=target,
        target_box=frame["tbox"] if r.reads_target_box else None, main_contact=frame.get("main_contact"),
        fluid_counts=(frame["fluid_target"], frame["fluid_source"]) if pour is not None else None,
        hinge_q=frame["openness"] if r.hinge else None, toggle_q=frame["toggle"] if r.toggle else None,
        poses=poses, boxes=boxes)
