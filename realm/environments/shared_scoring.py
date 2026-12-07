"""The shared (G1 / G1D / G1_unitree / YAM) engine's scoring: its snapshot, the hands' input adapter, its scorer.

The ladder, its checks and the per-env reference are the one implementation of ``realm.environments.ladder``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from realm.environments import interior as I
from realm.environments import predicates as P
from realm.environments.ladder import (
    POUR_MIN_FRACTION,
    POUR_MIN_PARTICLES,
    Inputs,
    TaskSuccess,
    WaveScorer,
    stage_lists,
    task_rules,
    unexecutable,
)
from realm.geometry import quat_mul_wxyz, quat_to_matrix_wxyz

#: The scene key of an object's own contact sensor on its ``rubric.success`` target (:func:`success_sensors`).
SUCCESS_SENSOR_KEY = "contact_on_{}"


def success_sensors(spec) -> dict:
    """{object: target}: the ``rubric.success`` entries whose ``target_contact`` the scene gives the object its own
    contact sensor for (``SUCCESS_SENSOR_KEY``); the main object on the task's target reads ``contact_main``."""
    success = TaskSuccess.of(spec.get("rubric") or {})
    if success is None:
        return {}
    main = next((o["name"] for o in spec["objects"] if o["role"] == "main"), None)
    target = next((o["name"] for o in spec["objects"] if o["role"] == "target"), None)
    return {name: on for name, on in success.contacts().items() if (name, on) != (main, target)}


@dataclass(frozen=True)
class RobotFacts:
    """What the rubric knows of the robot: its control rate (Hz), the hand links a grasp needs, the trace interval and
    each hand's finger joint positions open and closed ({side: (q, ...)}, ``Manipulator.finger_joints`` order): the
    closure a grasp needs."""
    control_hz: float
    grasp_fingers: Mapping       # {side: [[link, ...] per finger]}
    rubric_trace: int = 0
    finger_open: Mapping = field(default_factory=dict)
    finger_closed: Mapping = field(default_factory=dict)

    @classmethod
    def of(cls, robot) -> RobotFacts:
        "Of a ``Manipulator`` (its finger positions are required members; a stand-in without them scores no grasp)."
        return cls(robot.control_hz, robot.grasp_fingers, robot.knobs.rubric_trace,
                   dict(getattr(robot, "finger_open_positions", {})), dict(getattr(robot, "finger_closed_positions", {})))


@dataclass(frozen=True)
class PourFacts:
    "A pour's particles per env and how many must land in the target (None: REALM's PBD-liquid threshold)."
    n: int
    min_in_target: Optional[int] = None

    @classmethod
    def of(cls, fluid) -> Optional[PourFacts]:
        "Of a ``Fluid`` / ``SolidPour`` (None: no pour)."
        return None if fluid is None else cls(fluid.n, getattr(fluid, "min_in_target", None))


@dataclass(frozen=True)
class ObjectFacts:
    """What the rubric knows of the built scene; the table top and origin heights are env frame, m."""
    num_envs: int
    articulated: Mapping = field(default_factory=dict)
    contact_cols: Mapping = field(default_factory=dict)
    main_contact_n_target: int = 0
    table_top_z: float = 0.0
    origin_z: Optional[np.ndarray] = None
    pour: Optional[PourFacts] = None
    #: {name: (centre (3,), root_quat wxyz (4,))}: the object's box centre in its root frame and its root link's
    #: rotation in the box frame (articulated objects; identity otherwise): where a position is read (P8 S8).
    box_frames: Mapping = field(default_factory=dict)
    #: The target's ``interior.Interior`` per env (PLACE_INTO, the placements' support); None: not given.
    target_interiors: Optional[tuple] = None


@dataclass(frozen=True)
class SharedSnapshot:
    """One control step of N envs, world frame, quaternions wxyz (pos (N, 3), quat (N, 4); boxes (N, 2, 3))."""
    t: int = 0
    contact: Mapping = field(default_factory=dict)
    fingers: Mapping = field(default_factory=dict)
    main_pose: Optional[tuple] = None
    main_box: Optional[np.ndarray] = None
    target_pose: Optional[tuple] = None
    target_box: Optional[np.ndarray] = None
    main_contact: Optional[np.ndarray] = None
    fluid_counts: Optional[tuple] = None
    hinge_q: Optional[np.ndarray] = None
    toggle_q: Optional[np.ndarray] = None
    poses: Mapping = field(default_factory=dict)
    boxes: Mapping = field(default_factory=dict)
    supports: Mapping = field(default_factory=dict)   # {object: (N,) its own sensor on its target} (success_sensors)
    #: {side: (N, J) the hand's finger joint positions, ``Manipulator.finger_joints`` order}.
    finger_q: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class WaveFacts:
    """What :class:`LinkContactInputs` and the env's reader read of a wave besides the snapshot: the robot, the scene,
    the task's objects and which of their poses / boxes a stage reads (``bimanual.reader.wave_facts`` of a spec)."""
    robot: RobotFacts
    objects: ObjectFacts
    main: Optional[str] = None
    target: Optional[str] = None
    hinge: Optional[Mapping] = None
    toggle: Optional[Mapping] = None
    reads_main_box: bool = False
    reads_target_box: bool = False
    artic: Optional[str] = None
    #: Other objects whose pose / box the snapshot carries (the placements', the pyramid's and the success's).
    extra_poses: tuple = ()
    extra_boxes: tuple = ()
    #: {object: target} read from the object's own sensor (``SUCCESS_SENSOR_KEY``) for ``rubric.success``.
    success_sensors: Mapping = field(default_factory=dict)

    @property
    def provides(self) -> frozenset:
        """The input groups the wave gives: always hands (and their closure), objects, boxes and the target's frame; the
        joint, switch and pour if built."""
        return frozenset({"contact", "hands", "fingers", "main", "target", "boxes", "named", "support", "table",
                          "closure", "frame",
                          *(["openness"] if self.hinge else []), *(["switch"] if self.toggle else []),
                          *(["fluid"] if self.objects.pour is not None else [])})


class LinkContactInputs(Inputs):
    """The ladder's inputs from a :class:`SharedSnapshot`: hands whose links carry contact sensors.

    Touch is any hand link's contact flag on the object's sensor columns; a hand grasps when each of its fingers
    (``RobotFacts.grasp_fingers``: links per finger) has a link in contact and its finger joints are closed past
    ``FINGER_CLOSURE_FACTOR`` (DROID's closure term). The main and target positions are box centres (the root pose
    carried by ``ObjectFacts.box_frames``; DROID's), other objects' their origins; boxes the geometry's AABBs (world
    frame), quaternions arrive wxyz. Each value is computed on first use and kept."""

    def __init__(self, snapshot: SharedSnapshot, wave: WaveFacts):
        self.s, self.wave = snapshot, wave
        self.num_envs = wave.objects.num_envs
        self.main_name, self.target_name = wave.main, wave.target
        self.contact = dict(snapshot.contact)
        self.fingers = {side: list(points) for side, points in snapshot.fingers.items()}
        self.grasps, self._touches, self._kept = {}, {}, {}

    @property
    def PROVIDES(self):  # noqa: N802 - the Inputs attribute, per wave here
        return self.wave.provides

    def _keep(self, key, compute):
        if key not in self._kept:
            self._kept[key] = compute()
        return self._kept[key]

    def _finger_contacts(self, name):
        "{side: (N, F) each finger of the hand touching ``name``}."
        cols, contact = self.wave.objects.contact_cols[name], self.contact
        return {side: np.stack([np.logical_or.reduce([contact[ln][:, cols].any(axis=1) for ln in finger])
                                for finger in fingers], axis=-1)
                for side, fingers in self.wave.robot.grasp_fingers.items()}

    def hand_grasps(self, name=None):
        name = name or self.main_name
        if name not in self.grasps:
            closure = self.hand_closures()
            self.grasps[name] = np.stack([P.grasping(f, True, closure[:, k])
                                          for k, f in enumerate(self._finger_contacts(name).values())], axis=1)
        return self.grasps[name]

    def hand_closures(self):
        "(N, H) each hand's mean finger-joint closure, 0 open, 1 closed (``RobotFacts`` finger positions)."
        robot = self.wave.robot
        if not robot.finger_open or not self.s.finger_q:
            raise NotImplementedError("LinkContactInputs: no finger joint positions (RobotFacts.finger_open, "
                                      "SharedSnapshot.finger_q)")
        return self._keep("hand_closures", lambda: np.stack([
            np.mean(P.finger_closure(self.s.finger_q[side], np.asarray(robot.finger_open[side], float),
                                     np.asarray(robot.finger_closed[side], float)), axis=-1)
            for side in robot.grasp_fingers], axis=1))

    def _box_frame(self, name, pose):
        """((N, 3) box centre, (N, 4) box orientation wxyz) of ``name`` at its root ``pose``: the root pose carried by
        ``ObjectFacts.box_frames`` (the root link's turn in the box frame undone)."""
        frames = self.wave.objects.box_frames
        if name not in frames:
            raise NotImplementedError(f"LinkContactInputs: no box frame of {name!r} (ObjectFacts.box_frames)")
        centre, root_quat = frames[name]
        q = np.moveaxis(np.asarray(pose[1], float), -1, 0)
        w, x, y, z = (float(v) for v in root_quat)
        box_quat = np.stack(quat_mul_wxyz(q, (w, -x, -y, -z)), axis=-1)
        return pose[0] + quat_to_matrix_wxyz(pose[1]) @ np.asarray(centre, float), box_quat

    def target_frame(self):
        centre, quat = self._keep("target_frame", lambda: self._box_frame(self.target_name, self.s.target_pose))
        return centre, P.wxyz_to_xyzw(quat)

    def target_interior(self):
        if self.wave.objects.target_interiors is None:
            raise NotImplementedError("LinkContactInputs: no target interiors (ObjectFacts.target_interiors)")
        return self._keep("target_interior", lambda: I.stack(self.wave.objects.target_interiors))

    def target_rest(self):
        if self.wave.objects.target_interiors is None:
            raise NotImplementedError("LinkContactInputs: no target interiors (ObjectFacts.target_interiors)")
        return self._keep("target_rest", lambda: I.rests(self.wave.objects.target_interiors))

    def grasped(self, name=None):
        return self.hand_grasps(name).any(axis=-1)

    def finger_touching(self, name=None):
        "Some finger link (``RobotFacts.grasp_fingers``) of some hand in contact with ``name``."
        name = name or self.main_name
        cols, contact = self.wave.objects.contact_cols[name], self.contact
        return np.logical_or.reduce([contact[ln][:, cols].any(axis=1) for fingers in self.wave.robot.grasp_fingers.values()
                                     for finger in fingers for ln in finger])

    def touching(self, name=None):
        name = name or self.main_name
        if name not in self._touches:
            cols = self.wave.objects.contact_cols[name]
            self._touches[name] = np.logical_or.reduce([force[:, cols].any(axis=1) for force in self.contact.values()])
        return self._touches[name]

    def finger_points(self):
        "(N, K, 3): the first two tracked links of every hand."
        return self._keep("finger_points", lambda: np.stack([f for fs in self.fingers.values() for f in fs], axis=-2))

    def main_position(self):
        return self._keep("main_position", lambda: self._box_frame(self.main_name, self.s.main_pose)[0])

    def main_quat(self):
        return self._keep("main_quat", lambda: P.wxyz_to_xyzw(self.s.main_pose[1]))

    def target_position(self):
        if self.s.target_pose is None:
            return None
        return self.target_frame()[0]

    def main_box(self):
        if not self.wave.reads_main_box:
            raise KeyError("main box: no stage of this task reads it")
        return self.s.main_box

    def main_bottom(self):
        if not self.wave.reads_main_box or self.s.main_box is None:
            return None
        return self.s.main_box[..., 0, 2]

    def target_box(self):
        if not self.wave.reads_target_box:
            raise KeyError("target box: no stage of this task reads it")
        return self.s.target_box

    def _pose(self, name):
        if name == self.main_name:
            return self.s.main_pose
        if name == self.target_name:
            return self.s.target_pose
        return self.s.poses[name]

    def position(self, name):
        return self._pose(name)[0]

    def rotation(self, name):
        return self._keep(("rotation", name), lambda: quat_to_matrix_wxyz(self._pose(name)[1]))

    def box(self, name):
        if name == self.main_name and self.wave.reads_main_box:
            return self.s.main_box
        if name == self.target_name and self.wave.reads_target_box:
            return self.s.target_box
        return self.s.boxes[name]

    def supported(self):
        "The main object's contact sensor touches the target (place_check: on; HUNG)."
        contact = self.s.main_contact
        if contact is None:
            return np.zeros(self.num_envs, bool)
        return contact[:, : self.wave.objects.main_contact_n_target].any(axis=-1)

    def touches_target(self, name):
        "Object ``name``'s own sensor touches its ``rubric.success`` target (:func:`success_sensors`; else ``supported``)."
        if name in self.s.supports:
            return self.s.supports[name]
        if name != self.main_name:
            raise KeyError(f"{name}: no contact sensor on its success target")
        return self.supported()

    def table_height(self):
        return self.wave.objects.table_top_z + self.wave.objects.origin_z

    def openness(self):
        hinge = self.wave.hinge
        return self._keep("openness", lambda: P.joint_fraction(self.s.hinge_q, hinge["closed"], hinge["open"]))

    def switch(self):
        toggle = self.wave.toggle  # `on_below`: a button pressed toward its lower limit (a lamp's top button)
        below = "on_below" in toggle
        return self.s.toggle_q, toggle["on_below"] if below else toggle["on_above"], below

    def fluid(self):
        return self.s.fluid_counts

    def pour_need(self):
        "Balls/particles needed in the target: any one foam ball; for PBD liquid REALM's particle threshold."
        pour = self.wave.objects.pour
        need = pour.min_in_target
        return need if need is not None else max(min(POUR_MIN_PARTICLES, pour.n), POUR_MIN_FRACTION * pour.n)


def shared_scorer(task_spec, wave: WaveFacts, *, timings=None) -> WaveScorer:
    """A shared-engine wave's scorer: one group, :func:`ladder.task_rules` of the spec's ``rubric:`` block, the hands'
    :class:`LinkContactInputs` on ``wave`` (its ``facts``). Refuses a task no check can score."""
    task_type = task_spec["task_type"]
    stages = list(stage_lists()[task_type])
    unsupported = unexecutable(task_type, stages, wave.provides)
    success = TaskSuccess.of(task_spec.get("rubric") or {})
    if success is not None and not success.inputs <= wave.provides:
        unsupported.append("success")
    if unsupported:
        raise ValueError(f"{task_spec['name']}: no executable rubric for {unsupported}")
    rules = task_rules(task_type, stages, dict(task_spec.get("rubric") or {}), wave.robot.control_hz)
    return WaveScorer([None] * wave.objects.num_envs, lambda key: rules, lambda key, part: LinkContactInputs(part, wave),
                      facts=wave, timings=timings, trace=wave.robot.rubric_trace)
