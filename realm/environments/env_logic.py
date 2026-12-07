"""The simulator-free half of DROID's reader (``env.DroidReader``): scorer binding, states and snapshot assembly,
and the per-env reads ``realm.rollout`` makes of the last state read."""
from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from realm.config.shared import COLLISION_FORCE_EPS
from realm.environments import predicates
from realm.environments.interior import interior_of
from realm.environments.object_snapshot import ObjectStateReader
from realm.environments.scoring import Snapshot, droid_ladders, droid_scorer
from realm.environments.spec import EnvState, ScenePlan
from realm.environments.utils import load_task_progressions
from realm.geometry import POSE_QUAT_MIN_NORM, usable_poses, world_to_robot  # noqa: F401  (re-exported)
from realm.sim.divergence import Watch

#: Default image size when a run builds no cameras (--no_render) and the plan has no camera spec.
FALLBACK_IMAGE_HW = (128, 128)
#: EE command re-solve rate (Hz): 1.x's OmniGibson physics rate (controller.step on every physics step).
EE_RESOLVE_HZ = 120
#: The pose (position, xyzw) a faulted env's poses are replaced with for the conversion; that env ends on this step.
_IDENTITY_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def checked_read(snapshot, links, groups) -> tuple:
    """(``snapshot`` safe to convert to rotations, (N,) faulted envs): the only source of the poses the step converts.

An env is faulted when a robot ``links`` pose or one of its moving objects' poses (``ObjectStateReader.groups``) is
not :func:`usable_poses`; its poses become the identity pose, so the step converts them (and an EE-mode command
built from them is finite), and the env ends PHYSICS_NAN.
"""
    body_pos, body_quat = snapshot["body_pos"], snapshot["body_quat"]
    faults = ~usable_poses(body_pos[:, links], body_quat[:, links])
    for key, _, instances, env_ids in groups:
        pose = snapshot["pose", key][instances]
        faults[env_ids[~usable_poses(pose[:, None, :3], pose[:, None, 3:7])]] = True
    if not faults.any():
        return snapshot, faults
    checked, rows = dict(snapshot), np.ix_(np.flatnonzero(faults), links)
    checked["body_pos"], checked["body_quat"] = body_pos.copy(), body_quat.copy()
    checked["body_pos"][rows], checked["body_quat"][rows] = _IDENTITY_POSE[:3], _IDENTITY_POSE[3:]
    for key, _, instances, env_ids in groups:
        pose = checked["pose", key] = checked["pose", key].copy()
        pose[instances[faults[env_ids]]] = _IDENTITY_POSE
    return checked, faults


def above(force, eps) -> np.ndarray:
    """``force > eps`` in the force's own float precision, as the device comparison it replaces made it (float32
    forces compare against float32 ``eps``); boolean flags pass through."""
    force = np.asarray(force)
    if force.dtype == bool:
        return force
    return force > force.dtype.type(eps)


@functools.lru_cache(maxsize=None)
def task_progressions() -> dict:
    """DROID task_type -> OrderedDict(stage -> False), read on first use; callers copy before mutating."""
    return droid_ladders(load_task_progressions())


def _yaw_of(quat_xyzw) -> float:
    return float(Rotation.from_quat(quat_xyzw).as_euler("xyz")[2])


def set_gripper_target(h, target) -> None:
    "The gripper joint's position target."
    h.robot.set_joint_position_target_index(target=target, joint_ids=[h.gripper_joint_id])


def wave_main_names(specs) -> list:
    """The wave's main-object names, env 0's first then in first-seen order: what the contact sensors filter on."""
    return list(dict.fromkeys(spec.main_object().name for spec in specs))


def contact_columns(main_names, filter_names, order=None) -> list | None:
    """Object name per main / finger force column, or None when the sensors filter one object (every column is its).

    Filter ``k`` (named ``filter_names[k]``) is column ``order[k]`` (Newton's own order; -1: no column), else
    column ``k`` (PhysX: one column per filter pattern, in pattern order).
    """
    if len(main_names) == 1:
        return None
    if order is None:
        return list(filter_names)
    columns = [None] * sum(column >= 0 for column in order)
    for column, name in zip(order, filter_names):
        if column >= 0:
            columns[column] = name
    return columns


def own_columns(force, own):
    """``force`` (N, S, F) with each env's columns of other objects zeroed by ``own`` (N, F); unchanged when None."""
    return force if own is None else force * own[:, None, :]


def ee_resolve_substeps(dt, decimation) -> frozenset:
    """Substeps of a control step at which EE modes re-solve the held command (EE_RESOLVE_HZ), never substep 0."""
    stride = max(1, round(1.0 / (dt * EE_RESOLVE_HZ)))
    return frozenset(i for i in range(decimation) if i and i % stride == 0)


class ViewPoses(Sequence):
    "``[{object: (position, quat xyzw)}]`` per env, read from ``env.poses_of(i)`` only when item ``i`` is read."

    def __init__(self, env):
        self._env = env

    def __len__(self):
        return self._env.num_envs

    def __getitem__(self, i):
        return self._env.poses_of(range(len(self))[i])


def target_interior(spec):
    "An env's target ``interior.Interior`` (PLACE_INTO, the placements' support); None without a target or its size."
    target = spec.target_object()
    return None if target is None or getattr(target, "extent", None) is None else interior_of(target)


class DroidWaveLogic:
    """The host half of ``env.DroidReader``; the reader sets ``h``, ``num_envs``, ``definition``, ``_origins``,
    ``timings`` and ``_contact_columns`` (object name per main / finger force column; None when the sensors filter one
    name)."""

    def _bind(self, plan: ScenePlan):
        self.plan = plan
        self._object_reader = ObjectStateReader(self.h.env_objects, self._scored_geometry(plan))
        specs = plan.env_specs
        self._main_names = [spec.main_object().name for spec in specs]
        self._target_names = [None if spec.target_object() is None else spec.target_object().name for spec in specs]
        # The main and finger sensors filter c.main_names; an env whose main is not among them reads no main force.
        c = self.h.contacts
        self._main_sensed = np.array([name in c.main_names for name in self._main_names])
        self._main_on_target = np.array([name not in c.main_names and name == c.target_name
                                         for name in self._main_names])
        self._all_sensed = bool(self._main_sensed.all())
        self._contact_keys = [m if sensed else c.main_name for m, sensed in zip(self._main_names, self._main_sensed)]
        columns = self._contact_columns
        self._own_columns = (None if columns is None else
                             np.array([[col == name for col in columns] for name in self._main_names], np.float32))
        # an env without a target repeats its main object's rows
        self._target_rows = (None if all(t is None for t in self._target_names)
                             else [m if t is None else t for t, m in zip(self._target_names, self._main_names)])
        self.scorer = droid_scorer(
            [spec.task_type for spec in specs], task_progressions(), [t is not None for t in self._target_names],
            gripper_open=self.definition.gripper_open, gripper_closed=self.definition.gripper_closed,
            planned_openness=[spec.init_joint_openness for spec in specs],
            target_interiors=[target_interior(spec) for spec in specs])
        #: Movable objects' snapshot rows per entity key, (asset instances, their envs): what parking writes back.
        self._park_rows = {key: (instances, env_ids) for key, _, instances, env_ids in self._object_reader.groups}

    def _scored_geometry(self, plan: ScenePlan) -> dict:
        """{(env, name): (P, 3) points} of the objects the scorer reads (main, target), in their spawned prims' frames
        at spawn scale; their boxes are made of them (``ObjectStateReader``). Host: none, the planned boxes."""
        return {}

    def _watch(self, snapshot) -> Watch:
        """What the divergence judge reads of the raw ``snapshot``: every robot link, every movable object, the joint
        velocities and positions, and the arrays parking keeps per entity key (with their envs)."""
        rows = self._park_rows
        objects = [(snapshot["pose", key][instances, :3], env_ids) for key, (instances, env_ids) in rows.items()]
        arrays, owners = {}, {}
        for key, (instances, env_ids) in rows.items():
            for field in ("pose", "joints"):
                if (field, key) in snapshot:
                    arrays[field, key], owners[field, key] = snapshot[field, key][instances], env_ids
        return Watch(snapshot["body_pos"], objects, snapshot["joint_vel"], snapshot["joint_pos"], arrays, owners)

    def _assemble_states(self, snapshot, contacts) -> Watch:
        """One :class:`EnvState` per env and the scorer's :class:`Snapshot` from a host scene snapshot and contacts;
        returns what the divergence judge reads of it."""
        h = self.h
        c = h.contacts
        origins = self._origins
        raw = snapshot
        snapshot, self.pose_faults = checked_read(snapshot, [*h.finger_link_ids, h.ee_body_id],
                                                  self._object_reader.groups)
        watch = self._watch(raw)
        body_pos, body_quat, joint_pos = (snapshot[k] for k in ("body_pos", "body_quat", "joint_pos"))
        self._robot_snapshot = (body_pos, body_quat, joint_pos)
        # env_f: (N,) the robot's force [N] on everything but the task objects (``DroidReader._contact_tensors``)
        finger_f, main_f, target_f, env_f, self_c = contacts
        env_c = above(env_f, COLLISION_FORCE_EPS)
        self._env_force = np.asarray(env_f, float)

        asset_pose = {}
        asset_joints = {}
        for key, asset in h.objects.items():
            spec = h.layout.prototype(key).spec
            if not spec.fixed_base:
                pose = snapshot["pose", key]
                asset_pose[key] = (pose[:, :3], pose[:, 3:7])
            if spec.is_articulated:
                asset_joints[key] = snapshot["joints", key]

        with self.timings.measure("snapshot_objects"):
            rows = self._object_reader.read_arrays(asset_pose, asset_joints, origins)
            object_states = self._object_reader.states(rows)
        fingers = self.definition.finger_points(body_pos[:, h.finger_link_ids], body_quat[:, h.finger_link_ids])
        states = []
        for i in range(self.num_envs):
            finger_contact = {self._contact_keys[i]: finger_f[i].copy()}
            robot_contact = {self._contact_keys[i]: float(main_f[i])}
            if target_f is not None:
                robot_contact[c.target_name] = float(target_f[i])
            states.append(EnvState(
                objects=object_states[i],
                finger_positions=fingers[i] - origins[i],
                gripper_joint_pos=float(joint_pos[i, h.gripper_joint_id]),
                ee_position=body_pos[i, h.ee_body_id] - origins[i],
                ee_orientation=self.definition.ee_quat(body_quat[i, h.ee_body_id]),
                joint_pos=joint_pos[i, h.arm_joint_ids],
                finger_contact_force=finger_contact,
                robot_contact_force=robot_contact,
                robot_env_contact=bool(env_c[i]),
                robot_self_contact=bool(self_c[i]),
            ))
        self._states = states
        reader = self._object_reader
        finger_force, main_force = np.asarray(finger_f, float), np.asarray(main_f, float)
        if not self._all_sensed:
            finger_force = np.where(self._main_sensed[:, None], finger_force, 0.0)
            other = 0.0 if target_f is None else np.where(self._main_on_target, np.asarray(target_f, float), 0.0)
            main_force = np.where(self._main_sensed, main_force, other)
        self._snapshot = Snapshot(
            main=reader.body(rows, self._main_names),
            target=None if self._target_rows is None else reader.body(rows, self._target_rows),
            finger_points=fingers - origins[:, None], finger_force=finger_force,
            main_force=main_force, target_force=None if target_f is None else np.asarray(target_f, float),
            gripper_q=joint_pos[:, h.gripper_joint_id], ee_position=body_pos[:, h.ee_body_id] - origins,
            ee_orientation=np.array([s.ee_orientation for s in states], float),
            joint_pos=joint_pos[:, h.arm_joint_ids], env_contact=np.asarray(env_c, bool),
            self_contact=np.asarray(self_c, bool))
        self.scorer.observe(self._snapshot)
        return watch

    def object_poses(self):
        "Each env's ``{object: (position, quat xyzw)}``, read when its item is."
        return ViewPoses(self)

    def collision_flags(self, active=None):
        "(N, 2) (self, environment) contact flags; only the ``active`` envs are read (None: every env)."
        flags = np.zeros((self.num_envs, 2), bool)
        for i in range(self.num_envs) if active is None else np.flatnonzero(active):
            flags[i] = self.contact_pair(i)
        return flags

    def collision_read(self, active=None):
        """((N, 2) :meth:`collision_flags`, (N,) the force [N] behind the environment flag) of the last state read;
        rows of envs not ``active`` are zero."""
        force = self._env_force if active is None else np.where(np.asarray(active, bool), self._env_force, 0.0)
        return self.collision_flags(active), force

    @property
    def states(self) -> list:
        return self._states

    # the per-env reads of the last state read (``realm.rollout``)
    def ee_pose(self, i: int):
        "Env ``i``'s EE (position, xyzw), env frame."
        s = self._states[i]
        return np.asarray(s.ee_position, float), np.asarray(s.ee_orientation, float)

    def contact_pair(self, i: int):
        "Env ``i``'s robot (self, environment) contact."
        s = self._states[i]
        return bool(s.robot_self_contact), bool(s.robot_env_contact)

    def grasping(self, i: int) -> bool:
        "Env ``i``'s GRASP check: its scorer's value this step."
        group, row = self.scorer.where[i]
        return bool(self.scorer.groups[group][2].value("GRASP")[row])

    def placed_on_target(self, i: int) -> bool:
        "Env ``i``'s main object Inside or OnTop of its target (no grasp test; the rollout gates it on placement tasks)."
        spec = self.plan.env_specs[i]
        target = spec.target_object()
        if target is None:
            return False
        state = self._states[i]
        mo, tgt = state.obj(spec.main_object().name), state.obj(target.name)
        return bool(predicates.inside(mo, tgt) or predicates.on_top(mo, tgt))

    def poses_of(self, i: int) -> dict:
        "Env ``i``'s ``{object name: (position, quat xyzw)}`` (failure events)."
        return {n: (np.asarray(o.position, float), np.asarray(o.orientation, float))
                for n, o in self._states[i].objects.items()}

    def stage_done(self, i: int) -> dict:
        "Env ``i``'s ladder, ``{stage: done}`` in stage order."
        group, row = self.scorer.where[i]
        ladder = self.scorer.groups[group][2].ladder
        return dict(zip(ladder.stage_names, ladder.done[row].tolist()))

    def to_robot_frame(self, i: int, pose6):
        """Env-frame [x, y, z, r, p, y] -> env ``i``'s robot (arm-base) frame, as 1.x ``_world2robot``."""
        robot = self.plan.env_specs[i].robot
        return world_to_robot(np.asarray(pose6, dtype=np.float64), np.asarray(robot.position, float),
                              _yaw_of(robot.orientation), float(robot.base_height or self.definition.base_height))
