"""PHYSICS_DIVERGED: whether an env's state is physically impossible, judged on what the step already read (numpy).

An env diverged when a robot link or movable task object is non-finite or farther than DIVERGENCE_BOUND_M from its
env origin, or a robot arm joint moves faster than JOINT_SPEED_FACTOR times its velocity limit. Gripper joints are
not judged: PhysX's Robotiq joints exceed their limits during ordinary grasps. A diverged env ends with
``sim_fault_reason`` set and is parked like a PHYSICS_NAN env.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: A body farther than this (m) from its env origin has left any scene REALM builds (clean envs stay within 2 m;
#: blown-up bodies reach 75 m and more).
DIVERGENCE_BOUND_M = 25.0
#: A robot arm joint faster than this many times its velocity limit is a solver blow-up, not motion. On DROID, clean
#: envs peaked at 2.46x and blown-up ones started at 9.26x; 5 sits between them.
JOINT_SPEED_CLEAN_MAX, JOINT_SPEED_BLOWUP_MIN = 2.46, 9.26
JOINT_SPEED_FACTOR = 5.0
#: Reason codes of :func:`divergence` (0: none) and their ``sim_fault_reason`` names. ROWS_DROPPED: the solver
#: dropped constraint rows of that world for capacity, so the step is not the scene's physics.
DISTANCE, JOINT_SPEED, ROWS_DROPPED = 1, 2, 3
REASONS = {DISTANCE: "distance", JOINT_SPEED: "joint_speed", ROWS_DROPPED: "rows_dropped"}


def far(positions, origins, bound=DIVERGENCE_BOUND_M) -> np.ndarray:
    "``positions`` (..., 3) beyond ``bound`` of ``origins`` (broadcast), or not finite: bool (...)."
    with np.errstate(invalid="ignore", over="ignore"):
        distance = np.linalg.norm(np.asarray(positions, np.float64) - np.asarray(origins, np.float64), axis=-1)
    return ~(distance <= bound)


def fast_joints(joint_vel, limits, factor=JOINT_SPEED_FACTOR) -> np.ndarray:
    """(N,) envs with a joint of ``joint_vel`` (N, D) faster than ``factor`` x ``limits`` ((D,) or (N, D)), or not
    finite; a joint without a positive finite limit is judged on finiteness only."""
    speed = np.abs(np.asarray(joint_vel, np.float64))
    limits = np.broadcast_to(np.asarray(limits, np.float64), speed.shape)
    bound = np.where(np.isfinite(limits) & (limits > 0), factor * limits, np.inf)
    with np.errstate(invalid="ignore"):
        return ~(speed <= bound).all(axis=1)


def divergence(links, origins, objects=(), joint_vel=None, limits=None) -> np.ndarray:
    """(N,) int8 reason per env, DISTANCE before JOINT_SPEED, 0 for neither.

    ``links`` (N, L, 3) robot body positions and ``origins`` (N, 3), world frame; ``objects``: ``(positions (R, 3),
    env (R,))`` per object group (one row per instance); ``joint_vel`` (N, D) with ``limits``, or None."""
    origins = np.asarray(origins, np.float64)
    out = far(links, origins[:, None, :]).any(axis=1)
    for positions, env in objects:
        env = np.asarray(env, int)
        np.logical_or.at(out, env, far(positions, origins[env]))
    reason = np.where(out, DISTANCE, 0).astype(np.int8)
    if joint_vel is not None:
        reason[(reason == 0) & fast_joints(joint_vel, limits)] = JOINT_SPEED
    return reason


def describe(reason, links, origins, joint_vel, limits, env) -> str:
    "Env ``env``'s divergence for the log: the farthest body's distance, or the fastest joint against its limit."
    if reason == ROWS_DROPPED:
        return "rows_dropped: the solver dropped constraint rows of this world for capacity"
    if reason == DISTANCE:
        with np.errstate(invalid="ignore", over="ignore"):
            distance = np.linalg.norm(np.asarray(links[env], np.float64) - origins[env], axis=-1)
        return f"distance: robot links up to {np.nanmax(distance, initial=0.0):.4g} m (or a task object)"
    speed = np.abs(np.asarray(joint_vel, np.float64)[env])
    limit = np.broadcast_to(np.asarray(limits, np.float64), np.shape(joint_vel))[env]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.isfinite(speed), speed / np.where(limit > 0, limit, np.inf), np.inf)
    j = int(np.argmax(ratio))
    return f"joint_speed: joint {j} at {speed[j]:.4g} rad/s, {ratio[j]:.4g}x its limit {limit[j]:.4g}"


class Watch(NamedTuple):
    """What the judge reads of one state read: the robot ``links`` (N, L, 3), the movable ``objects`` [(positions,
    their envs)], every joint's velocity and position (N, J), and the ``arrays`` :class:`Parking` keeps by name (with
    their rows' envs in ``owners``; None: row ``i`` is env ``i``)."""
    links: np.ndarray
    objects: list
    joint_vel: np.ndarray
    joints: np.ndarray
    arrays: dict
    owners: dict = None


class Parking:
    """Each env's last object state that passed every check, and the envs parked until the next episode.

    Before each step an engine writes :meth:`held` back to the parked envs' objects at zero velocity, and their robot
    to its episode-start joints (not its last good joints: there the fingers are inside the object that blew up, and
    the held contact re-explodes every step)."""

    def __init__(self, num_envs):
        self.parked = np.zeros(num_envs, bool)
        self.good, self.owners = {}, {}

    def clear(self):
        "A new episode: nothing parked, nothing remembered."
        self.parked = np.zeros(len(self.parked), bool)
        self.good, self.owners = {}, {}

    def observe(self, arrays, faulted, owners=None) -> np.ndarray:
        "Park the ``faulted`` envs, remember the others' rows; the envs parked by this call."
        newly = np.asarray(faulted, bool) & ~self.parked
        self.parked = self.parked | newly
        for name, value in arrays.items():
            env = None if owners is None else owners.get(name)
            keep = ~self.parked if env is None else ~self.parked[env]
            if name not in self.good:
                self.good[name], self.owners[name] = np.array(value, np.float64), env
            else:
                self.good[name][keep] = np.asarray(value)[keep]
        return newly

    def held(self, name) -> tuple:
        "(rows of ``name`` that belong to parked envs, their last good values)."
        env = self.owners[name]
        rows = np.flatnonzero(self.parked if env is None else self.parked[env])
        return rows, self.good[name][rows]
