"""PHYSICS_DIVERGED: a finite state no physics allows, judged on what a step already read (numpy only).

Both engines, both presets. Each control step's packed snapshot already holds the robot's links (DROID: every link;
shared engine: the tracked hand links of a fixed-base robot), every movable task object's root pose and the robot's
joint velocities. An env diverged when

- ``distance``: one of those bodies is farther than DIVERGENCE_BOUND_M from its env origin, or not finite;
- ``joint_speed``: one robot arm joint (robot data: the joints the robot definition names for arm control, DROID's
  ``arm_joints``, each side's ``arm_joints`` on the shared robots; no name test) moves faster than JOINT_SPEED_FACTOR
  times its velocity limit, or not finitely. Gripper / hand joints are not judged: on PhysX the DROID Robotiq's
  driven and passive joints reach 6x to 900x their nominal limits at a grasp in envs whose arm and objects stay sane
  (put_banana_into_box push, 2026-11-18), so their limits separate nothing.

The env then ends (``realm.wave.PHYSICS_DIVERGED``, the report's ``sim_fault_reason`` names the reason) and is
parked (:class:`Parking`), as a PHYSICS_NAN env is. Both numbers are data, from the recorded probe waves
(wiki/Status.md, "Simulator faults"):

- DIVERGENCE_BOUND_M: no body of a clean env went past 1.94 m from its env origin, and every recorded body beyond
  3 m was in a blown-up env (75 m to 8.7e6 m). A dropped object lands on the floor about 2 m away; the env spacing is
  4 m (with a room, its extent + 2 m: up to 90 m, one env per wave); one far body first changes other envs' frames
  between 1e2 m (no effect) and 1e3 m.
- JOINT_SPEED_FACTOR: the largest ratio of a clean env was 2.46 (PhysX sweep, push_switch), the smallest peak of an
  env in a blown-up wave 9.26 (PhysX push, put_green_block_into_bowl); 5 is about 2x from each. The velocity limit
  itself is enforced in free motion (PhysX sweeps saturate at 1.000x, none above it); ratios above 1 occur only in
  contact cells, where a contact impulse within a substep is not bounded by it (2.46x at most when clean).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: A body farther than this (m) from its env origin has left any scene REALM builds.
DIVERGENCE_BOUND_M = 25.0
#: A robot arm joint faster than this many times its velocity limit is a solver blow-up, not motion. Measured on
#: DROID only (P5c probe waves, 2026-11-18): the largest ratio of a clean env and the smallest peak of a blown-up one.
#: The limit holds in free motion (sweeps saturate at 1.000x); the clean 2.46x is a contact exceedance (push_switch
#: sweep), so k = 5 stands on the gap 2.46 vs 9.26, not on an unenforced limit.
#: For the shared robots k is an assumption until the d1 contact probe has waves for them (wiki/Status.md).
JOINT_SPEED_CLEAN_MAX, JOINT_SPEED_BLOWUP_MIN = 2.46, 9.26
JOINT_SPEED_FACTOR = 5.0
#: Reason codes of :func:`divergence` (0: none) and their report names (``sim_fault_reason``).
#: ROWS_DROPPED: the solver dropped constraint rows of that world for capacity (a registry solver; ``realm.sim.solvers``):
#: the step is not the scene's physics, so the episode ends as a fault like a divergence.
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
    """Each env's last object state that passed every check, and the envs held (parked) until the next episode.

    :meth:`observe` takes one step's arrays by name, each with its rows' envs (None: row ``i`` is env ``i``), and
    the (N,) envs that faulted at this step: those are parked from then on; every other env's rows become its last
    good state. Before each step an engine writes :meth:`held` back to the parked envs' objects at zero velocity, and
    their robot to its episode-start joints at zero velocity (also its targets). Not the robot's last good joints:
    there its fingers are inside the object that blew it up, and a held contact re-explodes every step (PhysX push,
    put_banana_into_box: one env flung an object 82 m after it was parked so)."""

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
