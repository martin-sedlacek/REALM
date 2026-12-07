"""The handheld jaw: opening [m] <-> finger joints through the spec's map, the squeeze offset and the force limit.

A handheld recording's opening stops at the object's width: the pads stop there while the operator squeezes. Played
back as a position target, that opening would hold an object with no force. The drive therefore targets
``squeeze_offset_m`` inside the commanded opening, with a stiffness that saturates at the force limit exactly at that
offset: in free space the jaw sits ``squeeze_offset_m`` below the command (the pads' compression at full force, a few
mm), on an object it squeezes with ``min(force_limit, force_limit * depth / squeeze_offset)``, ``depth`` how far the
target lies inside the object. The finger joints' effort limit is that force through the jaw's lever (virtual work:
``tau = F d(pad travel)/dq``, pad travel half the opening), evaluated at mid-stroke.

Host-only numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from realm import plan_math as pm
from realm.robots.handheld.frames import pose_matrix

#: Finger drive margin: its velocity limit over the jaw's opening-rate limit (the target is slewed at the latter).
VELOCITY_MARGIN = 2.0
#: The finger drive's natural frequency times the solver step stays below this: MuJoCo-Warp integrates an actuator's
#: stiffness explicitly (its damping implicitly), so a stiffer finger would ring at the solver step.
STABLE_OMEGA_DT = 0.5


@dataclass(frozen=True)
class FingerDrive:
    "One finger joint's implicit drive: stiffness, damping, effort and velocity limits (joint units)."
    stiffness: float
    damping: float
    effort_limit: float
    velocity_limit: float


class JawModel:
    """The jaw of a :class:`realm.robots.handheld.spec.HandheldSpec` (``spec.jaw``, ``spec.links``)."""

    def __init__(self, spec):
        self.spec, self.jaw = spec, spec.jaw
        rows = np.asarray(self.jaw.map, float)
        self.openings, self.q = rows[:, 0], {"left": rows[:, 1], "right": rows[:, 2]}

    @property
    def min_opening(self) -> float:
        return float(self.openings[0])

    @property
    def stroke(self) -> float:
        return float(self.openings[-1])

    def joint_targets(self, opening) -> dict:
        "{side finger: q} of an opening [m] (clipped to the map), piecewise linear in the map's rows."
        opening = np.clip(np.asarray(opening, float), self.min_opening, self.stroke)
        return {side: np.interp(opening, self.openings, q) for side, q in self.q.items()}

    def opening(self, q_left):
        "The opening [m] of the left finger's joint value (the map inverted; the finger moves monotonically)."
        q = self.q["left"]
        order = np.argsort(q)
        return np.interp(np.asarray(q_left, float), q[order], self.openings[order])

    def fraction(self, opening):
        "The canonical gripper column (0 closed, 1 at the stroke) of an opening [m]."
        return (np.asarray(opening, float) - self.min_opening) / (self.stroke - self.min_opening)

    def from_fraction(self, fraction):
        return self.min_opening + np.clip(np.asarray(fraction, float), 0.0, 1.0) * (self.stroke - self.min_opening)

    def target_opening(self, command):
        "The drive's opening target [m] for a commanded opening: ``squeeze_offset_m`` inside it, within the map."
        return np.clip(np.asarray(command, float) - self.jaw.squeeze_offset_m, self.min_opening, self.stroke)

    def slope(self, side: str) -> float:
        "|dq / d opening| of a finger at mid-stroke (joint units per metre of opening)."
        mid = 0.5 * (self.min_opening + self.stroke)
        h = 1e-4 * (self.stroke - self.min_opening)
        q = self.q[side]
        return abs(float(np.interp(mid + h, self.openings, q) - np.interp(mid - h, self.openings, q)) / (2 * h))

    def finger_inertia(self, side: str) -> float:
        "The finger's mass (prismatic) or its inertia about the joint axis through the joint origin (revolute)."
        # the heavier of the two hands' fingers (one drive for both hands)
        return max(self._finger_inertia(side, hand) for hand in ("left", "right"))

    def _finger_inertia(self, side: str, hand: str) -> float:
        joint = self.spec.jaw_joints_of(hand)[side]
        link = self.spec.links_of(hand)[joint.child]
        if self.jaw.type == "prismatic":
            return link.mass_kg
        axis = np.asarray(joint.axis, float)
        # the child frame's centre of mass, relative to the joint origin, in B
        origin = pose_matrix(joint.origin.position, joint.origin.quat_xyzw)
        com = pm.matmul(origin[:3, :3], np.asarray(link.com, float)) + origin[:3, 3] - np.asarray(joint.origin.position)
        inertia = pm.matmul(pm.matmul(origin[:3, :3], link.inertia_matrix()), origin[:3, :3].T)
        lever = com - axis * float(pm.dot(axis, com))
        return float(pm.dot(axis, pm.matmul(inertia, axis)) + link.mass_kg * pm.dot(lever, lever))

    def drives(self, solver_dt=None) -> dict:
        """{side: FingerDrive}: saturation at the squeeze offset, critically damped, the effort the force limit
        through the lever, the velocity a margin over the opening-rate limit. ``solver_dt`` [s] caps the stiffness
        at ``STABLE_OMEGA_DT`` (the force limit is then reached deeper than the offset; the spec's own ``stiffness``
        is not capped)."""
        jaw = self.jaw
        out = {}
        for side in ("left", "right"):
            s = self.slope(side)                      # joint units per metre of opening
            effort = jaw.force_limit_n / (2.0 * s)    # pad travel = opening / 2
            inertia = self.finger_inertia(side)
            stiffness = jaw.stiffness or effort / (s * max(jaw.squeeze_offset_m, 1e-4))
            if solver_dt and not jaw.stiffness:
                stiffness = min(stiffness, inertia * (STABLE_OMEGA_DT / solver_dt) ** 2)
            damping = jaw.damping or 2.0 * math.sqrt(stiffness * inertia)
            out[side] = FingerDrive(stiffness, damping, effort, VELOCITY_MARGIN * jaw.max_speed_m_s * s)
        return out

    def squeeze_force(self, width, command, solver_dt=None) -> float:
        """The squeeze force [N] the drive applies to an object ``width`` [m] wide between the pads (fingers stopped
        there) under a commanded opening: zero when the target opening is not inside the object."""
        drive = self.drives(solver_dt)["left"]
        s = self.slope("left")
        depth = float(width) - float(self.target_opening(command))
        torque = min(drive.effort_limit, drive.stiffness * s * max(depth, 0.0))
        return 2.0 * s * torque
