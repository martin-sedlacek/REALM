"""The per-hand compliant pose controller: an absolute TCP target -> a limited reference -> chain drive targets.

Two stages, one implementation for both engines (README, *Controller*):

1. :class:`PoseReference` moves a reference pose towards the commanded TCP target every physics substep with the
   spec's speed and acceleration limits (norms of the linear and the angular velocity): the commanded speed is the
   braking curve ``min(v_max, ~sqrt(2 a_max d), d / dt)`` along the error ``d`` (its discrete form: the
   speed that still stops within ``d`` in steps of ``a_max dt``), reached within ``a_max``. A recorded
   trajectory inside the limits passes unchanged (one substep behind); a jump is smoothed.
2. The chain joints follow the reference through implicit PD drives (PhysX joint drives, MuJoCo-Warp position
   actuators), position target the reference's joint values, velocity target their rate (feed-forward, so the hand
   does not lag by ``2 zeta v / omega``). :func:`drive_gains` sets them critically damped (``damping_ratio`` 1) for
   the spec's natural frequency on the hand's mass and on an upper bound of its inertia about the TCP (Gershgorin), so
   no axis is underdamped; the effort limits bound the force the hand can push the scene with.

The compliance is the drive's: an obstacle stops the hand while the target moves on, the hand pushing with at most
the effort limit. Host-only numpy / scipy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm

from realm.robots.handheld.body import CHAIN_LINKS, VIRTUAL_LINK_INERTIA, VIRTUAL_LINK_MASS_KG, device_link_poses
from realm.robots.handheld.frames import invert, tcp_joints

#: Effort limit = EFFORT_MARGIN x (inertia x max acceleration) + the payload's load.
EFFORT_MARGIN = 3.0
#: The payload a hand holds against gravity [N] and its lever [m] about the TCP.
PAYLOAD_N, PAYLOAD_LEVER_M = 9.81, 0.10
#: The chain joints' velocity limits over the reference's speed limits. The reference bounds the body rates; the
#: Euler rates exceed them by 1 / cos(pitch), without bound at the chain's singularity, so the angular cap only stops a
#: runaway: 25 x keeps a pass within 0.07 deg of the singularity (Daimon's closest) at 4.6 rad/s inside it (host
#: model in README, *Spawning*).
LINEAR_VELOCITY_MARGIN, ANGULAR_VELOCITY_MARGIN = 1.5, 25.0


@dataclass(frozen=True)
class DriveGains:
    "Per chain joint (x, y, z, yaw, pitch, roll): implicit drive stiffness, damping, effort and velocity limits."
    stiffness: tuple
    damping: tuple
    effort_limit: tuple
    velocity_limit: tuple
    mass_kg: float
    inertia_bound: float


def hand_inertia(spec, opening=None, hand="left"):
    """(mass [kg], 3x3 inertia [kg m^2] about the TCP in the TCP frame) of one hand at ``opening`` (default the
    start opening): base link and fingers, parallel axis theorem."""
    poses = device_link_poses(spec, spec.embodiment.start_opening_m if opening is None else opening, hand)
    to_tcp = invert(spec.tcp.matrix())
    mass, inertia = 0.0, np.zeros((3, 3))
    for name, link in spec.links_of(hand).items():
        pose = pm.matmul(to_tcp, poses[name])
        r = pose[:3, :3]
        d = pm.matmul(r, np.asarray(link.com, float)) + pose[:3, 3]
        inertia += pm.matmul(pm.matmul(r, link.inertia_matrix()), r.T) + link.mass_kg * (
            float(pm.dot(d, d)) * np.eye(3) - d[:, None] * d[None, :])
        mass += link.mass_kg
    return mass, inertia


def drive_gains(spec) -> DriveGains:
    "Critically damped chain drives of ``spec.controller`` on the heavier hand's mass and inertia bound."
    hands = [hand_inertia(spec, hand=side) for side in ("left", "right")]
    mass = max(m for m, _ in hands) + CHAIN_LINKS * VIRTUAL_LINK_MASS_KG
    # >= the largest eigenvalue of either hand's inertia (Gershgorin)
    bound = max(float(np.abs(i).sum(axis=1).max()) for _, i in hands) + 3 * VIRTUAL_LINK_INERTIA
    out = {k: [] for k in ("stiffness", "damping", "effort_limit", "velocity_limit")}
    for axis, inertia_of, margin, payload in (
            (spec.controller.position, mass, LINEAR_VELOCITY_MARGIN, PAYLOAD_N),
            (spec.controller.rotation, bound, ANGULAR_VELOCITY_MARGIN, PAYLOAD_N * PAYLOAD_LEVER_M)):
        omega = 2 * math.pi * axis.natural_freq_hz
        for _ in range(3):
            out["stiffness"].append(inertia_of * omega ** 2)
            out["damping"].append(2 * axis.damping_ratio * inertia_of * omega)
            out["effort_limit"].append(EFFORT_MARGIN * inertia_of * axis.max_accel + payload)
            out["velocity_limit"].append(margin * axis.max_speed)
    return DriveGains(**{k: tuple(v) for k, v in out.items()}, mass_kg=mass, inertia_bound=bound)


def _limited(error, velocity, max_speed, max_accel, dt):
    "The next velocity towards ``error`` (a vector): the braking curve, reached within the acceleration limit."
    distance = float(pm.norm(error))
    if distance > 0:
        # the largest speed that still stops within ``distance`` decelerating by ``max_accel dt`` per step
        step = max_accel * dt
        braking = step * 0.5 * (math.sqrt(1.0 + 8.0 * distance / (step * dt)) - 1.0)
        speed = min(max_speed, braking, distance / dt)
        wanted = error * (speed / distance)
    else:
        wanted = np.zeros(3)
    change = wanted - velocity
    norm = float(pm.norm(change))
    if norm > max_accel * dt:
        change = change * (max_accel * dt / norm)
    return velocity + change


class PoseReference:
    "One hand's limited reference: position / velocity and orientation / angular velocity (torso frame)."

    def __init__(self, controller, dt: float):
        self.position_limits, self.rotation_limits, self.dt = controller.position, controller.rotation, float(dt)
        self.reset(np.eye(4))

    def reset(self, pose):
        "Start at ``pose`` (4x4), at rest."
        pose = np.asarray(pose, float)
        self.position, self.rotation = pose[:3, 3].copy(), Rotation.from_matrix(pose[:3, :3])
        self.velocity, self.angular = np.zeros(3), np.zeros(3)

    @property
    def pose(self) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = self.rotation.as_matrix()
        out[:3, 3] = self.position
        return out

    def step(self, target) -> np.ndarray:
        "One substep towards ``target`` (4x4); the new reference pose."
        target = np.asarray(target, float)
        p, r, dt = self.position_limits, self.rotation_limits, self.dt
        self.velocity = _limited(target[:3, 3] - self.position, self.velocity, p.max_speed, p.max_accel, dt)
        self.position = self.position + self.velocity * dt
        error = (Rotation.from_matrix(target[:3, :3]) * self.rotation.inv()).as_rotvec()   # world-frame rotation
        self.angular = _limited(error, self.angular, r.max_speed, r.max_accel, dt)
        self.rotation = Rotation.from_rotvec(self.angular * dt) * self.rotation
        return self.pose


class HandReferences:
    """Every env's two hands: :class:`PoseReference` per (env, side) and the chain joint values they drive, unwrapped
    continuously (``frames.tcp_joints`` with the previous values as reference)."""

    def __init__(self, controller, dt: float, num_envs: int, sides=("left", "right")):
        self.sides, self.dt = tuple(sides), float(dt)
        self.references = [{s: PoseReference(controller, dt) for s in self.sides} for _ in range(num_envs)]
        self.joints = np.zeros((num_envs, len(self.sides), 6))

    def reset(self, env_ids, poses, joints):
        "Envs ``env_ids`` at rest at ``poses[i][side]`` (4x4) with chain joint values ``joints`` (len(ids), sides, 6)."
        for n, i in enumerate(env_ids):
            for k, side in enumerate(self.sides):
                self.references[i][side].reset(poses[n][side])
                self.joints[i, k] = joints[n][k]

    def step(self, targets):
        """One substep of every env towards ``targets[i][side]`` (4x4): ((N, sides, 6) joint position targets,
        (N, sides, 6) joint velocity targets)."""
        previous = self.joints.copy()
        for i, hands in enumerate(self.references):
            for k, side in enumerate(self.sides):
                self.joints[i, k] = tcp_joints(hands[side].step(targets[i][side]), self.joints[i, k])
        return self.joints.copy(), (self.joints - previous) / self.dt


def implicit_pd_step(q, v, target, rate, drive, dt, force=0.0):
    """One implicit-Euler step of a joint under an implicit PD drive (PhysX's and MuJoCo's integration of a drive):
    ``I dv/dt = kp (q* - q') + kd (v* - v') + f`` at the new state; ``drive``: (stiffness, damping, inertia). The host
    model the controller tests run on."""
    stiffness, damping, inertia = drive
    v_new = (inertia * v + dt * (stiffness * (target - q) + damping * rate + force)) / (
        inertia + dt * damping + dt * dt * stiffness)
    return q + dt * v_new, v_new
