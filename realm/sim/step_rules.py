"""The per-step and reset decisions on plain values, and the one substep loop (host: no torch, no isaaclab)."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from realm.geometry import matrix_to_quat_wxyz, quat_mul_wxyz, quat_to_matrix_wxyz
from realm.sim.arrays import lab_q

#: The prop friction ``pad_combine`` was tuned against (PhysX averaged the pad with props then all at 1.0):
#: :func:`pad_mu` keeps the pad coefficient that gave.
PROP_FRICTION = 1.0
#: Gaps (m) an object placed onto the floor / the table keeps below its box.
FLOOR_CLEARANCE, TABLE_CLEARANCE = 0.005, 0.003


def hand_pad_links(hand_links) -> list:
    "The two finger links of each hand (``{side: [link, ...]}``, first two per side): the Newton pad links."
    return [link for links in hand_links.values() for link in links[:2]]


def is_pad_material(name: str) -> bool:
    "Whether a robot material prim named ``name`` is a gripper pad's (the robot assets name them ``*pad*``)."
    return "pad" in name.lower()


def pad_mu(pad_combine) -> float:
    """The shared robots' gripper-pad coefficient on every engine, under the one ``max`` combine rule
    (``realm.assets.contact_material``): PhysX's former ``average`` of ``pad_combine`` and :data:`PROP_FRICTION`,
    which Newton already stepped."""
    return 0.5 * (float(pad_combine) + PROP_FRICTION)


def slew_rate(limits, physics_hz):
    """Per-substep target slew: velocity limit / physics rate, inf without a positive limit; numpy or torch."""
    rate = limits / physics_hz
    rate[~(limits > 0)] = float("inf")
    return rate


def start_rows(start_override, start_canonical, num_envs: int) -> np.ndarray:
    "Each env's canonical start vector: the plan's recorded ``robot_start`` or the robot's start, tiled."
    if start_override is None:
        return np.tile(start_canonical, (num_envs, 1))
    return np.asarray(start_override, float).reshape(num_envs, -1)


def initial_root_poses(default_pose, initial_pose, lift: float, origins, placed=None) -> np.ndarray:
    """World root poses (N, 7) of one object: default, or a twin's ``initial_pose`` raised by ``lift``; an env's row
    of ``placed`` (env-local, None: not placed) replaces it; plus origins."""
    pose = np.array(default_pose, copy=True)
    if initial_pose is not None:
        pose[:] = np.asarray(initial_pose, pose.dtype)
        pose[:, 2] += lift
    for i, row in enumerate(placed or ()):
        if row is not None:
            pose[i] = np.asarray(row, pose.dtype)
    pose[:, :3] += origins
    return pose


def placed_root_pose(record, T_base_torso, table_z_in_torso: float, centre_offset, root_quat_wxyz) -> np.ndarray:
    """(7,) env-local root pose (Isaac Lab order: xyz, quaternion xyzw) of an object whose box centre a plan puts at
    ``record``'s ``xy_torso`` and ``centre_z_above_table`` with ``orientation_torso_xyzw`` (torso frame), as the
    object is spawned: the root ``centre_offset`` (its frame) back from the centre, ``root_quat_wxyz`` after the
    box orientation (an articulated prop's root link)."""
    T = np.asarray(T_base_torso, float)
    x, y = (float(v) for v in record["xy_torso"])
    centre = (T @ np.array([x, y, table_z_in_torso + float(record["centre_z_above_table"]), 1.0]))[:3]
    qx, qy, qz, qw = record["orientation_torso_xyzw"]
    rotation = quat_mul_wxyz(quat_mul_wxyz(matrix_to_quat_wxyz(T[:3, :3]), (qw, qx, qy, qz)), root_quat_wxyz)
    position = centre - quat_to_matrix_wxyz(np.asarray(rotation, float)) @ np.asarray(centre_offset, float)
    return np.r_[position, lab_q(rotation)]


def wave_light(plan) -> dict | None:
    """The light a wave authors at build: V-LIGHT's draw (one env per wave: its episode's), else None."""
    return plan["episodes"][0]["light"] if plan["perturbation"] == "V-LIGHT" else None


def key_light_quat_wxyz(tilt_deg: float, azimuth: float) -> tuple:
    """The studio key light turned ``tilt_deg`` about the horizontal axis (-sin azimuth, cos azimuth, 0)."""
    half = np.radians(float(tilt_deg)) / 2
    return (float(np.cos(half)), float(-np.sin(azimuth) * np.sin(half)), float(np.cos(azimuth) * np.sin(half)), 0.0)


def substep_plan(decimation: int, dt: float, render: bool) -> list:
    """One control step's ``[(render, update_dt)]`` per substep: the scene buffers update by ``dt`` after every
    substep (conveyor drives read fresh poses each substep), and only the last substep renders."""
    return [(render and k == decimation - 1, dt) for k in range(decimation)]


def run_substeps(scene, sim, plan, control=None, before=None, timings=None) -> None:
    """One control step's physics, the one substep loop of both envs (both engines). Per substep of ``plan``
    (:func:`substep_plan`): the provider's ``before()`` (the shared scene's cache and belt), the robot's
    ``control(i)``, then the scene's buffers written, one physics step (rendering when the plan says) and the
    buffers updated. ``timings`` times the control and the physics as ``control`` / ``physics`` (both robots' scopes;
    ``control`` is the speed gate's); without it nothing is timed here."""
    for i, (render, dt) in enumerate(plan):
        if before is not None:
            before()
        if control is not None:
            with timings.measure("control") if timings is not None else nullcontext():
                control(i)
        with timings.measure("physics") if timings is not None else nullcontext():
            scene.write_data_to_sim()
            sim.step(render=render)
            scene.update(dt)
