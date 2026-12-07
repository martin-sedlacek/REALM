"""NumPy references of the Newton runtime patches' Warp kernels, and their host-side decisions (no Warp, no Newton)."""
from __future__ import annotations

import numpy as np


# Warp's transform convention: position then quaternion (x, y, z, w).


def quat_rotate(q, v) -> np.ndarray:
    "Vector ``v`` rotated by the unit quaternion ``q`` (x, y, z, w)."
    x, y, z, w = q
    u = np.array([x, y, z], float)
    v = np.asarray(v, float)
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def transform_point(pose, p) -> np.ndarray:
    "``p`` from a body frame ``pose`` (px, py, pz, qx, qy, qz, qw) to the world."
    pose = np.asarray(pose, float)
    return quat_rotate(pose[3:], p) + pose[:3]


def transform_point_inverse(pose, p) -> np.ndarray:
    "``p`` from the world into the body frame ``pose``."
    pose = np.asarray(pose, float)
    return quat_rotate(pose[3:] * np.array([-1, -1, -1, 1]), np.asarray(p, float) - pose[:3])


_IDENTITY = np.array([0, 0, 0, 0, 0, 0, 1.0])


def cap_contact_depth(count, shape0, shape1, point0, point1, normal, margin0, margin1, shape_margin, shape_body,
                      body_q, cap) -> np.ndarray:
    """The depth cap: a contact deeper than ``cap`` gets its second point moved out along n to ``-cap`` (body 1 frame)."""
    out = np.array(point1, float, copy=True)
    for i in range(int(count)):
        s0, s1 = shape0[i], shape1[i]
        if s0 < 0 or s1 < 0:
            continue
        x0 = body_q[shape_body[s0]] if shape_body[s0] >= 0 else _IDENTITY
        x1 = body_q[shape_body[s1]] if shape_body[s1] >= 0 else _IDENTITY
        w0, w1 = transform_point(x0, point0[i]), transform_point(x1, point1[i])
        radii = (margin0[i] - shape_margin[s0]) + (margin1[i] - shape_margin[s1])
        separation = float(np.asarray(normal[i]) @ (w1 - w0)) - radii
        if separation < -cap:
            out[i] = transform_point_inverse(x1, w1 + np.asarray(normal[i]) * (-cap - separation))
    return out


#: ``mujoco_warp`` joint types (mjJNT_SLIDE, mjJNT_HINGE) the cap applies to.
MJ_SLIDE, MJ_HINGE = 2, 3
#: Indices of ``realm.config.engine.MIMIC_MODES`` ("leader", "exempt", "group") the kernels branch on.
MIMIC_EXEMPT, MIMIC_GROUP = 1, 2


def equality_gear(c, dif):
    "d poly / dx of a joint equality's polynomial ``c[0..4]`` at the leader's displacement ``dif``."
    return c[1] + dif * (2.0 * c[2] + dif * (3.0 * c[3] + dif * 4.0 * c[4]))


def velocity_targets(jnt_type, jnt_qposadr, jnt_dofadr, eq_rows, qpos0, invweight0, dof_to_newton, limit, qpos,
                     qvel, mode: int) -> tuple:
    """One world of ``newton_velocity_limit._targets``: (target, marked, impulse, clamped newton DOFs)."""
    nv = len(qvel)
    target, marked, impulse = np.zeros(nv), np.zeros(nv, int), np.zeros(nv)
    clamped = []
    for jnt in range(len(jnt_type)):
        if jnt_type[jnt] not in (MJ_SLIDE, MJ_HINGE):
            continue
        if any(f == jnt for f, _, _ in eq_rows):
            continue
        group = [(f, c) for f, leader, c in eq_rows if leader == jnt]
        if group and mode == MIMIC_EXEMPT:
            continue
        d_l = jnt_dofadr[jnt]
        n_l = dof_to_newton[d_l]
        if n_l < 0:
            continue
        v, cap = qvel[d_l], limit[n_l]
        over, scale = False, 1.0
        if abs(v) > cap:
            over, scale = True, cap / abs(v)
        dif = qpos[jnt_qposadr[jnt]] - qpos0[jnt_qposadr[jnt]]
        gears = []
        for f, c in group:
            gear = equality_gear(c, dif)
            gears.append((f, gear))
            n_f = dof_to_newton[jnt_dofadr[f]]
            if n_f >= 0:
                cap_f, coupled = limit[n_f], abs(gear * v)
                if abs(qvel[jnt_dofadr[f]]) > cap_f or coupled > cap_f:
                    over = True
                if coupled > cap_f:
                    scale = min(scale, cap_f / coupled)
        if not over:
            continue
        v_new = scale * v
        target[d_l], marked[d_l], impulse[d_l] = v_new, 1, (v_new - v) / invweight0[d_l]
        if group and mode == MIMIC_GROUP:
            for f, gear in gears:
                d_f = jnt_dofadr[f]
                target[d_f], marked[d_f] = gear * v_new, 1
                impulse[d_f] = (gear * v_new - qvel[d_f]) / invweight0[d_f]
        clamped.append(int(n_l))
    return target, marked, impulse, clamped


def velocity_limit_covered(capped_joint: bool, dofs, eq_rows, dof_address, exempt: bool) -> bool:
    """Whether the velocity-limit kernels cap a Newton joint with MuJoCo DOFs ``dofs``."""
    if not capped_joint:
        return False
    dofs = set(int(d) for d in dofs)
    rows = [(int(a), int(b)) for a, b in eq_rows]
    followers = {a for a, _ in rows}
    if exempt and any(int(dof_address[x]) in dofs for row in rows for x in row if x >= 0):
        return False                                    # a mimic-group member (exempt)
    for a, b in rows:
        if b < 0 and int(dof_address[a]) in dofs:
            return False                                # tied to a constant
        if b >= 0 and b in followers and int(dof_address[b]) in dofs:
            return False                                # chained: leads while following
        if b >= 0 and int(dof_address[a]) in dofs and b in followers:
            return False                                # follower of a chained leader
    return True


#: An object body faster than this [m/s] (while not fallen 10 cm below its start) is a monitor failure.
MONITOR_PEAK_MPS = 1.5


def monitor_report(ticks, labels, peaks, invalid, spawn_depth, spawn_partner, clamps, joint_qd_start, joint_labels,
                   velocity_limits) -> dict:
    """The monitor's verdict from its read-back arrays: peak speed, clamped DOFs, spawn overlaps, failed bodies."""
    peaks, invalid = np.asarray(peaks), np.asarray(invalid)
    depth, partner, clamps = np.asarray(spawn_depth), np.asarray(spawn_partner), np.asarray(clamps)
    starts = np.asarray(joint_qd_start)
    joints = [str(v) for v in joint_labels]

    def name(body):
        return "world" if body < 0 else str(labels[body])

    def dof_name(dof):
        joint = int(np.searchsorted(starts, dof, side="right")) - 1
        return joints[joint] if dof - starts[joint] == 0 else f"{joints[joint]}[{dof - starts[joint]}]"

    return dict(ticks=int(ticks), peak_level_mps=float(peaks.max(initial=0.)),
                # DOFs whose speed reached their velocity limit, and on how many solver ticks
                velocity_limit_clamps=[dict(joint=dof_name(dof), limit=float(velocity_limits[dof]), ticks=int(clamps[dof]))
                                       for dof in np.flatnonzero(clamps)],
                # every body overlapping another at the first monitored step, deepest contact each
                spawn_contacts=[dict(body=name(body), partner=name(int(partner[body])), depth_m=float(depth[body]))
                                for body in np.flatnonzero(depth > 0.0)],
                failures=[dict(body=str(label), peak_level_mps=float(peak), nonfinite=bool(bad))
                          for label, peak, bad in zip(labels, peaks, invalid) if bad or peak > MONITOR_PEAK_MPS],
                bodies=[dict(body=str(label), peak_level_mps=float(peak), nonfinite=bool(bad))
                        for label, peak, bad in zip(labels, peaks, invalid)])


