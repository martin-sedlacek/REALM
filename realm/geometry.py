"""Pure pose/rotation math shared across REALM: numpy and scipy only, no simulator.

Poses are (x, y, z, roll, pitch, yaw); quaternions xyzw unless the name ends in `_wxyz` (the shared engine's
hand-rolled conversions, kept verbatim because the plans they produce are the benchmark).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm

#: Smallest body quaternion norm read as a pose: the solver's are unit to float32 rounding (~1e-7), so a norm below
#: this is a corrupt or unwritten pose; it also keeps clear of float64 underflow to scipy's zero-norm refusal.
POSE_QUAT_MIN_NORM = 1e-3


def usable_poses(pos, quat) -> np.ndarray:
    """(N,) bool from body poses (N, B, 3) / (N, B, 4), any quaternion order: every body finite, quaternion norm
above ``POSE_QUAT_MIN_NORM``."""
    finite = np.isfinite(pos).all(axis=(1, 2)) & np.isfinite(quat).all(axis=(1, 2))
    with np.errstate(invalid="ignore", over="ignore"):
        normed = (np.linalg.norm(quat, axis=2) > POSE_QUAT_MIN_NORM).all(axis=1)
    return finite & normed


def checked_poses(pos, quat, identity) -> tuple:
    """(``pos``, ``quat``, (N,) faults) for N poses (N, 3) / (N, 4): a pose that is not :func:`usable_poses` becomes
the zero position and ``identity`` (in ``quat``'s order), for the conversion only; its env ends PHYSICS_NAN."""
    faults = ~usable_poses(pos[:, None], quat[:, None])
    if faults.any():
        pos, quat = np.array(pos, copy=True), np.array(quat, copy=True)
        pos[faults], quat[faults] = 0.0, identity
    return pos, quat, faults


# DROID policies act in the robot (arm-base) frame; base_height is the column under the arm.
def world_to_robot(action, robot_pos, robot_yaw, base_height=0.0):
    action = action.copy()
    cos_y, sin_y = np.cos(robot_yaw), np.sin(robot_yaw)
    dx = action[0] - robot_pos[0]
    dy = action[1] - robot_pos[1]
    action[0] = cos_y * dx + sin_y * dy
    action[1] = -sin_y * dx + cos_y * dy
    action[2] = action[2] - robot_pos[2] - base_height
    R_base_inv = Rotation.from_euler('z', robot_yaw).inv()
    R_world = Rotation.from_euler('xyz', action[3:6])
    action[3:6] = (R_base_inv * R_world).as_euler('xyz')
    return action


# Euler is extrinsic xyz in radians, as scipy uses.
def quat_to_euler_xyz(quat_xyzw) -> np.ndarray:
    return Rotation.from_quat(quat_xyzw).as_euler("xyz")


def euler_xyz_to_quat(euler_xyz) -> list[float]:
    return [float(v) for v in Rotation.from_euler("xyz", euler_xyz).as_quat()]


def yaw_quat(yaw_rad: float) -> list[float]:
    return euler_xyz_to_quat([0.0, 0.0, yaw_rad])


def add_rotation_noise(rng, current_quat_xyzw, noise_std_xyz, min_xyz=None, max_xyz=None,
                       noise_mean=(0.0, 0.0, 0.0)) -> list[float]:
    """N(mean, std) added per euler-xyz axis (3 normal draws); clipped only when BOTH bounds are given."""
    current_euler = quat_to_euler_xyz(current_quat_xyzw)
    noise = rng.normal(loc=np.asarray(noise_mean, float), scale=np.asarray(noise_std_xyz, float))
    new_euler = current_euler + noise
    if min_xyz is not None and max_xyz is not None:
        new_euler = np.clip(new_euler, a_min=min_xyz, a_max=max_xyz)
    return euler_xyz_to_quat(new_euler)


def compose_pose(parent_pos, parent_quat, child_pos, child_quat):
    """child-in-parent composed onto parent-in-world -> (pos list, quat list), both world."""
    rp = Rotation.from_quat(parent_quat)
    pos = np.asarray(parent_pos, float) + rp.apply(np.asarray(child_pos, float))
    quat = (rp * Rotation.from_quat(child_quat)).as_quat()
    return [float(v) for v in pos], [float(v) for v in quat]


def camera_pose_in_env(cam_pos_base, cam_quat_base, robot) -> tuple[list[float], list[float]]:
    """Arm-base (panda_link0) extrinsics -> env frame, on the robot pose raised by ``base_height``."""
    base_pos = [robot.position[0], robot.position[1], robot.position[2] + robot.base_height]
    return compose_pose(base_pos, robot.orientation, cam_pos_base, cam_quat_base)


def quat_to_matrix_xyzw(quat_xyzw) -> np.ndarray:
    return Rotation.from_quat(quat_xyzw).as_matrix()


def quat_rows_xyzw(quat_xyzw):
    "The rows of the rotation matrix of a (normalised) xyzw quaternion, pure Python."
    x, y, z, w = quat_xyzw
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


def quat_to_matrix_xyzw_unnormalized(quat_xyzw):
    "Rotation matrix of a unit xyzw quaternion, without normalization."
    x, y, z, w = (float(v) for v in quat_xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rotate_extent(extent, quat_xyzw) -> list[float]:
    """Axis-aligned extent of an ``extent``-sized box after rotating it by ``quat_xyzw``."""
    m = np.abs(Rotation.from_quat(quat_xyzw).as_matrix())
    return [float(v) for v in pm.matmul(m, np.asarray(extent, float))]


def quat_mul_wxyz(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_to_matrix_wxyz(q):
    """Rotation matrices for one wxyz quaternion or an array of them, without normalization."""
    q = np.asarray(q)
    w, x, y, z = q if q.ndim == 1 else np.moveaxis(q, -1, 0)
    matrix = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return matrix if matrix.ndim == 2 else np.moveaxis(matrix, (0, 1), (-2, -1))


def transformed_bounds(points, positions, quaternions):
    """World AABBs for one local point cloud across a batch of wxyz poses."""
    rotations = quat_to_matrix_wxyz(np.asarray(quaternions, float))
    world = points @ rotations.transpose(0, 2, 1) + np.asarray(positions)[:, None]
    return np.stack((world.min(axis=1), world.max(axis=1)), axis=1)


#: How far (m) an object's underside may sit from the belt top and still ride the belt.
BELT_CONTACT_TOLERANCE = 0.015


def conveyor_mask(boxes, origins, belt):
    """Contact-footprint mask for a belt on the planar environment grid."""
    centre = (boxes[:, 0]+boxes[:, 1])/2 - origins
    on = ((np.abs(boxes[:, 0, 2]-belt["top"]) < BELT_CONTACT_TOLERANCE)
          & (np.abs(centre[:, 0]-belt["cx"]) < belt["hw"])
          & (np.abs(centre[:, 1]-belt["cy"]) < belt["hl"]))
    if belt["stop"] is not None:
        on &= ((centre[:, :2]-belt["stop"]) * belt["v"]).sum(axis=1) < 0
    return on


def matrix_to_quat_wxyz(R):
    "Rotation matrix -> unit quaternion (w, x, y, z)."
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        ]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return tuple(float(v) for v in q / pm.norm(q))


def xyzw_to_wxyz(q):
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def rot6(R):
    "The 6D rotation of a matrix: its first two columns."
    return np.concatenate([R[:, 0], R[:, 1]])


def from_rot6(v):
    "Gram-Schmidt: a rotation matrix from two (possibly not orthonormal) predicted columns."
    a, b = np.asarray(v[:3], float), np.asarray(v[3:6], float)
    x = a / np.linalg.norm(a)
    b = b - (b @ x) * x
    y = b / np.linalg.norm(b)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def transform(R, p):
    "The 4x4 homogeneous transform of rotation ``R`` and translation ``p``."
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def min_jerk(t):
    "Minimum-jerk progress (0..1) at normalised time t."
    return 10 * t**3 - 15 * t**4 + 6 * t**5
