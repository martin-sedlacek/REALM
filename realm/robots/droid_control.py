"""DROID's original joint/task impedance law, independent of simulation and array backend."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from realm.robots.robot_ik.robot_ik_solver import MAX_LIN_DELTA, MAX_ROT_DELTA

KQ = (40, 30, 50, 35, 35, 25, 10)
KQD = (4, 6, 5, 5, 3, 2, 1)
KX = (400, 400, 400, 15, 15, 15)
KXD = (37, 37, 37, 2, 2, 2)
EFFORT_LIMIT = (87, 87, 87, 87, 12, 12, 12)


def impedance_effort(q, qd, target, jacobian, kq, kqd, kx, kxd, limits, compensation=0):
    """(JᵀKxJ + Kq)(q*−q) − (JᵀKxdJ + Kqd)qd, clipped after compensation.

    NumPy or torch; gains are diagonal vectors, targets have zero speed."""
    error = target - q
    cart_error = (jacobian @ error[..., None])[..., 0]
    cart_speed = (jacobian @ qd[..., None])[..., 0]
    task = (jacobian.swapaxes(-1, -2) @ (kx * cart_error - kxd * cart_speed)[..., None])[..., 0]
    return (kq * error - kqd * qd + task + compensation).clip(-limits, limits)


def pose_delta(command, position, quat_xyzw, mode):
    """DROID's Euler command semantics and per-step normalization, for one env.

    The rotation error is DROID's ``angle_diff``: ``target * current⁻¹`` as extrinsic xyz Euler (a base-frame
    angular velocity); component-wise Euler subtraction diverges at large yaw."""
    return pose_deltas(np.asarray(command, float)[None], np.asarray(position)[None],
                       np.asarray(quat_xyzw)[None], mode)[0]


def pose_deltas(commands, positions, quats_xyzw, mode):
    """:func:`pose_delta` per row; row-wise SciPy, 1-D norms and Python ``max(1.0, ·)`` keep it bit-identical."""
    command = np.array(commands, float)
    if mode == "ee_absolute":
        rotation = Rotation.from_euler("xyz", command[:, 3:6]) * Rotation.from_quat(quats_xyzw).inv()
        delta = np.concatenate([command[:, :3] - positions, rotation.as_euler("xyz")], axis=1)
    elif mode == "ee_delta":
        delta = command
    else:
        raise ValueError(f"unknown DROID EE mode {mode!r}")
    for axes, limit in ((slice(0, 3), MAX_LIN_DELTA), (slice(3, 6), MAX_ROT_DELTA)):
        scale = np.array([np.linalg.norm(row) for row in delta[:, axes]]) / limit
        delta[:, axes] /= np.where(scale > 1.0, scale, 1.0)[:, None]
    return delta


#: The reference Panda (arm and Franka hand) of DROID's Coriolis term: MuJoCo XML, read by both implementations.
PANDA_XML = "robot_ik/franka/panda.xml"


def _xml_rotation(element):
    "Rotation matrix of a MuJoCo element's ``quat`` (wxyz, normalised as MuJoCo does) or intrinsic-xyz ``euler``."
    if element.get("quat") is not None:
        w, x, y, z = (float(v) for v in element.get("quat").split())
        return Rotation.from_quat([x, y, z, w]).as_matrix()
    if element.get("euler") is not None:
        return Rotation.from_euler("XYZ", [float(v) for v in element.get("euler").split()]).as_matrix()
    return np.eye(3)


def _xml_inertial(body):
    "(mass, centre of mass, inertia about it) of a body's ``inertial`` in the body frame; zeros without one."
    inertial = body.find("inertial")
    if inertial is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    if inertial.get("fullinertia") is not None:
        xx, yy, zz, xy, xz, yz = (float(v) for v in inertial.get("fullinertia").split())
        inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    else:
        inertia = np.diag([float(v) for v in inertial.get("diaginertia").split()])
    rotation = _xml_rotation(inertial)
    return (float(inertial.get("mass")), np.array([float(v) for v in inertial.get("pos", "0 0 0").split()]),
            rotation @ inertia @ rotation.T)


def panda_chain(xml_text: str | None = None) -> dict:
    """The reference Panda's jointed links as float64 arrays, for :func:`coriolis_rne`.

    ``rotation`` / ``offset`` (7, 3, 3) / (7, 3): each link's frame at q = 0 in its jointed parent's (the root body's
    for the first); ``mass`` (7,), ``com`` (7, 3) and ``inertia`` (7, 3, 3) about the centre of mass, in the link
    frame. Jointless bodies (the hand) are welded into their jointed parent; every joint is a hinge about its link's
    z axis through its origin, which the parse checks."""
    root = ET.fromstring(xml_text if xml_text is not None else (Path(__file__).parent / PANDA_XML).read_text())
    if (root.find("compiler") is None or root.find("compiler").get("angle") != "radian"
            or root.find("compiler").get("eulerseq") not in (None, "xyz")):
        raise ValueError("the reference Panda must use radians and MuJoCo's default euler sequence")
    links = []

    def walk(body, rotation, offset, parent):
        "``rotation`` / ``offset``: this body's frame in the frame of ``parent`` (the last jointed link, or None)."
        joints = body.findall("joint")
        if len(joints) > 1 or any(j.get("type", "hinge") != "hinge" or j.get("axis") != "0 0 1"
                                  or j.get("pos", "0 0 0") != "0 0 0" for j in joints):
            raise ValueError(f"{body.get('name')}: expected at most one z hinge at the body origin")
        mass, com, inertia = _xml_inertial(body)
        if joints:
            link = dict(rotation=rotation, offset=offset, parts=[(mass, com, inertia)])
            links.append(link)
            parent, rotation, offset = link, np.eye(3), np.zeros(3)
        elif parent is not None:
            parent["parts"].append((mass, rotation @ com + offset, rotation @ inertia @ rotation.T))
        for child in body.findall("body"):
            child_rotation = _xml_rotation(child)
            child_offset = np.array([float(v) for v in child.get("pos", "0 0 0").split()])
            walk(child, rotation @ child_rotation, rotation @ child_offset + offset, parent)

    # The root body (panda_link0) is fixed to the world; its own inertia never moves.
    base = root.find("worldbody").find("body")
    walk(base, np.eye(3), np.zeros(3), None)
    if len(links) != 7:
        raise ValueError(f"expected 7 jointed links, found {len(links)}")
    out = dict(rotation=[], offset=[], mass=[], com=[], inertia=[])
    for link in links:
        masses = np.array([m for m, _, _ in link["parts"]])
        com = sum(m * c for m, c, _ in link["parts"]) / masses.sum()
        # Parallel-axis theorem: each part's inertia about the welded centre of mass.
        inertia = sum(i + m * (np.dot(c - com, c - com) * np.eye(3) - np.outer(c - com, c - com))
                      for m, c, i in link["parts"])
        for key, value in (("rotation", link["rotation"]), ("offset", link["offset"]), ("mass", masses.sum()),
                           ("com", com), ("inertia", inertia)):
            out[key].append(value)
    return {key: np.asarray(value, np.float64) for key, value in out.items()}


def _cross(a, b):
    "Row-wise cross product of (..., 3) NumPy arrays or torch tensors."
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    xp = _namespace(a)
    return xp.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), -1)


def _namespace(array):
    "``numpy`` for an ndarray, else ``torch`` (already imported: the array is a tensor)."
    return np if isinstance(array, np.ndarray) else sys.modules["torch"]


def coriolis_rne(q, qd, chain: dict):
    """C(q, qd) qd of :func:`panda_chain` per env: MuJoCo's qfrc_bias(q, qd) - qfrc_bias(q, 0), shape (n, 7).

    Recursive Newton-Euler with zero joint acceleration and no gravity, in the root frame and vectorised over the
    links except the forward kinematics. NumPy or torch (any device); ``chain`` holds arrays of the same kind,
    dtype and device as ``q`` (float64 for the reference values)."""
    xp = _namespace(q)
    cos, sin = xp.cos(q), xp.sin(q)
    zero, one = xp.zeros_like(q), xp.ones_like(q)
    spin = xp.stack((xp.stack((cos, -sin, zero), -1), xp.stack((sin, cos, zero), -1),
                     xp.stack((zero, zero, one), -1)), -2)                         # (n, 7, 3, 3) Rz(q)
    fixed = chain["rotation"]
    rotations, origins = [], []
    rotation, origin = None, chain["offset"][0] + zero[:, :3]
    for i in range(7):
        local = fixed[i] @ spin[:, i]
        if rotation is None:
            rotation = local
        else:
            origin = origin + (rotation @ chain["offset"][i][:, None])[..., 0]
            rotation = rotation @ local
        rotations.append(rotation)
        origins.append(origin)
    rotation, origin = xp.stack(rotations, 1), xp.stack(origins, 1)                # (n, 7, 3, 3), (n, 7, 3)
    axis = rotation[..., 2]                                                       # joint axes (Rz keeps z)
    rate = qd[..., None]
    omega = xp.cumsum(axis * rate, 1)                                             # link angular velocities
    axis_rate = _cross(omega - axis * rate, axis)                                 # d/dt of each joint axis
    alpha = xp.cumsum(axis_rate * rate, 1)                                        # angular accelerations
    sweep = xp.cumsum(_cross(axis, origin) * rate, 1)
    origin_speed = _cross(omega, origin) - sweep                                  # joint origins' velocities
    com = origin + (rotation @ chain["com"][..., None])[..., 0]
    com_speed = _cross(omega, com) - sweep
    sweep_rate = xp.cumsum((_cross(axis_rate, origin) + _cross(axis, origin_speed)) * rate, 1)
    com_acceleration = _cross(alpha, com) + _cross(omega, com_speed) - sweep_rate
    force = chain["mass"][:, None] * com_acceleration
    inertia = rotation @ chain["inertia"] @ rotation.swapaxes(-1, -2)
    spin_momentum = (inertia @ omega[..., None])[..., 0]
    moment = (inertia @ alpha[..., None])[..., 0] + _cross(omega, spin_momentum) + _cross(com, force)
    # Each joint carries the links from itself outwards: suffix sums, taken about its origin.
    force_sum, moment_sum = xp.cumsum(force, 1), xp.cumsum(moment, 1)
    force_out = force + force_sum[:, -1:] - force_sum
    moment_out = moment + moment_sum[:, -1:] - moment_sum
    return ((moment_out - _cross(origin, force_out)) * axis).sum(-1)


class TorchCoriolis:
    """DROID's Coriolis term on the simulator's device: :func:`coriolis_rne` in float64 on the state as read, so the
    control tick neither copies the state to the host nor waits for the queued physics.

    On CUDA the recursion (about 70 small kernels) is captured once per batch shape in a CUDA graph and replayed:
    the same kernels on the same values, one launch instead of seventy."""

    def __init__(self, torch, device, graphs: bool = True):
        "``torch``: the caller's torch module (this module stays host-importable)."
        self.torch = torch
        self.chain = {key: torch.as_tensor(value, device=device) for key, value in panda_chain().items()}
        self.graphs = graphs
        self._captured = {}   # (shape, dtype) -> (graph, static q, static qd, static output)

    def _eager(self, q, qd):
        return coriolis_rne(q.double(), qd.double(), self.chain).to(q.dtype)

    def __call__(self, q, qd):
        if not (self.graphs and q.is_cuda):
            return self._eager(q, qd)
        key = (tuple(q.shape), q.dtype)
        if key not in self._captured:
            self._captured[key] = self._capture(q, qd)
        graph, static_q, static_qd, out = self._captured[key]
        static_q.copy_(q)
        static_qd.copy_(qd)
        graph.replay()
        return out.clone()

    def _capture(self, q, qd):
        torch = self.torch
        static_q, static_qd = q.detach().clone(), qd.detach().clone()
        side = torch.cuda.Stream(device=q.device)
        side.wait_stream(torch.cuda.current_stream(q.device))
        with torch.cuda.stream(side):        # warm-up off the capture, as torch.cuda.graphs asks
            self._eager(static_q, static_qd)
        torch.cuda.current_stream(q.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):   # other threads may call CUDA
            out = self._eager(static_q, static_qd)
        return graph, static_q, static_qd, out


class DroidController:
    def __init__(self, robot, arm_ids, ee_id, compensate, timings=None):
        import torch
        from realm.common.performance import Timings

        self.timings = timings or Timings()
        self.robot, self.arm_ids, self.ee_id = robot, list(arm_ids), ee_id
        self.jacobian_row = ee_id - int(robot.is_fixed_base)
        self.jacobian_columns = [i + robot.num_base_dofs for i in self.arm_ids]
        device = robot.data.joint_pos.torch.device
        self.coriolis = TorchCoriolis(torch, device) if compensate else None
        self.gains = [torch.tensor(v, device=device) for v in (KQ, KQD, KX, KXD, EFFORT_LIMIT)]
        # device-resident: a list index is a blocking host-to-device copy behind the queued physics
        self.arm_index = torch.tensor(self.arm_ids, device=device)
        self.jacobian_index = torch.tensor(self.jacobian_columns, device=device)

    def apply(self, target):
        import torch
        from isaaclab.utils.math import matrix_from_quat

        # Isaac Lab 3.0.0: base_articulation_data.py:883; base_articulation.py:1839.
        # VERIFY-IN-CONTAINER: joint order, EE-link Jacobian and substep effort tracking.
        robot, ids = self.robot, self.arm_ids
        with self.timings.measure("control_state"):
            q, qd = robot.data.joint_pos.torch[:, self.arm_index], robot.data.joint_vel.torch[:, self.arm_index]
            jacobian = robot.data.body_link_jacobian_w.torch[:, self.jacobian_row][:, :, self.jacobian_index]
            rotation = matrix_from_quat(robot.data.root_pose_w.torch[:, 3:7]).transpose(1, 2)
            jacobian = torch.cat((rotation @ jacobian[:, :3], rotation @ jacobian[:, 3:]), dim=1)
        compensation = 0
        if self.coriolis is not None:
            with self.timings.measure("control_dynamics"):
                compensation = self.coriolis(q, qd)
        with self.timings.measure("control_effort"):
            effort = impedance_effort(q, qd, target, jacobian, *self.gains, compensation)
            robot.set_joint_effort_target_index(target=effort, joint_ids=ids)

    def close(self):
        self.coriolis = None
