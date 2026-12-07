"""Unitree's dual-arm G1 IK: one casadi/ipopt problem over both arms' 14 joints, and their moving filter."""

from __future__ import annotations

import numpy as np

try:
    import casadi
except ImportError:  # optional transport dependency: only G1DualArmIK needs it
    casadi = None

from realm.robots.arm_ik import ArmIK
from realm.robots import g1_spec as g1

W_POS, W_ROT, W_REG, W_SMOOTH = 50.0, 1.0, 0.02, 0.1
FILTER_WEIGHTS = (0.4, 0.3, 0.2, 0.1)
#: Both arms' joints, [left 7, right 7].
ARM_JOINTS = 14


def _homogeneous(R, p):
    "The casadi 4x4 transform of rotation ``R`` and translation ``p``."
    return casadi.vertcat(casadi.horzcat(R, p), casadi.DM([[0, 0, 0, 1]]))


def _rot_sx(axis, angle):
    "Rodrigues rotation about a fixed unit axis by a casadi angle."
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = casadi.DM([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return casadi.DM.eye(3) + casadi.sin(angle) * K + (1 - casadi.cos(angle)) * (K @ K)


def _log3(R):
    "so(3) log of a casadi rotation matrix (pinocchio's log3, smooth through the identity)."
    v = 0.5 * casadi.vertcat(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
    s = casadi.sqrt(casadi.sumsqr(v) + 1e-12)
    theta = casadi.atan2(s, 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1))
    return v * theta / s


class WeightedMovingFilter:
    def __init__(self, weights=FILTER_WEIGHTS):
        self.w = np.asarray(weights, float)
        self.buf = []
        self.out = None

    def reset(self):
        self.buf, self.out = [], None

    def __call__(self, x):
        x = np.asarray(x, float)
        if not (self.buf and np.array_equal(x, self.buf[0])):
            self.buf.insert(0, x)
            del self.buf[len(self.w) :]
            self.out = (
                x
                if len(self.buf) < len(self.w)
                else np.tensordot(self.w, np.stack(self.buf), axes=1)
            )
        return self.out


class G1DualArmIK:
    def __init__(self, model="g1s", ee_x=g1.TCP_X):
        if casadi is None:
            raise ImportError("UnifoLM's dual-arm IK needs casadi")
        self.arms = {s: ArmIK(model, s) for s in g1.SIDES}
        self.ee_x = ee_x
        q = casadi.SX.sym("q", ARM_JOINTS)
        poses = [self._fk_sx(self.arms[s], q[7 * k : 7 * k + 7]) for k, s in enumerate(g1.SIDES)]
        self.fk_fn = casadi.Function("fk", [q], [poses[0], poses[1]])
        self.lo = np.r_[self.arms["left"].lo, self.arms["right"].lo]
        self.hi = np.r_[self.arms["left"].hi, self.arms["right"].hi]

        opti = casadi.Opti()
        self.var_q = opti.variable(ARM_JOINTS)
        self.q_last = opti.parameter(ARM_JOINTS)
        self.tf = [opti.parameter(4, 4), opti.parameter(4, 4)]
        Tl, Tr = self.fk_fn(self.var_q)
        trans = casadi.sumsqr(Tl[:3, 3] - self.tf[0][:3, 3]) + casadi.sumsqr(Tr[:3, 3] - self.tf[1][:3, 3])
        rot = (casadi.sumsqr(_log3(Tl[:3, :3] @ self.tf[0][:3, :3].T))
               + casadi.sumsqr(_log3(Tr[:3, :3] @ self.tf[1][:3, :3].T)))
        opti.subject_to(opti.bounded(self.lo, self.var_q, self.hi))
        opti.minimize(
            W_POS * trans
            + W_ROT * rot
            + W_REG * casadi.sumsqr(self.var_q)
            + W_SMOOTH * casadi.sumsqr(self.var_q - self.q_last)
        )
        opti.solver(
            "ipopt",
            {
                "ipopt": {"print_level": 0, "max_iter": 50, "tol": 1e-6, "sb": "yes"},
                "print_time": False,
                "calc_lam_p": False,
            },
        )
        self.opti = opti

    def _fk_sx(self, arm, q):
        "4x4 casadi pose of the controlled frame (Dex1 base + ee_x along x) in the torso frame."
        T = casadi.DM.eye(4)
        for origin, axis, idx in arm.chain:
            T = T @ casadi.DM(origin)
            if idx is not None:
                T = T @ _homogeneous(_rot_sx(axis, q[idx]), casadi.DM.zeros(3, 1))
        return _homogeneous(T[:3, :3], T[:3, 3] + T[:3, 0] * self.ee_x)

    def fk(self, q14):
        "(left, right) 4x4 numpy poses of the controlled frames for 14 arm joints [left 7, right 7]."
        Tl, Tr = self.fk_fn(np.asarray(q14, float))
        return np.array(Tl), np.array(Tr)

    def solve(self, T_left, T_right, q_now):
        "Joint targets (14,) and ipopt convergence for two 4x4 targets, warm-started from and smoothed toward ``q_now``."
        q_now = np.clip(np.asarray(q_now, float), self.lo, self.hi)
        self.opti.set_initial(self.var_q, q_now)
        self.opti.set_value(self.q_last, q_now)
        self.opti.set_value(self.tf[0], np.asarray(T_left, float))
        self.opti.set_value(self.tf[1], np.asarray(T_right, float))
        try:
            self.opti.solve()
            return np.asarray(self.opti.value(self.var_q), float).reshape(ARM_JOINTS), True
        except RuntimeError:
            return np.asarray(self.opti.debug.value(self.var_q), float).reshape(ARM_JOINTS), False
