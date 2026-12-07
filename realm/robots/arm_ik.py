"Damped-least-squares IK for one G1 arm to the Dex1 end-effector frame."

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from realm import plan_math as pm
from realm.robots import g1_spec as g1


@dataclass
class IKResult:
    q: np.ndarray  # 7 arm joints
    pos_err: float  # metres
    approach_err: float  # radians between the achieved and wanted approach axis
    finger_err: float  # radians between the achieved and wanted finger axis (0 when not constrained)
    ok: bool


class ArmIK:
    def __init__(self, model="g1s", side="left"):
        self.kin = g1.kinematics(model)
        self.side = side
        self.names = g1.arm_joint_names(side)
        lim = [self.kin.joints[n]["limit"] for n in self.names]
        self.lo = np.array([v[0] for v in lim])
        self.hi = np.array([v[1] for v in lim])
        self.base_link = g1.DEX1_BASE_LINK.format(side=side)
        chain, link = [], self.base_link
        while link != g1.TORSO_LINK:
            j = self.kin.parent_joint[link]
            idx = self.names.index(j["name"]) if j["name"] in self.names else None
            assert idx is not None or j["type"] == "fixed", (
                f"unexpected moving joint {j['name']} on the arm chain"
            )
            chain.append((j["origin"], j["axis"] if idx is not None else None, idx))
            link = j["parent"]
        self.chain = chain[::-1]

    def _frames(self, q):
        "End-effector pose (4x4) and each arm joint's (axis, origin) in the torso frame."
        T = np.eye(4)
        joints = [None] * 7
        for origin, axis, idx in self.chain:
            T = pm.matmul(T, origin)
            if idx is not None:
                joints[idx] = (pm.matmul(T[:3, :3], axis), T[:3, 3].copy())
                T = pm.matmul(T, self.kin._transform(g1._axis_angle(axis, q[idx]), [0, 0, 0]))
        E = T.copy()
        E[:3, 3] = T[:3, 3] + T[:3, 0] * g1.EEF_X
        return E, joints

    def posture_ok(self, q, table_z=0.03):
        sign = 1.0 if self.side == "left" else -1.0
        _, joints = self._frames(q)
        for p in (joints[3][1], joints[4][1]):  # elbow, wrist roll
            if p[0] < 0.13 and sign * p[1] < 0.16:
                return False
        return joints[3][1][2] > table_z + 0.04

    def fk(self, q):
        "4x4 pose of the end-effector frame (Dex1 base, origin shifted EEF_X along its x) in the torso frame."
        return self._frames(q)[0]

    def _residual(self, q, pos, approach, finger, w_rot):
        return self._pose_residual(self.fk(q), pos, approach, finger, w_rot)

    @staticmethod
    def _pose_residual(T, pos, approach, finger, w_rot):
        r = [pos - T[:3, 3]]
        r.append(w_rot * np.cross(T[:3, 0], approach))
        if finger is not None:
            f = finger if pm.dot(T[:3, 1], finger) >= 0 else -finger
            r.append(w_rot * np.cross(T[:3, 1], f))
        return np.concatenate(r)

    def solve(
        self,
        pos,
        approach,
        finger=None,
        q0=None,
        w_rot=0.15,
        iters=200,
        damping=0.02,
        tol_pos=0.004,
        tol_ang=np.deg2rad(8),
        q_rest=None,
        w_rest=0.2,
    ):
        pos = np.asarray(pos, float)
        approach = np.asarray(approach, float) / pm.norm(approach)
        finger = (
            None
            if finger is None
            else np.asarray(finger, float) / pm.norm(finger)
        )
        q = np.clip(
            np.asarray(q0 if q0 is not None else (self.lo + self.hi) / 2, float),
            self.lo,
            self.hi,
        )
        for it in range(iters):
            E, joints = self._frames(q)
            r = self._pose_residual(E, pos, approach, finger, w_rot)
            if (
                pm.norm(r[:3]) < tol_pos * 0.5
                and pm.norm(r[3:]) < w_rot * tol_ang * 0.5
                and (q_rest is None or it > 30)
            ):
                break
            p, x_ax, y_ax = E[:3, 3], E[:3, 0], E[:3, 1]
            axes, origins = np.asarray(joints).transpose(1, 0, 2)
            rows = []
            Jp = np.cross(axes, p - origins).T
            rows.append(Jp)
            Ja = np.cross(np.cross(axes, x_ax), approach).T
            rows.append(-w_rot * Ja)
            if finger is not None:
                f = finger if pm.dot(y_ax, finger) >= 0 else -finger
                Jf = np.cross(np.cross(axes, y_ax), f).T
                rows.append(-w_rot * Jf)
            J = np.concatenate(rows, axis=0)
            JJ = pm.dls_gain(J, damping)
            step = pm.exact_matmul(JJ, r)
            if q_rest is not None:
                rest = w_rest * (np.asarray(q_rest, float) - q)
                step = step + pm.exact_matmul(np.eye(7) - pm.exact_matmul(JJ, J), rest)
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.lo, self.hi)
        T = self.fk(q)
        pe = float(pm.norm(pos - T[:3, 3]))
        ae = float(pm.arccos(np.clip(pm.dot(T[:3, 0], approach), -1, 1)))
        fe = (
            0.0
            if finger is None
            else float(pm.arccos(np.clip(abs(pm.dot(T[:3, 1], finger)), -1, 1)))
        )
        return IKResult(q, pe, ae, fe, pe < tol_pos and ae < tol_ang and fe < tol_ang)
