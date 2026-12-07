"""Exact NumPy G1 arm IK (realm/robots/arm_ik.py) equivalence against the original scalar Jacobian and solve loop.

The reference keeps the scalar per-joint Jacobian; its step uses realm.plan_math like the solver (A40: no LAPACK
inverse, whose last bits depend on the host CPU)."""

from __future__ import annotations

import numpy as np
import pytest

from realm import plan_math as pm
from realm.robots.arm_ik import ArmIK, IKResult


class ScalarArmIK(ArmIK):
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
            r = self._residual(q, pos, approach, finger, w_rot)
            if (
                pm.norm(r[:3]) < tol_pos * 0.5
                and pm.norm(r[3:]) < w_rot * tol_ang * 0.5
                and (q_rest is None or it > 30)
            ):
                break
            E, joints = self._frames(q)
            p, x_ax, y_ax = E[:3, 3], E[:3, 0], E[:3, 1]
            rows = []
            Jp = np.stack([np.cross(z, p - o) for z, o in joints], axis=1)
            rows.append(Jp)
            Ja = np.stack(
                [np.cross(np.cross(z, x_ax), approach) for z, _ in joints], axis=1
            )
            rows.append(-w_rot * Ja)
            if finger is not None:
                f = finger if pm.dot(y_ax, finger) >= 0 else -finger
                Jf = np.stack(
                    [np.cross(np.cross(z, y_ax), f) for z, _ in joints], axis=1
                )
                rows.append(-w_rot * Jf)
            J = np.concatenate(rows, axis=0)
            JJ = pm.dls_gain(J, damping)
            step = pm.exact_matmul(JJ, r)
            if q_rest is not None:
                step = step + pm.exact_matmul(np.eye(7) - pm.exact_matmul(JJ, J),
                                              w_rest * (np.asarray(q_rest, float) - q))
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


@pytest.mark.parametrize("model", ["g1s", "g1d"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_vectorized_ik_preserves_every_iterate_and_result(model, side):
    reference, actual = ScalarArmIK(model, side), ArmIK(model, side)
    rng = np.random.default_rng(157)
    for index in range(8):
        q = rng.uniform(reference.lo, reference.hi)
        target = reference.fk(q)
        kwargs = dict(pos=target[:3, 3] + rng.uniform(-.03, .03, 3),
                      approach=target[:3, 0], finger=target[:3, 1] if index % 2 else None,
                      q0=q, iters=45)
        if index % 3 == 0:
            kwargs.update(q_rest=(reference.lo + reference.hi) / 2)
        traces = []
        for solver in (reference, actual):
            path, current = [], []
            frames = solver._frames
            residual = solver._pose_residual

            def record(q, frames=frames, current=current):
                current[:] = [q.tobytes()]
                return frames(q)

            def record_residual(*args, residual=residual, current=current, path=path):
                path.append(current[0])
                return residual(*args)

            solver._frames = record
            solver._pose_residual = record_residual
            result = solver.solve(**kwargs)
            solver._frames = frames
            del solver._pose_residual
            traces.append((path, result))
        assert traces[0][0] == traces[1][0]
        left, right = traces[0][1], traces[1][1]
        assert left.q.tobytes() == right.q.tobytes()
        assert (left.pos_err, left.approach_err, left.finger_err, left.ok) == (
            right.pos_err, right.approach_err, right.finger_err, right.ok)

