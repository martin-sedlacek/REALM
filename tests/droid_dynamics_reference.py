"""The CPU MuJoCo reference of DROID's Coriolis term (moved from realm/robots/droid_control.py in P5c).

Container only: needs ``mujoco``. The runtime computes the same term with ``TorchCoriolis``."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from realm.robots.droid_control import PANDA_XML

#: The directory ``PANDA_XML`` is relative to.
PANDA_DIR = Path(__file__).resolve().parents[1] / "realm" / "robots"


class DroidDynamics:
    """DROID's Coriolis term on a CPU MuJoCo model of ``n`` independent welded Pandas (never stepped): the path the
    runtime took until P5c-B (a readback and MuJoCo every tick), kept as the reference ``coriolis_rne`` is pinned
    against (tests/test_droid_mujoco.py, tests/test_droid_torch.py, tests/golden/droid_coriolis.json).

    Each copy's tree root is its own ``panda_link0``, so every env's RNE is bitwise the single-arm model's."""

    def __init__(self):
        import mujoco

        self.mj = mujoco
        self.xml = (PANDA_DIR / PANDA_XML).read_text()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.batches = {}

    def _batch(self, n):
        if n not in self.batches:
            head, rest = self.xml.split("<worldbody>", 1)
            body = rest.split("</worldbody>", 1)[0]
            # Actuators are dropped: they never enter qfrc_bias.
            copies = "".join(re.sub(r'name="([^"]+)"', lambda m, i=i: f'name="env{i}_{m.group(1)}"', body)
                             for i in range(n))
            model = self.mj.MjModel.from_xml_string(f"{head}<worldbody>{copies}</worldbody>\n</mujoco>\n")
            assert model.nq == model.nv == 7 * n
            self.batches[n] = model, self.mj.MjData(model), np.empty(7 * n), np.empty(7 * n)
        return self.batches[n]

    def coriolis(self, q, qd):
        """C(q, qd) qd per env: qfrc_bias(q, qd) - qfrc_bias(q, 0), float64, shape (n, 7)."""
        q, qd = np.asarray(q, np.float64), np.asarray(qd, np.float64)
        n = len(q)
        model, data, bias, gravity = self._batch(n)
        mj = self.mj
        data.qpos[:], data.qvel[:] = q.reshape(-1), qd.reshape(-1)
        # MuJoCo engine_forward.c: of mj_fwdPosition/mj_fwdVelocity, qfrc_bias needs only the
        # kinematics, the com-based quantities and the velocity-only RNE.
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_comVel(model, data)
        mj.mj_rne(model, data, 0, bias)
        data.qvel[:] = 0
        mj.mj_comVel(model, data)
        mj.mj_rne(model, data, 0, gravity)
        return (bias - gravity).reshape(n, 7)

    def close(self):
        self.batches.clear()
