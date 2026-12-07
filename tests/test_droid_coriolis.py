"""DROID's device Coriolis term (``coriolis_rne`` on ``panda_chain``) on the host, NumPy only.

tests/golden/droid_coriolis.json holds 24 random states and the Coriolis term the MuJoCo reference
(``DroidDynamics``) computed for them in the container; tests/test_droid_mujoco.py compares the two live there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from realm.robots.droid_control import coriolis_rne, panda_chain

GOLDEN = Path(__file__).parent / "golden" / "droid_coriolis.json"
#: The bound tests/test_droid_mujoco.py CORIOLIS_ATOL states [N m]: MuJoCo's iterative inertia diagonalisation.
CORIOLIS_ATOL = 5e-7


@pytest.fixture(scope="module")
def chain():
    return panda_chain()


def test_matches_the_mujoco_reference_values(chain):
    rows = json.loads(GOLDEN.read_text())["rows"]
    q, qd, expected = (np.array([row[key] for row in rows]) for key in ("q", "qd", "coriolis"))
    assert np.abs(expected).max() > 1.0
    np.testing.assert_allclose(coriolis_rne(q, qd, chain), expected, rtol=0, atol=CORIOLIS_ATOL)


def test_reference_chain_welds_the_hand_into_link7(chain):
    assert {key: value.shape for key, value in chain.items()} == dict(
        rotation=(7, 3, 3), offset=(7, 3), mass=(7,), com=(7, 3), inertia=(7, 3, 3))
    np.testing.assert_allclose(chain["mass"], [4.970684, 0.646926, 3.228604, 3.587895, 1.225946, 1.666555,
                                               0.735522 + 0.73])
    np.testing.assert_allclose(chain["rotation"] @ chain["rotation"].swapaxes(1, 2), np.broadcast_to(np.eye(3), (7, 3, 3)),
                               atol=1e-15)
    np.testing.assert_allclose(chain["inertia"], chain["inertia"].swapaxes(1, 2))
    assert (np.linalg.eigvalsh(chain["inertia"]) > 0).all()
    # link7's centre of mass moves towards the hand, 0.107 m out along z
    assert chain["com"][6, 2] > 6.1597e-02


def test_is_a_quadratic_velocity_term_per_env(chain):
    rng = np.random.default_rng(11)
    q, qd = rng.uniform(-2, 2, (2, 9, 7))
    term = coriolis_rne(q, qd, chain)
    np.testing.assert_array_equal(coriolis_rne(q, 0 * qd, chain), 0)
    np.testing.assert_allclose(coriolis_rne(q, 2 * qd, chain), 4 * term, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coriolis_rne(q, -qd, chain), term, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(coriolis_rne(q[4:5], qd[4:5], chain), term[4:5])
    bad_q, bad_qd = q.copy(), qd.copy()
    bad_q[2, 3] = bad_qd[2, 1] = np.nan
    dirty = coriolis_rne(bad_q, bad_qd, chain)
    np.testing.assert_array_equal(np.delete(dirty, 2, axis=0), np.delete(term, 2, axis=0))
    assert not np.isfinite(dirty[2]).any()


def test_does_no_work_on_the_motion(chain):
    """qd . (C qd) = 1/2 qd . (dM/dt qd): checked against a finite-difference mass matrix of the same chain."""
    rng = np.random.default_rng(3)
    q, qd = rng.uniform(-2, 2, (2, 7))

    def mass_matrix(position):   # column j: the joint torques of a unit acceleration of joint j, no velocity
        return np.stack([_inertial_torque(position, np.eye(7)[j], chain) for j in range(7)], axis=1)

    step = 1e-6
    m_dot = (mass_matrix(q + step * qd) - mass_matrix(q - step * qd)) / (2 * step)
    work = qd @ coriolis_rne(q[None], qd[None], chain)[0]
    assert work == pytest.approx(0.5 * qd @ m_dot @ qd, rel=1e-6, abs=1e-9)


def _inertial_torque(q, acceleration, chain):
    """M(q) qdd from the composite rigid body view: the work-equivalent torque of the links' momentum rates."""
    rotation, origin = np.eye(3), np.zeros(3)
    rotations, origins = [], []
    for i in range(7):
        c, s = np.cos(q[i]), np.sin(q[i])
        local = chain["rotation"][i] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        origin = origin + rotation @ chain["offset"][i]
        rotation = rotation @ local
        rotations.append(rotation)
        origins.append(origin)
    axes = [r[:, 2] for r in rotations]
    torque = np.zeros(7)
    for i in range(7):
        com = origins[i] + rotations[i] @ chain["com"][i]
        alpha = sum(axes[j] * acceleration[j] for j in range(i + 1))
        linear = sum(np.cross(axes[j], com - origins[j]) * acceleration[j] for j in range(i + 1))
        inertia = rotations[i] @ chain["inertia"][i] @ rotations[i].T
        for j in range(i + 1):
            torque[j] += chain["mass"][i] * linear @ np.cross(axes[j], com - origins[j]) + axes[j] @ inertia @ alpha
    return torque
