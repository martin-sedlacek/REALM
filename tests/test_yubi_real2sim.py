"""Host checks of the YUBI-Real2Sim adapter (realm.inference.yubi_real2sim_client.py)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.inference import yubi_real2sim_client as yubi


def test_rows_integrate_in_the_hand_frame():
    "rel2abs.py: p += R dp, q = q dq, row after row, from the observed hand pose."
    start = yubi.pose(Rotation.from_euler("z", 90, degrees=True).as_matrix(), [0.3, 0.0, 0.2])
    turn = Rotation.from_euler("z", 10, degrees=True).as_quat()
    rows = np.array([[0.01, 0, 0, 0, 0, 0, 1], [0.01, 0, 0, *turn]])
    first, second = yubi.integrate(start, rows)
    np.testing.assert_allclose(first[:3, 3], [0.3, 0.01, 0.2], atol=1e-9)  # hand x is world y here
    np.testing.assert_allclose(second[:3, 3], [0.3, 0.02, 0.2], atol=1e-9)
    assert np.isclose(Rotation.from_matrix(second[:3, :3]).as_euler("xyz", degrees=True)[2], 100.0)


def test_rows_are_clamped_like_yubi_real2sim():
    "clamp_fr3_policy_action_chunk: 0.05 m and 0.2618 rad per row, the direction kept."
    dp, dR = yubi.clamp_row([0.3, 0.4, 0.0], Rotation.from_euler("y", 40, degrees=True).as_quat())
    np.testing.assert_allclose(dp, [0.03, 0.04, 0.0])
    assert np.isclose(Rotation.from_matrix(dR).magnitude(), yubi.CLAMP_RAD)
    assert np.allclose(Rotation.from_matrix(dR).as_rotvec()[[0, 2]], 0.0)


def test_hand_root_axes_follow_the_yubi_frame():
    "Hand root x = D's approach (z), y = D's opening axis (y), z = -D x (the camera side); a rotation."
    R = yubi.HAND_ROOT_IN_D
    np.testing.assert_allclose(R[:, 0], [0, 0, 1])
    np.testing.assert_allclose(R[:, 1], [0, 1, 0])
    np.testing.assert_allclose(R[:, 2], [-1, 0, 0])
    assert np.isclose(np.linalg.det(R), 1.0)


def test_policy_image_is_yubi_real2sims():
    "Gain, contrast 0.7, then letterboxed to 224 x 224 (640 x 480 -> 224 x 168, 28 px bands)."
    pytest.importorskip("openpi_client")
    frame = np.full((480, 640, 3), 200, np.uint8)
    out = yubi.policy_image(frame)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert (out[:27] == 0).all() and (out[-27:] == 0).all()
    expected = np.clip(np.rint((np.clip(np.rint(200 * yubi.RGB_GAIN), 0, 255) - 127.5) * 0.7 + 127.5), 0, 255)
    np.testing.assert_allclose(out[112, 112], expected, atol=1)
