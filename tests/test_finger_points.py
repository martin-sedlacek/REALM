"""EnvState.finger_positions: the definition's per-finger points in the finger link frames. Host-only.

franka.usd's Robotiq authors every link frame at the gripper base, so the raw link positions put both
"fingers" on the base (REACH then measured from the gripper base, 12 cm above the pads). droid.yaml's
``finger_offsets`` move them to where the 1.x DROID asset's inner_finger origins sat.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from realm.robots.definition import load_definition


def test_offsets_are_applied_in_each_link_frame():
    d = load_definition("droid")
    pos = np.array([[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]])
    turn = Rotation.from_euler("x", 90, degrees=True).as_quat()   # link z -> world -y
    quat = np.stack([np.stack([turn, [0.0, 0.0, 0.0, 1.0]])])
    got = d.finger_points(pos, quat)
    left, right = np.asarray(d.finger_offsets)
    assert np.allclose(got[0, 0], pos[0, 0] + Rotation.from_quat(turn).apply(left))
    assert np.allclose(got[0, 1], pos[0, 1] + right)
    assert got.shape == pos.shape


def test_read_only_snapshots_and_several_envs():
    # the env passes read-only host snapshots; the container's scipy refuses read-only buffers
    d = load_definition("droid")
    pos = np.zeros((3, 2, 3))
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (3, 2, 1))
    pos.setflags(write=False)
    quat.setflags(write=False)
    got = d.finger_points(pos, quat)
    assert np.allclose(got, np.broadcast_to(np.asarray(d.finger_offsets), (3, 2, 3)))


def test_droid_fingers_sit_along_the_gripper_axis_beyond_the_base():
    left, right = np.asarray(load_definition("droid").finger_offsets)
    assert 0.11 < left[2] < 0.13 and 0.11 < right[2] < 0.13       # down the gripper (base frame +z)
    assert left[1] < -0.05 and right[1] > 0.05                     # left finger at -y (franka.usd joints)
    assert abs(left[0]) < 1e-9 and abs(right[0]) < 1e-9
