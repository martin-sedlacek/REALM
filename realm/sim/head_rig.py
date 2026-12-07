"""V-VIEW on the shared engine: the head camera rig moved to each env's planned pose at reset, before the settle."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm.geometry import checked_poses
from realm.sim.arrays import N, T

#: The rig's cameras, the first its anchor (the head camera a V-VIEW plan moves).
RIG_KEYS = ("cam_head_left", "cam_head_right")


def relocate_camera_rig(positions, orientations, position, orientation):
    """Anchor a camera rig at a recorded pose, preserving all relative transforms."""
    rotations = Rotation.from_quat(orientations)
    delta = Rotation.from_quat(orientation) * rotations[0].inv()
    return (np.asarray(position) + delta.apply(np.asarray(positions) - positions[0]),
            (delta * rotations).as_quat())


def rig_anchor(camera: dict, position, orientation, origin):
    """The anchor camera's planned world pose: a twin's absolute OpenGL pose (``position`` / ``orientation``, env
    frame) at ``origin``, or a shift of its calibrated pose (``position`` / ``orientation``, world convention xyzw):
    ``translation`` (m), then ``angles`` = (pitch about the camera's y, yaw about the world z) (rad)."""
    if "position" in camera:
        return np.asarray(camera["position"]) + origin, np.asarray(camera["orientation"])
    pitch, yaw = camera["angles"]
    turned = Rotation.from_euler("z", yaw) * Rotation.from_quat(orientation) * Rotation.from_euler("y", pitch)
    return np.asarray(position) + camera["translation"], turned.as_quat()


def convention(camera: dict) -> str:
    "The camera convention a V-VIEW pose is given in (Isaac Lab 3.0.0 camera.py:498)."
    return "opengl" if "position" in camera else "world"


class HeadRig:
    """The head rig's calibrated poses, read once, and their placement per env (``place``)."""

    def __init__(self):
        self.nominal = None   # [(positions (N, 3), quaternions xyzw (N, 4))] per rig camera, in the plan's convention

    def place(self, scene, origins, episodes) -> np.ndarray:
        """Each env's rig at its episode's ``camera``; (N,) envs whose calibrated pose read was unusable."""
        sensors = [scene[key] for key in RIG_KEYS if key in scene.keys()]
        faults = np.zeros(len(episodes), bool)
        if not sensors:
            return faults  # Physics-only runs have no camera sensors to place.
        frame = convention(episodes[0].camera)
        if self.nominal is None:
            # Isaac Lab 3.0.0 sensors/camera/camera_data.py:104,110: xyzw world / OpenGL orientations.
            # VERIFY-IN-CONTAINER: read before the reset settle, the rig still where the build put it.
            self.nominal = [(T(sensor.data.pos_w).clone(),
                             T(sensor.data.quat_w_opengl if frame == "opengl" else sensor.data.quat_w_world).clone())
                            for sensor in sensors]
        checked = [checked_poses(N(p), N(q), (0.0, 0.0, 0.0, 1.0)) for p, q in self.nominal]
        for *_, bad in checked:
            faults |= bad
        positions = [p.clone() for p, _ in self.nominal]
        orientations = [q.clone() for _, q in self.nominal]
        for i, episode in enumerate(episodes):
            rig_p = np.array([p[i] for p, _, _ in checked])
            rig_q = np.array([q[i] for _, q, _ in checked])
            p, q = relocate_camera_rig(rig_p, rig_q, *rig_anchor(episode.camera, rig_p[0], rig_q[0], origins[i]))
            for index in range(len(sensors)):
                positions[index][i] = positions[index].new_tensor(p[index])
                orientations[index][i] = orientations[index].new_tensor(q[index])
        for sensor, p, q in zip(sensors, positions, orientations):
            # Isaac Lab 3.0.0: sensors/camera/camera.py:498. VERIFY-IN-CONTAINER.
            sensor.set_world_poses(p, q, convention=frame)
        return faults
