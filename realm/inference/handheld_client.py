"""The handheld pairs' openpi-style websocket policy (``--model_type openpi_handheld``; README, *Policy interface*).

Request, per env (every key present on every request; ``<side>`` is ``left`` / ``right``):

- ``observation/<side>/wrist_image``: (H, W, 3) uint8, the raw wrist fisheye at the device's recorded resolution
  (no resize, no letterbox, no JPEG);
- ``observation/<side>/tcp_pose``: float32, the hand's TCP pose in the **dataset's convention**
  (``realm.robots.handheld.frames.DatasetFrames``: its TCP axes per side, its world (shared, per side, or anchored at
  each hand's start), the mirrored side reflected), ``[x, y, z]`` [m] then the rotation: a quaternion in
  ``observation/quat_order`` (7 values), or with ``quat_order`` ``rot6d`` the first two columns of R (9 values);
- ``observation/<side>/opening``: (1,) float32, the dataset's opening [m];
- ``observation/<side>/tcp_pose_sim``: (7,) float32, the REALM TCP in the sim world (env) frame, ``[x, y, z, qx,
  qy, qz, qw]`` (scalar last, whatever the dataset's order): for logs and checks;
- ``observation/state``: float32, ``[left tcp_pose, left opening, right tcp_pose, right opening(, head_pose)]``
  (16 values with quaternions; 29 with ``rot6d`` and the head: TacVerse's head-view layout);
- ``observation/head_pose``: the head camera's pose in the dataset world, when the dataset puts the head on the wire;
- ``observation/head_image``: (H, W, 3) uint8, only when the policy asks for it (its server metadata's
  ``head_image: true``) and the spec has a head camera (calibrated or a REALM choice);
- ``observation/quat_order``: ``"xyzw"`` or ``"wxyz"``; ``observation/dataset``: the dataset's name;
- ``prompt``.

Reply: ``actions`` (T, width): per row the ``observation/state`` layout, **absolute** TCP targets and openings in
the same dataset convention (the policy composes them itself; a head pose is ignored); the first ``horizon``
rows are executed, one per control step. Each row becomes the canonical action (per side the chain joint values of
the target, continuous with the previous row's, and the opening's fraction of the stroke).
"""
from __future__ import annotations

import numpy as np

from realm.inference.chunks import ChunkClient
from realm.robots.handheld.frames import POSE_WIDTH, DatasetFrames, compose, joints_tcp, tcp_joints, wire_pose



class HandheldWire:
    """The conversions of one handheld robot (a ``HandheldRobot``), transport-free: canonical state <-> wire pose
    and opening, wire action rows -> canonical actions. The wire layout is the dataset's (``spec.dataset``): per hand
    the pose (``POSE_WIDTH[rotation]``: xyz then a quaternion or the 6D rotation) and the opening, left then right,
    then the head pose when ``dataset.head`` (TacVerse's head-view layout: 2 x 10 + 9 = 29 values with ``rot6d``)."""

    def __init__(self, robot):
        self.robot, self.spec, self.jaw = robot, robot.spec, robot.jaw
        dataset = self.dataset = self.spec.dataset
        self.frames = {side: DatasetFrames(dataset, side, robot.start_pose(side), self.spec.jaw.map)
                       for side in robot.sides}
        self.torso = robot.torso_in_base()
        self.pose_width = POSE_WIDTH[dataset.rotation]
        self.side_width = self.pose_width + 1
        self.width = 2 * self.side_width + (self.pose_width if dataset.head else 0)
        self.head = None
        if dataset.head:
            camera = self.spec.embodiment.head_camera
            if camera is None:
                raise ValueError(f"{robot.key}: the dataset's wire carries the head pose; the spec has no head camera, "
                                 "calibrated or realm_choice")
            axes = np.eye(4)
            axes[:3, :3] = np.asarray(dataset.head_rotation, float)
            # the head in the first hand's dataset world (one world for both hands when the head is on the wire)
            self.head = compose(self.frames[robot.sides[0]].world_inv, camera.pose.matrix(), axes)
        open_q, closed_q = robot.finger_open_positions, robot.finger_closed_positions
        self.q_open = {s: open_q[s][0] for s in robot.sides}
        self.q_closed = {s: closed_q[s][0] for s in robot.sides}

    def _columns(self, k):
        column = self.robot.gripper_indices[k]
        return slice(column - 6, column), column

    def state_openings(self, state) -> dict:
        """{side: pad separation [m]} of a canonical state: its gripper column is the left finger joint's fraction
        (``JointLayout.state``), inverted through the jaw map."""
        out = {}
        for k, side in enumerate(self.robot.sides):
            fraction = float(state[self._columns(k)[1]])
            q = self.q_closed[side] + fraction * (self.q_open[side] - self.q_closed[side])
            out[side] = float(self.jaw.opening(q))
        return out

    def observation(self, state) -> dict:
        "The wire's pose / opening keys of one env's canonical state."
        state = np.asarray(state, float)
        openings, out, flat = self.state_openings(state), {}, []
        for k, side in enumerate(self.robot.sides):
            realm = joints_tcp(state[self._columns(k)[0]])
            frames = self.frames[side]
            pose = frames.to_wire(frames.from_realm(realm)).astype(np.float32)
            opening = np.float32(frames.opening_to_dataset(openings[side]))
            sim = compose(self.torso, realm)
            out[f"observation/{side}/tcp_pose"] = pose
            out[f"observation/{side}/opening"] = np.array([opening], np.float32)
            out[f"observation/{side}/tcp_pose_sim"] = wire_pose(sim, "xyzw").astype(np.float32)
            flat += [*pose, opening]
        if self.head is not None:
            head = wire_pose(self.head, self.dataset.quat_order, self.dataset.rotation).astype(np.float32)
            out["observation/head_pose"] = head
            flat += list(head)
        out["observation/state"] = np.asarray(flat, np.float32)
        out["observation/quat_order"] = self.dataset.quat_order if self.dataset.rotation == "quat" else "rot6d"
        out["observation/dataset"] = self.dataset.name
        return out

    def actions(self, rows, state) -> np.ndarray:
        """(T, width) wire rows -> (T, 14) canonical actions (a head pose on the wire is ignored: the head is fixed);
        each row's chain values continuous with the previous row's (the first with the env's current ``state``). A
        quaternion and its negative are the same rotation."""
        rows = np.asarray(rows, float)
        if rows.ndim != 2 or rows.shape[1] < 2 * self.side_width:
            raise ValueError(f"handheld policy returned actions {rows.shape}; expected (T, {self.width})")
        state = np.asarray(state, float)
        reference = {side: state[self._columns(k)[0]] for k, side in enumerate(self.robot.sides)}
        out = np.zeros((len(rows), self.robot.action_dim))
        width = self.side_width
        for t, row in enumerate(rows):
            for k, side in enumerate(self.robot.sides):
                frames, values = self.frames[side], row[k * width:(k + 1) * width]
                realm = frames.to_realm(frames.from_wire(values[:self.pose_width]))
                arm, gripper = self._columns(k)
                reference[side] = out[t, arm] = tcp_joints(realm, reference[side])
                opening = frames.opening_from_dataset(values[self.pose_width])
                out[t, gripper] = float(np.clip(self.jaw.fraction(opening), 0.0, 1.0))
        return out


class HandheldClient(ChunkClient):
    "One websocket per env (or one batched server); the request and reply of the module docstring."

    parallel_observations = True

    def __init__(self, robot, host="localhost", port=8000, horizon=16, num_envs=1, batched=False, head_image=None):
        if horizon < 1:
            raise ValueError("horizon must be positive")
        self.wire = HandheldWire(robot)
        self.horizon = int(horizon)
        self._states = [None] * num_envs
        self._connect(host, port, num_envs, batched)
        # head images only when the policy asks: its server metadata's ``head_image`` (or this argument)
        if head_image is None:
            meta = getattr(self.clients[0], "get_server_metadata", lambda: {})() or {}
            head_image = bool(meta.get("head_image", False))
        self.head_image = bool(head_image)

    def request(self, i, obs, prompt):
        state = np.asarray(obs["state"][i], float)
        self._states[i] = state
        images = obs["images"]
        request = self.wire.observation(state)
        for side in self.wire.robot.sides:
            request[f"observation/{side}/wrist_image"] = np.asarray(images[f"{side}_wrist"][i], np.uint8)[..., :3]
        if self.head_image and "head_left" in images:
            request["observation/head_image"] = np.asarray(images["head_left"][i], np.uint8)[..., :3]
        request["prompt"] = prompt
        return request

    def chunk(self, result):
        return np.asarray(result["actions"], float)[: self.horizon]

    def push(self, i, chunk):
        "The wire rows of env ``i`` as canonical actions, continuous with the state its query observed."
        rows = np.asarray(chunk, float)
        if rows.ndim != 2 or not rows.size or not np.isfinite(rows).all():
            raise ValueError(f"policy returned an invalid action chunk: {rows.shape}")
        super().push(i, self.wire.actions(rows, self._states[i]))

