"""AIRoA-0 (A-0) on a bimanual YAM with YUBI grippers, through AIRoA's policy server.

The wire protocol is ``realm_policy_clients.airoa0`` (packages/realm-policy-clients); this adapter turns
the canonical state and wrist views into its requests and its pose rows into joint targets.

State: the right gripper tip in the left tip's frame (xyz [m], then the 6D rotation, the rotation
matrix's first two columns), then the left and right finger openings [rad, 0 closed, about 0.785
open], measured. A row of actions: each tip's target pose relative to that tip at the observation
(left xyz + 6D, right xyz + 6D), then the two openings.

The tip is AIRoA's: ``tcp_offset_m`` 0.088 m along ``<side>_hand_root``'s x. ``hand_root`` sits on the
YUBI base; matching the wrist camera's pose in ``hand_root`` (openarm-pipeline ``oap_gui/overlay.py``
``CAM_R`` / ``CAM_T``, nominal) with the same camera in our module's frame D gives ``hand_root``'s axes
as D's z, y and -x (exactly, to 1e-5 deg) and the tip at (0.0019, 0, 0.1467) m in D, the fingertips'
end (0.149 m with the jaws open). The arm's frame D is the ``<prefix>grip_base`` link.

Each row is put on the tip measured at the observation and solved to the arm's joints by
damped-least-squares IK on the robot USD's own kinematics, warm-started row to row; the rows (20 Hz)
are resampled to the robot's control rate and the first ``horizon`` control steps are kept. Finger
openings map to the robot's opening command by the YUBI range.
"""

from __future__ import annotations

import json
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from realm.config.knobs import ClientSettings
from realm.geometry import from_rot6, min_jerk, rot6, transform as pose  # noqa: F401  (tooling imports them from here)
from realm.inference.chunks import ChunkClient

#: Columns of an action row: each tip's relative pose (xyz + 6D), in robot side order, then the openings.
POSE_SPANS, OPENING_COLUMNS = ((0, 9), (9, 18)), (18, 19)
# Damped-least-squares IK on the tip: the residual is (position [m], IK_ROTATION_WEIGHT * rotation vector).
IK_ROTATION_WEIGHT = 0.2
IK_TOLERANCE_M, IK_TOLERANCE_RAD = 5e-4, 5e-3
IK_FD_STEP, IK_DAMPING, IK_MAX_STEP_RAD = 1e-5, 1e-4, 0.2
READY_TOLERANCE_M, READY_TOLERANCE_DEG = 2e-3, 1.0

# hand_root (AIRoA's gripper frame) and its tip in the YUBI module's frame D
HAND_ROOT_IN_D = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
TIP_IN_D = np.array([0.0019, 0.0, 0.1467])
YUBI_OPEN_RAD = 0.7854  # the policy's opening at 1.0 of the robot's opening command
# AIRoA's ready pose (openarm-pipeline oap_planner geometry.READY_POSE, FK on their URDF): each tip
# 0.1075 m above the table, 0.117 m to its side of the middle, pointing 32.7 deg down and 30 deg in,
# its jaws opening horizontally; the fingers at READY_GRIPPER 0.72 rad. Our tips go to the same
# height, spacing and orientation at READY_X in front of the robot root, just behind the task area.
READY_TIP_ROTATION = {
    "left": np.array([[0.7287, 0.5, 0.4679], [-0.4207, 0.866, -0.2702], [-0.5403, 0.0001, 0.8414]]),
    "right": np.array([[0.7287, -0.5, 0.4679], [0.4207, 0.866, 0.2702], [-0.5403, -0.0001, 0.8414]]),
}
READY_TIP_Y = {"left": 0.117, "right": -0.117}
READY_HEIGHT, READY_X, READY_GRIPPER = 0.1075, 0.20, 0.72
READY_SECONDS, READY_HOLD_SECONDS = 2.0, 0.5


class AIRoA0Client(ChunkClient):
    """One HTTP session per env; requests are serial (the server answers one at a time)."""

    def __init__(self, robot, host="localhost", port=8000, horizon=12, num_envs=1, timeout=60.0, ready=True,
                 settings: ClientSettings = ClientSettings()):
        self._init_kinematics(robot, settings)
        from realm_policy_clients.airoa0 import AIRoA0Transport

        self.horizon = int(horizon)
        self.transport = AIRoA0Transport(host, port, timeout)
        self.meta = self.transport.metadata()
        self.action_hz = float(self.meta.get("action_hz", 20.0))
        self.queues = [deque() for _ in range(num_envs)]
        self.clients = ()
        self.episode = [0] * num_envs
        self.fresh = [True] * num_envs
        self.steps = [0] * num_envs  # control steps since the episode began: the observation clock
        self.last = None  # the last request's tips and joints, per env (for chunk())
        self.ik_errors = []
        self.ready = ready  # move to AIRoA's ready pose before the policy's first query
        self.readied = [not ready] * num_envs

    @classmethod
    def kinematics(cls, robot, settings: ClientSettings | None = None):
        "The tip kinematics alone (tips, solve, ready_joints), no server; ``settings`` None: from the env."
        client = cls.__new__(cls)
        client._init_kinematics(robot, ClientSettings.from_env() if settings is None else settings)
        return client

    def _init_kinematics(self, robot, settings):
        from realm.assets.usd_kinematics import UsdChain

        if robot.family != "yam" or len(robot.sides) != 2 or robot.gripper is None or robot.gripper.name != "yubi":
            raise ValueError("airoa0 needs the bimanual YAM with YUBI grippers (YAM_crank_bimanual_yubi)")
        self.robot = robot
        self.settings = settings
        self.tip = pose(HAND_ROOT_IN_D, TIP_IN_D)  # D -> tip
        self.chains = {side: UsdChain(robot.usd_path, robot.link(side, "grip_base")) for side in robot.sides}
        self.arm = {side: list(robot.arm_joints[side]) for side in robot.sides}
        # an arm's joints sit just before its gripper column in the canonical action
        self.grip_columns = dict(zip(robot.sides, robot.gripper_indices))
        self.columns = {side: list(range(self.grip_columns[side] - len(self.arm[side]), self.grip_columns[side]))
                        for side in robot.sides}
        self._ready_q = None

    def tips(self, state):
        "Each tip's pose in the robot root, and each arm's joints, from a canonical state row."
        out, joints = {}, {}
        for side in self.robot.sides:
            q = {name: float(state[c]) for name, c in zip(self.arm[side], self.columns[side])}
            out[side] = self.chains[side].pose(q) @ self.tip
            joints[side] = q
        return out, joints

    def solve(self, side, q, target, iterations=60):
        "Arm joints putting the tip at the 4x4 ``target``, from ``q``; with the residual."
        chain, names = self.chains[side], self.arm[side]
        x = np.array([q[n] for n in names])
        low, high = np.array([chain.limits[n] for n in names]).T

        def residual(values):
            T = chain.pose(dict(zip(names, values))) @ self.tip
            turn = Rotation.from_matrix(target[:3, :3] @ T[:3, :3].T).as_rotvec()
            return np.concatenate([target[:3, 3] - T[:3, 3], IK_ROTATION_WEIGHT * turn])

        for _ in range(iterations):
            r = residual(x)
            if np.linalg.norm(r[:3]) < IK_TOLERANCE_M and np.linalg.norm(r[3:]) < IK_ROTATION_WEIGHT * IK_TOLERANCE_RAD:
                break
            J = np.stack([(residual(x + IK_FD_STEP * np.eye(len(x))[k]) - r) / -IK_FD_STEP for k in range(len(x))],
                         axis=1)
            step = J.T @ np.linalg.solve(J @ J.T + IK_DAMPING * np.eye(6), r)
            x = np.clip(x + np.clip(step, -IK_MAX_STEP_RAD, IK_MAX_STEP_RAD), low, high)
        r = residual(x)
        return dict(zip(names, x)), float(np.linalg.norm(r[:3])), float(np.linalg.norm(r[3:]) / IK_ROTATION_WEIGHT)

    def reset(self):
        super().reset()
        self.episode = [e + 1 for e in self.episode]
        self.fresh = [True] * len(self.queues)
        self.steps = [0] * len(self.queues)
        self.readied = [not self.ready] * len(self.queues)

    def ready_joints(self, joints):
        "Each arm's joints with its tip at the ready pose (solved once, from the first state)."
        if self._ready_q is None:
            table = self.robot.table_z_in_torso()
            self._ready_q = {}
            for side in self.robot.sides:
                q_factor, r_factor = np.linalg.qr(READY_TIP_ROTATION[side])   # the nearest rotation
                R = q_factor * np.sign(np.diag(r_factor))
                x = float(READY_X if self.settings.a0_ready_x is None else self.settings.a0_ready_x)
                y = float(abs(READY_TIP_Y[side]) if self.settings.a0_ready_y is None
                          else self.settings.a0_ready_y) * np.sign(READY_TIP_Y[side])
                target = pose(R, [x, y, table + READY_HEIGHT])
                q, err_p, err_r = self.solve(side, joints[side], target, iterations=300)
                if err_p > READY_TOLERANCE_M or err_r > np.radians(READY_TOLERANCE_DEG):
                    raise RuntimeError(f"the {side} arm cannot reach AIRoA's ready pose ({err_p:.4f} m, {np.degrees(err_r):.2f} deg)")
                self._ready_q[side] = q
        return self._ready_q

    def request(self, i, obs, prompt):
        from realm_policy_clients.airoa0 import encode_request

        state = np.asarray(obs["state"][i], float)
        if not self.readied[i]:  # the move to ready, before the session opens
            self.readied[i] = True
            return dict(i=i, ready=True, state=state, joints=self.tips(state)[1])
        tips, joints = self.tips(state)
        left, right = tips["left"], tips["right"]
        relative = np.linalg.inv(left) @ right
        openings = [float(state[self.grip_columns[s]]) * YUBI_OPEN_RAD for s in self.robot.sides]
        body = encode_request(obs["images"]["left_wrist"][i], obs["images"]["right_wrist"][i],
                              np.r_[relative[:3, 3], rot6(relative[:3, :3]), openings],
                              self.steps[i] / self.robot.control_hz, f"env{i}-ep{self.episode[i]}", self.fresh[i])
        self.fresh[i] = False
        return dict(i=i, body=body, tips=tips, joints=joints, state=state)

    def infer_one(self, i, request):
        if request.get("ready"):
            return request
        reply = self.transport.infer(request["body"])
        return dict(request, actions=np.asarray(reply["actions"], float),
                    action_hz=float(reply.get("action_hz", self.action_hz)))

    def chunk(self, result):
        if result.get("ready"):  # minimum-jerk to the ready pose, then hold; the session opens after
            state, ready = result["state"], self.ready_joints(result["joints"])
            goal = state.copy()
            for side in self.robot.sides:
                for name, c in zip(self.arm[side], self.columns[side]):
                    goal[c] = ready[side][name]
                goal[self.grip_columns[side]] = READY_GRIPPER / YUBI_OPEN_RAD
            moving = int(round(READY_SECONDS * self.robot.control_hz))
            s = (np.arange(1, moving + 1) / moving)[:, None]
            hold = np.tile(goal, (int(round(READY_HOLD_SECONDS * self.robot.control_hz)), 1))
            return np.vstack([state + min_jerk(s) * (goal - state), hold])
        rows, hz = result["actions"], result["action_hz"]
        state, tips, q = result["state"], result["tips"], dict(result["joints"])
        targets, errors = [], {side: [] for side in self.robot.sides}  # per row: canonical action
        for row in rows:
            action = state.copy()
            for side, (a, b) in zip(self.robot.sides, POSE_SPANS):
                delta = pose(from_rot6(row[a + 3:b]), row[a:a + 3])
                q[side], err_p, err_r = self.solve(side, q[side], tips[side] @ delta)
                self.ik_errors.append((err_p, err_r))
                errors[side].append((err_p, err_r))
                for name, c in zip(self.arm[side], self.columns[side]):
                    action[c] = q[side][name]
            for side, k in zip(self.robot.sides, OPENING_COLUMNS):
                action[self.grip_columns[side]] = np.clip(row[k] / YUBI_OPEN_RAD, 0.0, 1.0)
            targets.append(action)
        targets = np.asarray(targets)
        if self.settings.a0_trace:
            self._trace(result["i"], rows[-1], tips, errors)
        # row k is due (k + 1) / hz after the observation; control step s at (s + 1) / control_hz
        row_t = (np.arange(len(rows)) + 1) / hz
        steps = min(self.horizon, int(np.floor(row_t[-1] * self.robot.control_hz)))
        step_t = (np.arange(steps) + 1) / self.robot.control_hz
        start = np.r_[0.0, row_t]
        knots = np.vstack([state, targets])
        out = np.stack([np.interp(step_t, start, knots[:, c]) for c in range(knots.shape[1])], axis=1)
        self.steps[result["i"]] += len(out)
        return out

    def _trace(self, i, last_row, tips, errors):
        "Print what the policy's last row asked of each arm and what IK made of the chunk (REALM_A0_TRACE)."
        print("A0 " + json.dumps(dict(
            env=i, step=self.steps[i],
            **{side: dict(move_mm=round(1000 * float(np.linalg.norm(last_row[a:a + 3])), 1),
                          turn_deg=round(float(np.degrees(Rotation.from_matrix(from_rot6(last_row[a + 3:b])).magnitude())), 1),
                          tip=np.round(tips[side][:3, 3], 3).tolist(), approach=np.round(tips[side][:3, 0], 2).tolist(),
                          ik_mm=round(1000 * max(e[0] for e in errors[side]), 1),
                          ik_deg=round(float(np.degrees(max(e[1] for e in errors[side]))), 1),
                          opening=round(float(last_row[k]), 3))
               for side, (a, b), k in zip(self.robot.sides, POSE_SPANS, OPENING_COLUMNS)})), flush=True)
