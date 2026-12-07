"""AIRoA's YUBI-Real2Sim pi0.5 policies on any bimanual REALM robot carrying YUBI grippers.

The policies (huggingface.co/airoa-org/yubi-real2sim-policies: ``pi05_cup``, ``pi05_box_bs``, ``pi05_box_ct``)
were trained on AIRoA's YUBI demonstrations and are evaluated by YUBI-Real2Sim (airoa-org/yubi-real2sim
c1d5d41) on two Franka FR3 arms, one YUBI each. Their contract is the hands', not the arms': two wrist
images and the right hand root's pose in the left's, in; per-hand pose deltas and jaw angles, out. Any
arm that carries the YUBI runs it through inverse kinematics, which is what this client does for the
bimanual YAM (YAMLab or ABC's crank), the G1 and the G1-D profiles with ``gripper: yubi``. The server is
``tooling/policies/yubi_real2sim/serve_policy.py`` (openpi websocket; the policy's own transforms run
there), so a request carries YUBI-Real2Sim's raw observation keys.

Observation (YUBI-Real2Sim ``rollout/observe/wrist.py``, ``policy/policy_io.py``):
- ``observation.image.left`` / ``.right``: each hand camera's 640 x 480 frame (the ELP fisheye, KB4 model;
  REALM's YUBI module renders the same calibration) with YUBI-Real2Sim's sim-to-policy processing: the
  per-channel sRGB gain of ``assets/wrist_rgb_calibration.json``, the contrast ``(x - 127.5) * 0.7 + 127.5``
  (``policy_wrist_contrast``), then openpi's ``resize_with_pad`` to 224 x 224.
- ``observation.pose.left_hand_root_to_right_hand_root.absolute``: [dx, dy, dz, qx, qy, qz, qw], the right
  hand root in the left's frame; the quaternion on the hemisphere the checkpoint was trained with (the
  server reports it from the norm stats; ``positive``: qw >= 0).
- ``observation.joint_states``: both hands' jaw angles [rad], 0 closed, 0.7854 open (left, right).
- ``prompt``.

The hand root (``policy_io.py`` ``YUBI_POLICY_POINT_OFFSET_FROM_EEF``, ``Q_C2F``): x along the approach,
y along the jaw-opening axis, z towards the camera side. In REALM's YUBI frame D (``realm.robots.grippers``:
origin on the mount face, z the approach, y the opening axis) that is the axes (D z, D y, -D x),
``HAND_ROOT_IN_D``; its origin is placed so that the module's camera sits where YUBI-Real2Sim's wrist camera
sits in the hand root, (-0.0128, 0, 0.0410) m looking 10 degrees below x (their XML camera and setback;
ours with the lens advance taken back): (-0.0173, 0, 0.0602) m in D. Both cameras' view and up axes then
agree to 0.1 degree.

Actions: a chunk of 32 rows of [left dx, dy, dz, qx, qy, qz, qw | right ... | left jaw, right jaw]. A row is
a step-to-step delta in the hand root's own frame (``policy/rel2abs.py``: p += R dp, q = q dq), integrated
from the hand root measured at the observation (``policy_delta_anchor: observation``), each row clamped
first to 0.05 m and 0.2618 rad (``clamp_fr3_policy_action_chunk``, on by default); jaws are absolute angles.
Rows are 10 Hz (``frame_hz``); the first 16 run (``exec_steps``). Each row's hand target is solved to the
arm's joints by damped-least-squares IK on the robot USD's kinematics, warm-started row to row, and the
rows are resampled to the robot's control rate.

Start: YUBI-Real2Sim drives both arms to the ``grip07`` posture before the first query, the jaws at
0.7 rad: the hand roots about 0.235 m above the table, 0.24 m apart, approaching forward and pitched about
35 degrees down, the jaws opening horizontally. Each env's first chunk here is a minimum-jerk move to the
same hand pose ``READY_X`` (0.35 m) ahead of the torso on every embodiment and a hold, made without a query.

What does not carry over: YUBI-Real2Sim attaches a grasped object by a weld once both pads touch it and
the jaw stalls (``grasp_mode: rule``); REALM's grip is contact physics alone. Its backgrounds are 3DGS
captures composited into the views; REALM renders its own scenes.
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from realm.assets import usd_kinematics
from realm.config.knobs import ClientSettings
from realm.inference.chunks import ChunkClient

HAND_ROOT_IN_D = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
HAND_ROOT_POSITION_IN_D = np.array([-0.0173, 0.0, 0.0602])
JAW_OPEN = 0.7854  # rad: YUBI-Real2Sim's open jaw, REALM's YUBI ``open`` (opening command 1.0)
RGB_GAIN = np.array([1.01381, 1.04660, 1.03752])  # assets/wrist_rgb_calibration.json, sRGB per channel
# policy_wrist_contrast per checkpoint: the cup's release profiles set 0.7; YUBI-Real2Sim's default is 1.0 (unchanged),
# which the box checkpoints, whose profiles are not released, take (ABC YAM box tape: 1 / 3 at 0.7, 2 / 3 at 1.0)
CONTRAST = 0.7
CONTRAST_BY_CONFIG = {"pi05_cup": 0.7, "pi05_box_bs": 1.0, "pi05_box_ct": 1.0}
POLICY_SIZE = 224
FRAME_HZ, EXEC_STEPS = 10.0, 16
CLAMP_M, CLAMP_RAD = 0.05, 0.2618
# grip07's hand roots (YUBI-Real2Sim assets/initial_poses/fr3/flat/grip07.json, by FK): height over the
# table, half the spacing, the approach pitched below horizontal; jaws at 0.7 rad
READY_HEIGHT, READY_HALF_SPACING, READY_PITCH_DEG, READY_JAW = 0.235, 0.12, 35.0, 0.7
# The start a task names (its `umi_start`), as each hand root's pose in the start frame (x forward, y left, z up;
# origin READY_X ahead of the torso on the table top) and the jaw angles [rad], left then right. `grip07`: the
# Flat rig's cup start, above. `duo_init_high`: the Duo rig's box start (YUBI-Real2Sim assets/initial_poses/fr3/
# duo/init_high.json, the joints its box layout was placed against, through its fr3_robot.xml and yubi_*.xml and the
# mount of obj_calib/fr3_base_duo.json): the hands 0.63 m apart, 0.344 m over the table, turned about 45 deg in and
# 21-26 deg down; origin under the hands' midpoint.
UMI_STARTS = {
    "duo_init_high": dict(
        left=dict(position=[0.0106, 0.317, 0.3461], quat_xyzw=[0.06509, 0.16935, -0.48211, 0.85712]),
        right=dict(position=[-0.0106, -0.317, 0.3419], quat_xyzw=[-0.03267, 0.24052, 0.45707, 0.85567]),
        jaws=[0.7313, 0.7466]),
}
# m ahead of the torso: one start for every embodiment, so that each sees the task from the same hand pose (a UMI
# policy reads only its hand cameras and the hands' relative pose; the YUBI_REAL2SIM tasks are laid out against
# this start). The G1s reach grip07's hand pose only from 0.35 m out (their elbows). ABC YAM, pi05_cup, cup at
# 0.42 m: from 0.30 m (cup 12 cm ahead of the hands) it grasped the rim and the cup tipped (0 / 4); from 0.35 m,
# as the G1s, 6 / 7 upright (2026-11-17); from 0.25 m its first pull back left its reach.
READY_X = {"yam": 0.35, "g1": 0.35}
READY_SECONDS, READY_HOLD_SECONDS = 2.5, 0.5
START_TOLERANCE = (0.02, 10.0)  # m, deg: how far from a task's start an arm may stop


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def policy_image(image, contrast=CONTRAST):
    "A REALM hand view, (H, W, 3) uint8, processed as YUBI-Real2Sim feeds its policy: (224, 224, 3) uint8."
    from openpi_client import image_tools

    x = np.asarray(image, np.float32) * RGB_GAIN
    x = np.clip(np.rint(np.clip(x, 0, 255)), 0, 255)
    if contrast != 1.0:
        x = np.clip(np.rint((x - 127.5) * contrast + 127.5), 0, 255)
    return np.asarray(image_tools.resize_with_pad(x.astype(np.uint8)[None], POLICY_SIZE, POLICY_SIZE)[0], np.uint8)


def clamp_row(dp, dq):
    "YUBI-Real2Sim's per-row clamp: translation norm and rotation angle (axis kept)."
    dp = np.asarray(dp, float)
    norm = np.linalg.norm(dp)
    if norm > CLAMP_M:
        dp = dp * (CLAMP_M / norm)
    q = np.asarray(dq, float)
    q = q / max(np.linalg.norm(q), 1e-12)
    if q[3] < 0:
        q = -q
    rotvec = Rotation.from_quat(q).as_rotvec()
    angle = np.linalg.norm(rotvec)
    if angle > CLAMP_RAD:
        rotvec = rotvec * (CLAMP_RAD / angle)
    return dp, Rotation.from_rotvec(rotvec).as_matrix()


def integrate(start, rows, clamp=True):
    "Absolute hand-root poses for each row of 7-D step deltas, from ``start`` (4x4); rel2abs.py."
    T, out = start.copy(), []
    for row in rows:
        dp, dR = clamp_row(row[:3], row[3:7]) if clamp else (np.asarray(row[:3]), Rotation.from_quat(row[3:7]).as_matrix())
        T = pose(T[:3, :3] @ dR, T[:3, 3] + T[:3, :3] @ dp)
        out.append(T)
    return out


class YubiRealToSimClient(ChunkClient):
    def __init__(self, robot, host="localhost", port=8000, horizon=None, num_envs=1, ready=True, contrast=CONTRAST,
                 settings: ClientSettings = ClientSettings()):
        self.settings = settings
        self._init_kinematics(robot)
        # horizon: control steps kept per chunk (default: exec_steps rows at the control rate)
        self.horizon = int(horizon) if horizon else int(round(EXEC_STEPS / FRAME_HZ * robot.control_hz))
        self.contrast = float(contrast if settings.yubi_contrast is None else settings.yubi_contrast)
        # rad a joint may move per 10 Hz row (REALM_YUBI_IK_STEP; unset: unbounded, 0.2 rad per iteration)
        self.max_step = settings.yubi_ik_step
        self._host, self._port = host, port
        self._connect(host, port, num_envs, batched=False)
        meta = self.clients[0].get_server_metadata() or {}
        self.server = meta.get("yubi_real2sim")
        if not self.server:
            raise ValueError(f"not a YUBI-Real2Sim server (tooling/policies/yubi_real2sim/serve_policy.py): {meta}")
        self.hemisphere = self.server.get("state_quat_hemisphere", "positive")
        if settings.yubi_contrast is None:
            self.contrast = CONTRAST_BY_CONFIG.get(self.server.get("config"), contrast)
        self.ready = ready
        self.readied = [not ready] * num_envs
        self.last_q = [None] * num_envs  # the previous chunk's last IK solution, per env
        self.ik_errors, self.table_z_root, self.T_base_root = [], None, np.eye(4)
        # the start until attach(env) reads the task's: the cup's grip07, the arm family's default distance
        self.start, self.start_x, self.table_z_base = "grip07", None, None

    # -- kinematics -------------------------------------------------------------------------------
    def _init_kinematics(self, robot):
        gripper = getattr(robot, "gripper", None)
        if len(robot.sides) != 2 or gripper is None or gripper.name != "yubi":
            raise ValueError(f"yubi_real2sim needs a bimanual robot with YUBI grippers, not {robot.key}")
        self.robot = robot
        self.hand = pose(HAND_ROOT_IN_D, HAND_ROOT_POSITION_IN_D)  # D -> hand root
        self.chains = {side: usd_kinematics.UsdChain(robot.usd_path, f"{side}_grip_base") for side in robot.sides}
        self.arm = {side: list(robot.arm_joints[side]) for side in robot.sides}
        # the canonical row: per side its arm joints, then one opening column (1 = open)
        self.columns, self.grip_columns, k = {}, {}, 0
        for side in robot.sides:
            self.columns[side] = list(range(k, k + len(self.arm[side])))
            self.grip_columns[side] = k + len(self.arm[side])
            k += len(self.arm[side]) + 1
        self.held = dict(getattr(robot, "held_joint_positions", None) or {})

    def attach(self, env):
        "The table and the articulation root of this env's scene, for the start pose."
        position, quat = self.robot.reset_root_pose()
        self.T_base_root = pose(Rotation.from_quat(quat).as_matrix(), position)
        self.table_z_base = float(env.table_top_z)
        # the start the task names (`umi_start`: a key of UMI_STARTS; default the cup's grip07)
        spec = getattr(env, "spec", None) or {}
        self.start = spec.get("umi_start", "grip07")
        # the start's distance ahead of the torso for this arm family, where the task sets one (`umi_start_x`)
        self.start_x = (spec.get("umi_start_x") or {}).get(self.robot.family)
        if self.start != "grip07" and self.start not in UMI_STARTS:
            raise ValueError(f"unknown umi_start {self.start!r}; known: grip07, {', '.join(UMI_STARTS)}")

    def hands(self, state):
        "Each hand root's pose in the articulation root, and each arm's joints, from a canonical state row."
        out, joints = {}, {}
        for side in self.robot.sides:
            q = dict(self.held)
            q.update({name: float(state[c]) for name, c in zip(self.arm[side], self.columns[side])})
            out[side] = self.chains[side].pose(q) @ self.hand
            joints[side] = {name: q[name] for name in self.arm[side]}
        return out, joints

    def solve_reachable(self, side, q, target):
        """``solve``, and where the full pose is out of the arm's reach (more than 1 cm off), the hand's position
        before its orientation: the same target solved with the turn weighted 0.02 instead of 0.2, kept when it
        lands nearer. A UMI policy's FR3 orientations are not all a YAM's or a G1's; at the right place with the
        nearest orientation the arm can make, the policy corrects through its hand camera, where stopping 0.1-0.2
        m short (the full pose's least-squares compromise) leaves it reaching for nothing."""
        solved = self.solve(side, q, target, max_step=getattr(self, "max_step", None))
        if solved[1] <= 0.01 or not getattr(self, "settings", ClientSettings()).yubi_position_first:
            return solved
        relaxed = self.solve(side, solved[0], target, iterations=80, max_step=getattr(self, "max_step", None), turn_weight=0.02)
        best = relaxed if relaxed[1] < 0.5 * solved[1] else solved
        start = (getattr(self, "_start_q", None) or {}).get(side)
        if best[1] > 0.02 and start is not None:  # stuck: once more from the start posture
            again = self.solve(side, start, target, iterations=100, turn_weight=0.02)
            if again[1] < 0.5 * best[1]:
                best = again
        return best

    def solve(self, side, q, target, iterations=60, max_step=None, turn_weight=0.2):
        """Arm joints putting the hand root at the 4x4 ``target``, from ``q``; with the residual. ``max_step``
        [rad]: no joint further than that from ``q``, so a target out of reach leaves the arm at its nearest
        reachable pose instead of swinging it into another configuration."""
        chain, names = self.chains[side], self.arm[side]
        x = np.array([q[n] for n in names])
        low, high = np.array([chain.limits[n] for n in names]).T
        if max_step:
            low, high = np.maximum(low, x - max_step), np.minimum(high, x + max_step)
        held = self.held

        def residual(values):
            T = chain.pose({**held, **dict(zip(names, values))}) @ self.hand
            turn = Rotation.from_matrix(target[:3, :3] @ T[:3, :3].T).as_rotvec()
            return np.concatenate([target[:3, 3] - T[:3, 3], turn_weight * turn])

        n = len(x)
        for _ in range(iterations):
            r = residual(x)
            if np.linalg.norm(r[:3]) < 5e-4 and np.linalg.norm(r[3:]) < turn_weight * 5e-3:
                break
            J = np.stack([(residual(x + 1e-5 * np.eye(n)[k]) - r) / -1e-5 for k in range(n)], axis=1)
            x = np.clip(x + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), r), -0.2, 0.2), low, high)
        r = residual(x)
        return dict(zip(names, x)), float(np.linalg.norm(r[:3])), float(np.linalg.norm(r[3:]) / turn_weight)

    def ready_targets(self):
        "The task's start hand-root poses in the articulation root: READY_X ahead of the torso, over the table."
        T_base_torso = self.robot.torso_in_base()
        torso_z = T_base_torso[2, 3]
        table = self.table_z_base if getattr(self, "table_z_base", None) is not None else torso_z + self.robot.table_z_in_torso()
        override = getattr(self, "settings", ClientSettings()).yubi_ready_x
        x = float(override if override is not None else getattr(self, "start_x", None) or READY_X[self.robot.family])
        start = UMI_STARTS.get(getattr(self, "start", "grip07"))
        if start is not None:
            return {side: np.linalg.inv(self.T_base_root) @ T_base_torso @ pose(
                Rotation.from_quat(start[side]["quat_xyzw"]).as_matrix(),
                np.array(start[side]["position"]) + [x, 0.0, table - torso_z]) for side in self.robot.sides}
        pitch = np.radians(READY_PITCH_DEG)
        out = {}
        for side, sign in zip(self.robot.sides, (1.0, -1.0)):
            # hand-root axes in the torso frame: x forward and down, y (opening) lateral, z (camera) up
            ax = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
            ay = np.array([0.0, 1.0, 0.0])
            R = np.stack([ax, ay, np.cross(ax, ay)], axis=1)
            p_torso = np.array([x, sign * READY_HALF_SPACING, table - torso_z + READY_HEIGHT])
            T_base = T_base_torso @ pose(R, p_torso)
            out[side] = np.linalg.inv(self.T_base_root) @ T_base
        return out

    # -- protocol ---------------------------------------------------------------------------------
    def reset(self):
        super().reset()
        self.readied = [not self.ready] * len(self.queues)
        self.last_q = [None] * len(self.queues)

    def request(self, i, obs, prompt):
        state = np.asarray(obs["state"][i], float)
        hands, joints = self.hands(state)
        if not self.readied[i]:
            self.readied[i] = True
            return dict(i=i, ready=True, state=state, joints=joints)
        left, right = hands["left"], hands["right"]
        relative = np.linalg.inv(left) @ right
        quat = Rotation.from_matrix(relative[:3, :3]).as_quat()  # x, y, z, w
        if (self.hemisphere == "positive") == (quat[3] < 0):
            quat = -quat
        jaws = [float(np.clip(state[self.grip_columns[s]], 0.0, 1.0)) * JAW_OPEN for s in self.robot.sides]
        # no per-hand ``.relative`` poses: YubiInputs reads them, with ``action.joint_states``, only as training
        # targets or action conditioning (policy_batch_infer.py _ACTION_CONDITIONING_INPUT_KEYS), unused here
        body = {
            "observation.image.left": policy_image(obs["images"]["left_wrist"][i], self.contrast),
            "observation.image.right": policy_image(obs["images"]["right_wrist"][i], self.contrast),
            "observation.pose.left_hand_root_to_right_hand_root.absolute":
                np.r_[relative[:3, 3], quat].astype(np.float32),
            "observation.joint_states": np.asarray(jaws, np.float32),
            "prompt": prompt,
        }
        dump = getattr(self, "settings", ClientSettings()).yubi_dump  # a directory: the first queries' policy images, as the policy gets them
        if dump and getattr(self, "queries", 0) < 4:
            os.makedirs(dump, exist_ok=True)
            Image.fromarray(np.concatenate([body["observation.image.left"], body["observation.image.right"]], axis=1)).save(
                os.path.join(dump, f"{self.robot.key}_query{getattr(self, 'queries', 0)}.png"))
            with open(os.path.join(dump, f"{self.robot.key}_query{getattr(self, 'queries', 0)}.json"), "w") as f:
                json.dump({k: np.asarray(v).round(4).tolist() for k, v in body.items() if not k.startswith("observation.image")
                           and k != "prompt"} | {"prompt": prompt}, f)
        self.queries = getattr(self, "queries", 0) + 1
        return dict(i=i, body=body, hands=hands, joints=joints, state=state)

    def infer_one(self, i, request):
        if request.get("ready"):
            return request
        try:
            reply = self.clients[i].infer(request["body"])
        except Exception as error:  # a dropped connection (keepalive timeout during a long IK): reconnect once
            if "ConnectionClosed" not in type(error).__name__:
                raise
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            print(f"YUBI: policy connection lost ({type(error).__name__}); reconnecting", flush=True)
            self.clients[i] = WebsocketClientPolicy(host=self._host, port=self._port)
            reply = self.clients[i].infer(request["body"])
        actions = np.asarray(reply["actions"], float)
        if actions.ndim != 2 or actions.shape[1] < 16:
            raise ValueError(f"YUBI-Real2Sim policy returned {actions.shape}, expected (32, 16)")
        return dict(request, actions=actions[:, :16])

    def ready_chunk(self, result):
        state, joints = result["state"], result["joints"]
        goal = state.copy()
        for side, target in self.ready_targets().items():
            q, err_p, err_r = self.solve(side, joints[side], target, iterations=400)
            if err_p > 3e-3 or err_r > np.radians(2.0):  # stuck from this posture:
                near = self.solve(side, joints[side], target, iterations=300, turn_weight=0.02)  # position first,
                again = self.solve(side, near[0], target, iterations=400)  # then the whole pose from there
                if (again[1], again[2]) < (err_p, err_r):
                    q, err_p, err_r = again
            # an arm too narrow for a start (the G1s and the Duo's 0.63 m between the hands) takes its nearest
            # pose, within START_TOLERANCE; further off is refused
            if err_p > START_TOLERANCE[0] or err_r > np.radians(START_TOLERANCE[1]):
                raise RuntimeError(f"{self.robot.key}: the {side} hand cannot reach the {self.start} start pose "
                                   f"({err_p * 1000:.1f} mm, {np.degrees(err_r):.1f} deg); set umi_start_x")
            if err_p > 3e-3 or err_r > np.radians(2.0):
                print(f"YUBI start {self.start}: {side} hand {err_p * 1000:.1f} mm, {np.degrees(err_r):.1f} deg "
                      "from it (nearest reachable)", flush=True)
            self._start_q = {**(getattr(self, "_start_q", None) or {}), side: q}
            for name, c in zip(self.arm[side], self.columns[side]):
                goal[c] = q[name]
            jaws = (UMI_STARTS.get(getattr(self, "start", "grip07")) or {}).get("jaws", [READY_JAW, READY_JAW])
            goal[self.grip_columns[side]] = jaws[self.robot.sides.index(side)] / JAW_OPEN
        moving = int(round(READY_SECONDS * self.robot.control_hz))
        s = (np.arange(1, moving + 1) / moving)[:, None]
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        hold = np.tile(goal, (int(round(READY_HOLD_SECONDS * self.robot.control_hz)), 1))
        return np.vstack([state + blend * (goal - state), hold])

    def chunk(self, result):
        if result.get("ready"):
            return self.ready_chunk(result)
        rows, state, hands = result["actions"], result["state"], result["hands"]
        q = dict(result["joints"])
        targets = {side: integrate(hands[side], rows[:, a:a + 7])
                   for side, a in zip(self.robot.sides, (0, 7))}
        knots, worst = [], {side: 0.0 for side in self.robot.sides}
        for k in range(len(rows)):
            action = state.copy()
            for side in self.robot.sides:
                q[side], err_p, err_r = self.solve_reachable(side, q[side], targets[side][k])
                self.ik_errors.append((err_p, err_r))
                worst[side] = max(worst[side], err_p)
                for name, c in zip(self.arm[side], self.columns[side]):
                    action[c] = q[side][name]
            for side, j in zip(self.robot.sides, (14, 15)):
                action[self.grip_columns[side]] = float(np.clip(rows[k, j], 0.0, JAW_OPEN)) / JAW_OPEN
            knots.append(action)
        knots = np.asarray(knots)
        if getattr(self, "settings", ClientSettings()).yubi_trace:
            print("YUBI " + json.dumps(dict(
                env=result["i"], **{side: dict(
                    hand=np.round(hands[side][:3, 3], 3).tolist(),
                    target=np.round(targets[side][min(EXEC_STEPS, len(rows)) - 1][:3, 3], 3).tolist(),
                    move_mm=round(1000 * float(np.linalg.norm(targets[side][min(EXEC_STEPS, len(rows)) - 1][:3, 3]
                                                             - hands[side][:3, 3])), 1),
                    ik_mm=round(1000 * worst[side], 1),
                    jaw=round(float(rows[min(EXEC_STEPS, len(rows)) - 1, j]), 3))
                    for side, j in zip(self.robot.sides, (14, 15))})), flush=True)
        # row k is due (k + 1) / FRAME_HZ after the observation; control step s at (s + 1) / control_hz
        hz = self.robot.control_hz
        row_t = (np.arange(len(rows)) + 1) / FRAME_HZ
        steps = min(self.horizon, int(np.floor(row_t[-1] * hz)))
        step_t = (np.arange(steps) + 1) / hz
        start = np.r_[0.0, row_t]
        knots = np.vstack([state, knots])
        return np.stack([np.interp(step_t, start, knots[:, c]) for c in range(knots.shape[1])], axis=1)
