"""DROID's side of the one wave loop (``realm.run.wave``): the command convention, the policy, the reads and the result row.

Host-importable: numpy and scipy only. What this module reads of a DROID env (``realm.environments.env.Env`` over its
``DroidReader``, ``env_logic.DroidWaveLogic``): ``plan.env_specs``, ``definition.name``, ``ee_control`` and, per env
``i`` of the last state read, ``ee_pose(i)`` -> (pos[3], quat_xyzw[4]), ``collision_read(active)``,
``grasping(i)``, ``placed_on_target(i)``, ``stage_done(i)`` ({stage: done}), ``to_robot_frame(i, pose6)``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm.config.shared import DRAWER_TASK_TYPES, DROID_SUITE, FALLBACK_IMAGE_HW, PLACEMENT_TASK_TYPES
from realm.common.policy_conventions import policy_convention
from realm.results.metrics import failing_stage, failure_events, motion_fields, result_row
from realm.run.run_config import CameraSetup  # noqa: F401  (re-exported: droid_env's callers import it from here)


#: Arm joints of the DROID Franka; the gripper is a separate column.
DROID_ARM_DOF = 7


def _image(value, fallback_like=None):
    if value is None:
        if fallback_like is not None:
            return np.zeros_like(fallback_like)
        return np.zeros((*FALLBACK_IMAGE_HW, 3), dtype=np.uint8)
    arr = value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)
    if arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr.astype(np.uint8, copy=False))


def extract_from_obs(obs):
    "``(base_im, None, base_im_second, None, wrist_im, robot_state, gripper_state)``; closure in [0, 1]."
    base_im = _image(obs.base_im)
    wrist_im = _image(obs.wrist_im, fallback_like=base_im)
    base_im_second = None if obs.base_im_second is None else _image(obs.base_im_second)
    robot_state = np.asarray(obs.joint_pos, dtype=np.float64).reshape(-1)[:DROID_ARM_DOF]
    gripper_state = float(np.clip(float(np.asarray(obs.gripper, dtype=np.float64).reshape(-1)[0]), 0.0, 1.0))
    return base_im, None, base_im_second, None, wrist_im, robot_state, gripper_state


def wants_base_im_second(task_type, base_im_second):
    """Whether this step hands the policy the SECOND exterior view: drawer tasks only, and only when it exists."""
    return task_type in DRAWER_TASK_TYPES and base_im_second is not None


def resolve_task(task_id, task_cfg_path, supported_tasks, name_includes_config):
    """(artifact task name, config path); an explicit path's name gets the config stem when not `default` and
`name_includes_config`, so two configs of one task keep separate parquets."""
    if task_cfg_path is None:
        task = supported_tasks[task_id]
        return task, f"{DROID_SUITE}/{task}/default.yaml"

    task = task_cfg_path.split("/")[-2]
    if name_includes_config:
        config_name = task_cfg_path.split("/")[-1].replace(".yaml", "").replace(".cfg", "")
        if config_name != "default":
            task = f"{task}_{config_name}"
    return task, task_cfg_path


def gripper_is_inverted(model_type):
    """Policies emit the gripper in (0, 1); which half means OPEN is a per-model convention."""
    return policy_convention(model_type).action_gripper == "closure"


def binarize_gripper(gripper_value, inverted=False):
    """Policy gripper value in (0, 1) -> the environment's {1 (open), -1 (closed)}."""
    is_open = gripper_value < 0.5 if inverted else gripper_value > 0.5
    return 1 if is_open else -1


def droid_commands(actions, inverted=False):
    "Policy actions (N, A), gripper last in (0, 1) -> the environment's commands, gripper in {1 open, -1 closed}."
    commands = np.array(actions, dtype=np.float64, copy=True)
    gripper = np.asarray(actions)[:, -1]
    commands[:, -1] = np.where(gripper < 0.5 if inverted else gripper > 0.5, 1.0, -1.0)
    return commands


def _float_array(value):
    "A tensor's numpy copy as it is, anything else as float64."
    return value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value, dtype=np.float64)


def robot_frame_ee_pose(env, i, ee_pos, ee_quat):
    """World EE pose (position + xyzw quaternion) -> [x, y, z, roll, pitch, yaw] in env ``i``'s robot frame."""
    world_pose = np.concatenate([_float_array(ee_pos), Rotation.from_quat(_float_array(ee_quat)).as_euler("xyz")])
    return np.asarray(env.to_robot_frame(i, world_pose), dtype=np.float32)


def is_placed_on_target(env, i):
    """Placement tasks only: env ``i``'s main object rests on / inside the target (drops are not counted then)."""
    if env.plan.env_specs[i].task_type not in PLACEMENT_TASK_TYPES:
        return False
    return bool(env.placed_on_target(i))


def inference_request(env, i, extracted, ee_pose):
    """Env ``i``'s policy request from its ``Observation`` slice and its EE pose (position, xyzw) this step."""
    base_im, _, base_im_second, _, wrist_im, robot_state, gripper_state = extracted
    ee_pos, ee_quat = ee_pose
    spec = env.plan.env_specs[i]
    return dict(instruction=spec.instruction, base_im=base_im, base_im_second=base_im_second, wrist_im=wrist_im,
                robot_state=robot_state, gripper_state=gripper_state,
                use_base_im_second=wants_base_im_second(spec.task_type, base_im_second),
                ee_control=env.ee_control, control_mode=spec.robot.control,
                cartesian_position=robot_frame_ee_pose(env, i, ee_pos, ee_quat))


class DroidPolicy:
    """The wave's chunk queues as a policy: a dry active env queries, an inactive one repeats its ``hold`` row; a
request's EE pose is the one ``obs`` carries (``Observation.ee_pos`` / ``ee_quat``)."""

    def __init__(self, chunks, reads):
        self.chunks, self.reads = chunks, reads
        self._active = None

    def act(self, obs, *, active, hold):
        self._active = active
        reads = self.reads
        self.chunks.refill(self.chunks.needs(active), lambda i: inference_request(
            reads.env, i, reads.extracted(obs, i), (obs.ee_pos[i], obs.ee_quat[i])))
        return np.stack([self.chunks.pop(i) if active[i] else hold[i] for i in range(reads.count)])

    def steps_to_query(self):
        return self.chunks.steps_to_query(self._active)


class DroidReads:
    """DROID's ``WaveReads`` of an env (``realm.environments.env.Env``): each active env once per step."""

    def __init__(self, env):
        self.env, self.count = env, env.plan.num_envs
        self._obs, self._extracted = None, {}

    def extracted(self, obs, i):
        "``extract_from_obs`` of env ``i``'s slice of ``obs``, sliced once per observation."
        if obs is not self._obs:
            self._obs, self._extracted = obs, {}
        if i not in self._extracted:
            self._extracted[i] = extract_from_obs(obs.member(i))
        return self._extracted[i]

    def state(self, obs):
        "The arm joints and the gripper closure in [0, 1], per env: what ``extract_from_obs`` gives the policy."
        count = self.count
        joints = np.asarray(obs.joint_pos, dtype=np.float64).reshape(count, -1)[:, :DROID_ARM_DOF]
        gripper = np.clip(np.asarray(obs.gripper, dtype=np.float64).reshape(count, -1)[:, :1], 0.0, 1.0)
        return np.concatenate((joints, gripper), axis=1)

    def hands(self, active):
        ee = np.zeros((self.count, 3))
        for i in np.flatnonzero(active):
            ee[i] = self.env.ee_pose(i)[0]
        return ee

    def contacts(self, active):
        return self.env.collision_read(active)

    def status(self, active):
        grasping = np.zeros(self.count, bool)
        for i in np.flatnonzero(active):
            grasping[i] = bool(self.env.grasping(i))

        def placed(released):
            return np.array([bool(r) and is_placed_on_target(self.env, i) for i, r in enumerate(released)])
        return grasping, placed

    def unrendered(self, obs):
        return obs

    def held(self, obs, blown):
        return obs

    def faults(self):
        "Envs whose finger or EE pose the last state read could not use (``Env.pose_faults``)."
        return self.env.pose_faults

    def blanked(self):
        "Envs whose views stayed blank too long (``Env.blank_faults``)."
        return self.env.blank_faults

    def diverged(self):
        "Envs whose finite state left what physics allows (``Env.divergence``, a ``realm.sim.divergence`` reason)."
        return self.env.divergence

    def film(self, recorder, obs, i):
        base_im, _, base_im_second, _, wrist_im, _, _ = self.extracted(obs, i)
        recorder.add_frame(base_im, wrist_im, base_im_second)


def droid_row(env, run, i, run_id, model_type, task, perturbation):
    """Env ``i``'s report row of the finished ``run`` (realm.results.metrics.RESULT_COLUMNS)."""
    qpos, actions, ee = (run.trajectory(channel, i) for channel in ("qpos", "actions", "hands"))
    flags, reached = env.stage_done(i), run.progress.timestamps[i]
    succeeded = list(flags)[-1] in reached
    spec, metrics = env.plan.env_specs[i], run.metrics
    fault, reason = run.sim_fault(i, succeeded)
    # a sim-faulted rollout (realm.results.stats.SIM_FAULT_STAGES) is not scored
    return result_row(
        run_id=run_id, task=task, perturbation=perturbation, instruction=spec.instruction,
        model=model_type, robot=env.definition.name,
        task_progression=None if fault else len(reached) / len(flags),
        task_progression_timestamps=reached,
        stage=fault or failing_stage(flags, succeeded), sim_fault_reason=reason,
        binary_SR=None if fault else (1.0 if succeeded else 0.0),
        steps=int(run.lengths[i]),
        **motion_fields(qpos[:, :getattr(env.definition, "num_arm_joints", DROID_ARM_DOF)],
                        actions[:, :getattr(env.definition, "num_arm_joints", DROID_ARM_DOF)],
                        ee, 1.0 / getattr(env, "control_hz", 15.0), track=not env.ee_control),
        collisions_self=int(metrics.collisions[i, 0]), collisions_env=int(metrics.collisions[i, 1]),
        **metrics.contact_force_fields(i),
        object_drops=metrics.object_drops(
            i, succeeded and spec.task_type in PLACEMENT_TASK_TYPES),
        **failure_events(metrics.initial_poses[i], metrics.final_poses[i], {o.name: o.role for o in spec.objects},
                         float(spec.spawn_bbox["z"])),
        qpos=qpos.tolist(), actions=actions.tolist(), **run.overflow_fields(i),
    )
