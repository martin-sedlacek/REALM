"""DROID's end-effector mapper: a normalised Cartesian velocity command to a per-step joint displacement, through
DM Robotics' QP-based ``Cartesian6dVelocityEffector`` on the reference Panda (``arm.FrankaArm``). It runs in the
isolated DM Robotics venv (``realm/robots/ik_worker.py``).

Units. Commands are normalised: each of the linear and the angular block is clipped to unit norm and then scaled
to the largest displacement one control step may make (:data:`MAX_LIN_DELTA` m, :data:`MAX_ROT_DELTA` rad). The
effector is configured in the same per-step units, so the "velocity" it solves for, and writes to the arm's
velocity actuators, is the joint displacement of one step (at most :data:`RELATIVE_MAX_JOINT_DELTA` rad per joint).
Its joint-velocity output is that displacement over :data:`MAX_JOINT_DELTA`, i.e. normalised again.

The model is posed from the live robot's joint state and never stepped.
"""
from __future__ import annotations

import numpy as np

# The tuning below is DROID's (Khazatsky et al., "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset",
# arXiv 2403.12945; platform code https://github.com/droid-dataset/droid, droid/robot_ik/): the per-step limits,
# the control rate and the effector parameters are the values DROID's real Franka is driven with, kept as numbers
# so REALM's EE control matches it. REGULARIZATION_WEIGHT, JOINT_LIMIT_VELOCITY_SCALE, NULLSPACE_GAIN and the
# iteration counts equal DM Robotics 0.10.0's ControlParams defaults; they are stated so the solve does not move
# with a default.

#: Largest joint displacement per control step [rad], per joint; its maximum normalises joint commands.
RELATIVE_MAX_JOINT_DELTA = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
MAX_JOINT_DELTA = RELATIVE_MAX_JOINT_DELTA.max()
#: Largest end-effector displacement per control step [m] / [rad]: the only clamp on a Cartesian command.
MAX_LIN_DELTA = 0.075
MAX_ROT_DELTA = 0.15
#: Control rate [Hz]; must equal ``control_freq`` of DROID_ee_control.yaml (15).
CONTROL_HZ = 15
#: Null-space pull towards q = 0, damping of the least-squares solve, and the joint-limit keep-out [rad] with the
#: share of the remaining distance a joint may close per step.
NULLSPACE_GAIN = 0.025
REGULARIZATION_WEIGHT = 1e-2
MIN_DISTANCE_FROM_JOINT_LIMIT = 0.3
JOINT_LIMIT_VELOCITY_SCALE = 0.95
#: LSQP iterations per solve, for the Cartesian objective and for the null-space objective. If the first does
#: not converge the effector commands zero; if the second does not, the first objective's solution.
MAX_CONTROL_ITERATIONS = 300


def _clip_to_unit_norm(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1 else vector


class RobotIKSolver:
    """One mapper: a posed MuJoCo model of the Panda and the effector chain on its velocity actuators."""

    def __init__(self):
        from dm_control import mjcf
        from dm_robotics.moma.effectors import arm_effector, cartesian_6d_velocity_effector as cartesian

        from realm.robots.robot_ik.arm import FrankaArm

        self._arm = FrankaArm()
        self._physics = mjcf.Physics.from_mjcf_model(self._arm.mjcf_model)
        joints = arm_effector.ArmEffector(arm=self._arm, action_range_override=None, robot_name=self._arm.name)
        control = cartesian.ControlParams(
            control_timestep_seconds=1 / CONTROL_HZ,
            max_lin_vel=MAX_LIN_DELTA,
            max_rot_vel=MAX_ROT_DELTA,
            joint_velocity_limits=RELATIVE_MAX_JOINT_DELTA,
            nullspace_joint_position_reference=[0] * 7,
            nullspace_gain=NULLSPACE_GAIN,
            regularization_weight=REGULARIZATION_WEIGHT,
            enable_joint_position_limits=True,
            minimum_distance_from_joint_position_limit=MIN_DISTANCE_FROM_JOINT_LIMIT,
            joint_position_limit_velocity_scale=JOINT_LIMIT_VELOCITY_SCALE,
            max_cartesian_velocity_control_iterations=MAX_CONTROL_ITERATIONS,
            max_nullspace_control_iterations=MAX_CONTROL_ITERATIONS,
        )
        # Commands are about the wrist site's origin in the base (world) orientation: no control_frame.
        model = cartesian.ModelParams(self._arm.wrist_site, self._arm.joints)
        self._effector = cartesian.Cartesian6dVelocityEffector(self._arm.name, joints, model, control)
        self._effector.after_compile(self._arm.mjcf_model, self._physics)

    def cartesian_velocity_to_joint_velocity(self, cartesian_velocity, robot_state) -> np.ndarray:
        """Normalised joint velocity for a normalised Cartesian velocity, at the joint state of ``robot_state``
        (``joint_positions`` and ``joint_velocities``, 7 each)."""
        step = self.cartesian_velocity_to_delta(cartesian_velocity)
        self._arm.set_joint_state(self._physics, np.array(robot_state["joint_positions"]),
                                  np.array(robot_state["joint_velocities"]))
        # The effector reads the site pose and Jacobian from the model, so the kinematics must be current
        # (DM Robotics 0.10.0, cartesian_6d_velocity_effector.py:444).
        self._physics.forward()
        self._effector.set_control(self._physics, step)
        joint_step = self._physics.bind(self._arm.actuators).ctrl.copy()
        return self.joint_delta_to_velocity(joint_step)

    def cartesian_velocity_to_delta(self, cartesian_velocity) -> np.ndarray:
        "Each block clipped to unit norm, then scaled to the per-step limit: [m] x 3, [rad] x 3."
        command = np.asarray(cartesian_velocity)
        linear, angular = _clip_to_unit_norm(command[:3]), _clip_to_unit_norm(command[3:6])
        return np.concatenate([linear * MAX_LIN_DELTA, angular * MAX_ROT_DELTA])

    def joint_velocity_to_delta(self, joint_velocity) -> np.ndarray:
        "Per-step joint displacement [rad]; the whole vector scaled down until every joint is within its limit."
        joint_velocity = np.asarray(joint_velocity)
        overshoot = (np.abs(joint_velocity) / self.joint_delta_to_velocity(RELATIVE_MAX_JOINT_DELTA)).max()
        if overshoot > 1:
            joint_velocity = joint_velocity / overshoot
        return joint_velocity * MAX_JOINT_DELTA

    def joint_delta_to_velocity(self, joint_delta) -> np.ndarray:
        return np.asarray(joint_delta) / MAX_JOINT_DELTA
