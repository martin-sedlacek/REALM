"""Motion-quality metrics over a sampled trajectory, shared by both evaluation engines.

`positions` is `[T, D]` once per control step at period `dt`; derivatives are forward differences over `dt`,
`jerk` the mean jerk-vector norm, `path_length` the summed step norms, `vel_var` / `acc_var` the mean over
dimensions of summed squared deviations (variance x count: they grow with episode length). These are the
published benchmark's definitions (wiki/Logging.md).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.transform import Rotation

from realm.config.shared import SHORT_TRAJECTORY_SAMPLES

# Long zero-padded FFTs release the GIL, so the per-joint SPARC of a long episode runs on threads.
_THREADED_SPARC_MIN_SAMPLES, _THREADED_SPARC_MIN_JOINTS, _SPARC_WORKERS = 1024, 4, 4


def motion_metrics(positions, dt):
    positions = np.asarray(positions)
    if len(positions) <= SHORT_TRAJECTORY_SAMPLES:
        return {"vel_var": 0.0, "acc_var": 0.0, "jerk": 0.0, "path_length": 0.0}
    velocity = np.diff(positions, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    jerk = np.diff(acceleration, axis=0) / dt
    return {
        "vel_var": np.mean(np.var(velocity, axis=0) * len(velocity)),
        "acc_var": np.mean(np.var(acceleration, axis=0) * len(acceleration)),
        "jerk": np.mean(np.linalg.norm(jerk, axis=1)),
        "path_length": np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)),
    }


def sparc(speed, fs, padlevel=4, fc=10.0, amp_th=0.05):
    """Spectral arc length of a speed profile (Balasubramanian et al. 2012, as in RoboLab); more negative is less
smooth; NaN for a stationary profile or one holding a non-finite sample."""
    speed = np.asarray(speed, float)
    if not np.isfinite(speed).all():
        return float("nan")
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mf = np.abs(np.fft.fft(speed, nfft))
    keep = f <= fc
    f, mf = f[keep], mf[keep]
    if mf.max() <= 0:
        return float("nan")
    mf = mf / mf.max()
    above = np.flatnonzero(mf >= amp_th)
    f, mf = f[above[0]: above[-1] + 1], mf[above[0]: above[-1] + 1]
    if len(f) < 2:
        return float("nan")
    return float(-np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(mf) ** 2)))


def integrated_squared_jerk(positions, dt):
    "Time integral of the squared jerk (central differences, trapezoid rule; RoboLab's ISJ)."
    positions = np.asarray(positions, float)
    if len(positions) < 4:
        return 0.0
    jerk = positions
    for _ in range(3):
        jerk = np.gradient(jerk, dt, axis=0)
    return float(trapezoid(np.sum(jerk ** 2, axis=1), dx=dt))


def speed_profile(positions, dt):
    positions = np.asarray(positions, float)
    if len(positions) < 2:
        return np.zeros(len(positions))
    return np.linalg.norm(np.gradient(positions, dt, axis=0), axis=1)


def smoothness_metrics(positions, dt, prefix):
    """``{prefix}_isj``, ``{prefix}_sparc`` (per-joint mean for "joint"), and for "ee" the speed max / mean [m/s]."""
    positions = np.asarray(positions, float)
    out = {f"{prefix}_isj": integrated_squared_jerk(positions, dt)}
    if prefix == "joint":
        profiles = [np.abs(np.gradient(positions[:, j], dt)) for j in range(positions.shape[1])] \
            if len(positions) > 1 else []
        errors = np.geterr()
        if (len(positions) > _THREADED_SPARC_MIN_SAMPLES and len(profiles) >= _THREADED_SPARC_MIN_JOINTS
                and all(mode in ("ignore", "warn", "raise") for mode in errors.values())):
            # same scalar formula under the caller's error modes, column order kept: the reduction is unchanged
            def measure(profile):
                with np.errstate(**errors):
                    return sparc(profile, 1.0 / dt)

            with ThreadPoolExecutor(min(_SPARC_WORKERS, len(profiles)), thread_name_prefix="metrics") as pool:
                values = list(pool.map(measure, profiles))
        else:
            values = [sparc(p, 1.0 / dt) for p in profiles]
        out["joint_sparc_mean"] = float(np.nanmean(values)) if values and not np.all(np.isnan(values)) else float("nan")
    else:
        speed = speed_profile(positions, dt)
        out["ee_sparc"] = sparc(speed, 1.0 / dt) if len(speed) > 1 else float("nan")
        out["ee_speed_max"] = float(speed.max()) if len(speed) else 0.0
        out["ee_speed_mean"] = float(speed.mean()) if len(speed) else 0.0
    return out


def tracking_rmse(commands, states):
    """Mean over joints of the RMS command error one control step later (RoboLab's joint_rmse_mean); None if short."""
    commands, states = np.asarray(commands, float), np.asarray(states, float)
    samples = min(len(commands), len(states) - 1)
    if samples <= 0:
        return None
    err = states[1:samples + 1] - commands[:samples]
    return float(np.sqrt(np.mean(err ** 2, axis=0)).mean())


def motion_fields(q, commands, ee, dt, track=True):
    """One rollout's motion columns from arm ``q`` / ``commands`` and ``ee`` positions per step at period ``dt``."""
    motion, cart = motion_metrics(q, dt), motion_metrics(ee, dt)
    return dict(
        joint_vel_var=motion["vel_var"], joint_acc_var=motion["acc_var"],
        joint_jerk=motion["jerk"], joint_path_length=motion["path_length"],
        cart_jerk=cart["jerk"], cart_path_length=cart["path_length"],
        **smoothness_metrics(q, dt, "joint"), **smoothness_metrics(ee, dt, "ee"),
        joint_rmse_mean=tracking_rmse(commands, q) if track else None,
    )


TIPPED_ANGLE = np.radians(60.0)
MOVED_DISTANCE = 0.02       # m, a distractor counted as disturbed
FALLEN_BELOW = 0.05         # m below the surface top: the main object left the workspace


def failure_events(initial, final, roles, surface_z):
    """End-of-rollout events from ``{name: (position, quat_xyzw)}`` snapshots: ``main_out_of_scene`` (FALLEN_BELOW
under the surface top, or under its own start when planned below it), ``main_tipped``, ``distractors_moved``."""
    main = next(n for n, r in roles.items() if r == "main")
    p0, q0 = initial[main]
    p1, q1 = final[main]
    up0 = Rotation.from_quat(q0).apply([0.0, 0.0, 1.0])
    up1 = Rotation.from_quat(q1).apply([0.0, 0.0, 1.0])
    tipped = float(np.arccos(np.clip(np.dot(up0, up1), -1.0, 1.0))) > TIPPED_ANGLE
    moved = sum(1 for n, r in roles.items() if r == "distractor"
                and np.linalg.norm(np.asarray(final[n][0][:2]) - np.asarray(initial[n][0][:2])) > MOVED_DISTANCE)
    floor = min(float(surface_z), float(p0[2]))
    return {"main_out_of_scene": bool(p1[2] < floor - FALLEN_BELOW), "main_tipped": bool(tipped),
            "distractors_moved": int(moved)}


#: Consecutive control steps the grasp flag must read false before a grasp counts as ended (0.2 s at 15 Hz): the
#: per-step flag flickers while an object is carried (upstream issue #52), and each flicker read as a drop.
GRASP_RELEASE_STEPS = 3


class EpisodeMetrics:
    """Per-env episode bookkeeping both engines share: rising-edge collisions, the robot's environment contact force
(peak and impulse), drops, the end countdown (``terminal_steps``, success step included), pose snapshots, and
``release_is_not_a_drop`` (DROID)."""

    def __init__(self, num_envs, dt, *, terminal_steps=1, release_is_not_a_drop=False):
        self.num_envs, self.dt = num_envs, dt
        self.terminal_steps, self.release_is_not_a_drop = terminal_steps, release_is_not_a_drop
        self.collisions = np.zeros((num_envs, 2), int)      # (self, environment) counts
        # The force behind the environment flag [N], per active step: its largest value and its sum x dt [N s].
        # None until an engine hands forces (an engine without collision sensors never does).
        self.env_force_peak = self.env_impulse = None
        self.drops = np.zeros(num_envs, int)
        self.succeeded = np.zeros(num_envs, bool)
        self.steps_left = np.full(num_envs, terminal_steps)
        self.initial_poses = [None] * num_envs
        self.final_poses = [None] * num_envs
        self._in_contact = np.zeros((num_envs, 2), bool)
        self._grasping = np.zeros(num_envs, bool)
        self._grasp_misses = np.zeros(num_envs, int)

    def _mask(self, active):
        return np.ones(self.num_envs, bool) if active is None else np.asarray(active, bool)

    def contacts(self, flags, active=None, env_force=None):
        """Count a collision when a (self, environment) contact flag rises in an active env; ``env_force`` (N,) [N]:
        the robot's contact force with everything but the task objects now (what the environment flag thresholds),
        kept as each active env's peak and control-rate impulse. Non-finite forces (a blown world) are not kept."""
        flags = np.asarray(flags, bool).reshape(self.num_envs, 2)
        active = self._mask(active)
        self.collisions += flags & ~self._in_contact & active[:, None]
        self._in_contact = flags
        if env_force is not None:
            force = np.asarray(env_force, float).reshape(self.num_envs)
            force = np.where(active & np.isfinite(force), np.maximum(force, 0.0), 0.0)
            if self.env_force_peak is None:
                self.env_force_peak, self.env_impulse = np.zeros(self.num_envs), np.zeros(self.num_envs)
            self.env_force_peak = np.maximum(self.env_force_peak, force)
            self.env_impulse = self.env_impulse + force * self.dt

    def contact_force_fields(self, i) -> dict:
        "Env i's ``env_contact_force_peak`` [N] and ``env_contact_impulse`` [N s]; None when no force was read."
        if self.env_force_peak is None:
            return dict(env_contact_force_peak=None, env_contact_impulse=None)
        return dict(env_contact_force_peak=float(self.env_force_peak[i]),
                    env_contact_impulse=float(self.env_impulse[i]))

    def grasps(self, grasping, placed, active=None):
        """Count a drop when an active grasp ends unplaced; ``placed`` is bools or ``placed(mask)``, read lazily. A grasp
        ends once the flag has read false for GRASP_RELEASE_STEPS active steps in a row."""
        grasping = np.asarray(grasping, bool).reshape(self.num_envs)
        missing = self._mask(active) & self._grasping & ~grasping
        self._grasp_misses = np.where(missing, self._grasp_misses + 1, 0)
        released = self._grasp_misses >= GRASP_RELEASE_STEPS
        if released.any():
            placed = placed(released) if callable(placed) else placed
            self.drops += released & ~np.asarray(placed, bool).reshape(self.num_envs)
        self._grasping = grasping | (self._grasping & ~released)
        self._grasp_misses[released] = 0

    def finished(self, success, active=None):
        """Advance the countdown of active succeeded envs (``success`` latched); which finish at this step."""
        active = self._mask(active)
        self.succeeded |= np.asarray(success, bool).reshape(self.num_envs) & active
        self.steps_left[self.succeeded & active] -= 1
        return active & self.succeeded & (self.steps_left <= 0)

    def snapshot(self, poses, which="final", envs=None):
        "Record ``{object: (position, quat_xyzw)}`` per env (``poses[i]``) as the initial or final poses."
        target = self.initial_poses if which == "initial" else self.final_poses
        for i in range(self.num_envs) if envs is None else envs:
            target[i] = poses[i]

    def object_drops(self, i, placement_succeeded=False):
        "Env i's reported drops: one fewer after a successful placement when ``release_is_not_a_drop``."
        if self.release_is_not_a_drop and placement_succeeded:
            return max(0, int(self.drops[i]) - 1)
        return int(self.drops[i])


#: The one report schema both engines write (realm_logging.save_results). Columns an engine cannot
#: measure are None; ``qpos`` / ``actions`` trail the row and go to the parquets, not the CSV.
RESULT_COLUMNS = (
    "run_id", "task", "perturbation", "instruction", "model", "robot", "real2sim", "env",
    "binary_SR", "task_progression", "task_progression_timestamps", "stage", "steps", "placed_fraction",
    "joint_vel_var", "joint_acc_var", "joint_jerk", "joint_path_length", "joint_isj", "joint_sparc_mean",
    "joint_rmse_mean", "cart_path_length", "cart_jerk", "ee_isj", "ee_sparc", "ee_speed_max", "ee_speed_mean",
    "collisions_self", "collisions_env",
    # the robot's contact force with the table, ground and props (the force collisions_env thresholds): peak, impulse
    "env_contact_force_peak", "env_contact_impulse",
    "object_drops", "main_out_of_scene", "main_tipped", "distractors_moved",
    "placeholders", "unsupported", "sim_fault_reason",
    # MuJoCo-Warp constraint-row / contact overflow of the episode (realm/sim/solver_overflow.py; None on PhysX)
    "constraint_rows_dropped", "nefc_peak", "nefc_overflow_substeps", "ncon_peak", "ncon_overflow_substeps",
)


def failing_stage(flags, succeeded: bool) -> str:
    """The report's ``stage`` of an episode: the first stage of ``flags`` (``{stage: passed}`` in ladder order) not
    passed; SUCCESS when every stage passed and the episode succeeded, else the last stage (every stage passed at
    some step but the success did not hold)."""
    missing = next((stage for stage, passed in flags.items() if not passed), None)
    if missing is not None:
        return missing
    return "SUCCESS" if succeeded else list(flags)[-1]


def result_row(**fields):
    "One report row: every RESULT_COLUMNS key (None when not given), then the trajectories when given."
    unknown = set(fields) - set(RESULT_COLUMNS) - {"qpos", "actions"}
    if unknown:
        raise KeyError(f"result row fields not in RESULT_COLUMNS: {sorted(unknown)}")
    row = {k: fields.get(k) for k in RESULT_COLUMNS}
    row["real2sim"] = row["real2sim"] or "Simulated"
    row["env"] = row["env"] or "REALM"
    for k in ("qpos", "actions"):
        if k in fields:
            row[k] = fields[k]
    return row
