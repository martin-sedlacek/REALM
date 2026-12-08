"""Task rules and numeric constants shared by planning and scoring."""

from __future__ import annotations

import numpy as np

from realm.common.policy_conventions import (  # noqa: F401
    GRIPPER_OPEN_ABOVE_HALF,
    GRIPPER_OPEN_BELOW_HALF,
)

COMPATIBILITY_MATRIX = {
    "put": ["pick", "rotate", "stack"],
    "push": [],
    "pick": ["put", "rotate", "stack"],
    "rotate": ["put", "pick", "stack"],
    "stack": ["put", "pick", "rotate"],
    "open_drawer": ["close_drawer"],
    "close_drawer": ["open_drawer"],
}

VERB_PHRASE = {
    "pick": "pick up",
    "put": "put",
    "rotate": "rotate",
    "stack": "stack",
    "push": "push",
    "open_drawer": "open",
    "close_drawer": "close",
}

#: The DROID suite under realm/config/tasks: `--task_id` N selects `<DROID_SUITE>/<SUPPORTED_TASKS[N]>/default.yaml`.
#: Drawer configs plan offline; environments/availability.py gates their execution.
DROID_SUITE = "REALM_DROID10_TWIN"

# (perturbation -> task types) the planner refuses with NotImplementedError, each deliberately:
#   SB-VRB   drawers: no target object, so no placeable receiver on a cabinet (1.x refusal).
#            push: COMPATIBILITY_MATRIX["push"] is empty, so the cell would duplicate Default.
#   SB-NOUN  push: no distractor to promote to main object (1.x refusal).
#   VB-MOBJ  drawers: keeps the 1.x verdict; lifting the gate needs a VERSION bump.
#   VSB-NOBJ push + drawers: SimReady has no second articulated switch or cabinet to swap in.
UNSUPPORTED_BY_PERTURBATION = {
    "SB-VRB": {"open_drawer", "close_drawer", "push"},
    "SB-NOUN": {"push"},
    "VB-MOBJ": {"open_drawer", "close_drawer"},
    "VSB-NOBJ": {"push", "open_drawer", "close_drawer"},
}


# Environment and rollout constants.
DEFAULT_RESET_JOINTPOS = np.array([0, -1 / 5 * np.pi, 0, -4 / 5 * np.pi, 0, 3 / 5 * np.pi, 0.0])
DROID_BASE_HEIGHT = 0.863891
#: Renders before the warm-up steps (1.x value); every DROID wave uses it.
WARMUP_RENDERS = 30
#: Reset settle (s), both engines: the plan's poses and the arm's start pose held this long before the warm-up.
SETTLE_S = 2.0
#: Reset drop (m): every movable, non-articulated object spawns this far above its planned rest and falls onto it
#: during the settle (as in 1.x), so nothing starts in contact. The plan itself is unchanged.
SPAWN_DROP_M = 0.05
SPAWN_DROP_MIN_M = 0.02
#: The drop on Newton (m): MuJoCo-Warp bounces a light bottle off its pan after 5 cm, while 2 cm lands it upright.
NEWTON_SPAWN_DROP_M = 0.02


def spawn_drop_m(physics_family: str) -> float:
    "The reset drop (m) both engines write movable objects with on ``physics_family`` (``newton`` / ``physx``)."
    return max(NEWTON_SPAWN_DROP_M if physics_family == "newton" else SPAWN_DROP_M, SPAWN_DROP_MIN_M)


#: Gap (m) above a container's measured inner floor (render mesh) at which the plan rests an object: the collider
#: may stand a little proud of the render floor.
CONTAINER_REST_CLEARANCE = 0.002
MASS_CLIP_KG = 2.0
#: PhysX: a main / target object thinner than this (m, mean thickness 2V/A of its collider mesh) collides as a convex
#: rung instead of its SDF, since SDF-vs-convex contacts miss thin features (a 0.9 mm spoon handle gave 0 N).
THIN_GRASP_FEATURE_M = 0.005
#: Mass rule (``realm.assets.mass_rule``): an authored mass outside this band around the rule's estimate is replaced
#: by the estimate, since some SimReady masses are implausible (a 191 g teaspoon).
PLAUSIBLE_MASS_RATIO = (0.5, 1.5)
RECEIVER_MAX_DIM = 0.185
DISTRACTOR_MAX_DIM = 0.12
#: V-AUG: blur or sharpen with |sigma| (px) uniform in SIGMA_ABS_RANGE, and brighten or darken by a gain log-uniform in
#: GAIN_RANGE; magnitudes stay away from "no change" so every example is visibly perturbed.
SIGMA_ABS_RANGE = (1.0, 2.5)
GAIN_RANGE = (1.2, 1.6)
#: V-BG rooms, both engines. The order is the RNG index (``rng.integers(len(ROOMS))``): never reorder.
BACKGROUND_ROOMS = ("simple_room", "warehouse", "office", "hospital")
#: V-LIGHT: every light's intensity times one log-uniform scale, and one colour temperature (K, uniform in mired). The
#: bounds are the darkest and brightest at which every twin's objects still read (tune on fresh scenes: RTX lags edits).
LIGHT_SCALE_RANGE = (0.25, 2.0)
LIGHT_TEMPERATURE_RANGE_K = (3500.0, 12000.0)
RESCALE_RANGE = (0.5, 1.5)
MAX_VOLUME_FACTOR = 1.5
RESCALE_MAX_TRIES = 1000
DRAWER_BBOX_CLIP = (0.4, 0.75)
TABLETOP_BBOX_CLIP = (0.02, 0.175)
SWITCH_DZ_RANGE = 0.15
SWITCH_DXY_RANGE = 0.075
DRAWER_YAW_NOISE_STD = (0, 0, 0.12)
DRAWER_YAW_NOISE_MEAN = (0, 0, 0.25)
DRAWER_YAW_CLIP_MIN = [-3.14, -3.14, 0]
DRAWER_YAW_CLIP_MAX = [3.14, 3.14, 0.57]
#: 1.x clipped the drawer's absolute yaw to DRAWER_YAW_CLIP_* with an authored yaw of 0.1745 rad; the twins clip the
#: yaw offset instead, to the same window: [-0.1745, 0.3955] rad.
DRAWER_YAW_1X_AUTHORED_RAD = 0.17453288
DRAWER_YAW_OFFSET_MIN = [DRAWER_YAW_CLIP_MIN[0], DRAWER_YAW_CLIP_MIN[1], DRAWER_YAW_CLIP_MIN[2] - DRAWER_YAW_1X_AUTHORED_RAD]
DRAWER_YAW_OFFSET_MAX = [DRAWER_YAW_CLIP_MAX[0], DRAWER_YAW_CLIP_MAX[1], DRAWER_YAW_CLIP_MAX[2] - DRAWER_YAW_1X_AUTHORED_RAD]
TABLETOP_YAW_NOISE_STD = (0, 0, 3.14)
DEFAULT_BBOX_EXTENT = (0.08, 0.08, 0.08)
DROP_HEIGHT = 0.1
VIDEO_TARGET_HEIGHT = 480
#: The evaluation seed both engines and their CLIs default to (planner stream and simulator RNGs).
DEFAULT_SEED = 1234
CONTROL_HZ = 15.0
CONTROL_DT = 1.0 / CONTROL_HZ
TERMINAL_STEPS = 15
SHORT_TRAJECTORY_SAMPLES = 4
PLACEMENT_TASK_TYPES = ("put", "stack")


def settle_steps(seconds, control_hz):
    "Held control steps of a reset settle (both physics engines; truncated)."
    return int(seconds * control_hz)


# ------------------------------------------------------------------------------------------------
# Planner / placement
# ------------------------------------------------------------------------------------------------
TASK_TYPES = ("put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer")
DRAWER_TASK_TYPES = ("open_drawer", "close_drawer")
#: Task types whose main object is fixed to the stage.
FIXED_BASE_TASK_TYPES = ("push", "open_drawer", "close_drawer")
#: Number of distractors V-SC adds on top of the task's own.
V_SC_NUM_DISTRACTORS = 3
#: Redraws of an unplaceable perturbed layout, from the same rollout stream, before the cell fails.
PLACEMENT_TRIES = 8
#: Placement: rejection-sampling attempts and the clearance between footprints.
PLACEMENT_MAX_ATTEMPTS = 25000
PLACEMENT_MIN_SEPARATION = 0.05
#: Fallback gap between footprints when PLACEMENT_MIN_SEPARATION does not fit.
PLACEMENT_FALLBACK_SEPARATION = 0.01
#: Margin kept free along the edges of a support's top when an object overflows the spawn rectangle.
SUPPORT_EDGE_MARGIN = 0.05
#: A support turned more than this from the env axes is planned as its own rectangle, not its env-frame bounding box;
#: at 1 deg a 2 m table's box overshoots by 1.7 cm, inside SUPPORT_EDGE_MARGIN.
SUPPORT_AXIS_TOLERANCE_DEG = 1.0
#: Largest bbox dimension of a graspable VSB-NOBJ replacement.
GRASPABLE_MAX_DIM = 0.15
#: Fewest out-of-domain candidates for a VSB-NOBJ replacement; a smaller pool is a plan-time error, never widened.
VSB_NOBJ_MIN_POOL = 5
#: SB-NOUN on drawer tasks re-targets the instruction's "top" drawer to one of these.
DRAWER_LOCATION_ADJECTIVES = ("middle", "top")
#: Default extrinsics keys when a task config does not name its cameras (1.x values).
DEFAULT_CAM1_KEY = "default"
DEFAULT_CAM2_KEY = "CP3"
#: V-VIEW drops a DROID episode whose external camera rolls more than this (deg): tripod cameras barely roll (median
#: 2.7 deg), so a strong roll is a bad calibration.
V_VIEW_MAX_ROLL_DEG = 21.0
#: V-VIEW pins the drawer tasks to this episode's camera pair (1.x value).
DRAWER_V_VIEW_KEYS = ("ep_001042_cam1", "ep_001042_cam2")
#: Wrist camera mount when the robot definition has no `wrist_camera` block; keeps host plans buildable.
WRIST_CAMERA_FALLBACK = {
    "mount_link": "panda_link8",
    "offset_pos": [0.0, 0.0, 0.0],
    "offset_rot": [0.0, 0.0, 0.0, 1.0],
}

# ------------------------------------------------------------------------------------------------
# Predicates / task progression (values are the 1.x literals)
# ------------------------------------------------------------------------------------------------
#: Filtered contact force (N) above which a robot link (or finger pad) touches an object: below a 40 g block's 0.4 N,
#: above sensor noise.
CONTACT_FORCE_EPS = 0.05
#: Filtered contact force (N) above which the collision flags count a contact (a fault metric, not a stage input).
COLLISION_FORCE_EPS = 1e-3
#: OnTop: |mo AABB bottom - target AABB top| tolerance (m).
ON_TOP_Z_TOL = 0.02
#: Inside: fraction the target AABB is shrunk by in xy before the centre test.
INSIDE_XY_SHRINK = 0.10
#: ToggledOn: switch joint beyond this fraction of its range.
SWITCH_TOGGLE_FRACTION = 0.5
#: REACH: either finger within this distance (m) of the main object's centre.
REACH_DISTANCE = 0.1
#: ROTATED: |table-plane heading change since reset| above this (rad); predicates.heading_delta.
ROTATED_THRESHOLD = 1.1
#: LIFT_*: (distance moved, rise of the lowest point) thresholds (m). LIFT_LARGE asks for the object off the table,
#: not a carrying height: 1.x's 7.5 cm failed flat objects (upstream issue #50).
LIFT_SLIGHT_THRESHOLDS = (0.05, 0.01)
LIFT_LARGE_THRESHOLDS = (0.1, 0.03)
#: PUSH: moved this far without rising (negative lift threshold tolerates a dip) ...
PUSH_THRESHOLDS = (0.1, -0.05)
#: ... and never lifted: lifted means risen by 0.05 (any distance, hence the negative distance).
PUSH_LIFTED_THRESHOLDS = (-0.05, 0.05)
#: MOVE_CLOSE: main-target centre distance (m).
MOVE_CLOSE_DISTANCE = 0.125
#: TOUCH_AND_MOVE_JOINT: openness delta from the reset state.
JOINT_MOVE_THRESHOLD = 0.025
OPEN_JOINT_SMALL = 0.125
OPEN_JOINT_LARGE = 0.65
OPEN_JOINT_FULL = 0.95
CLOSE_JOINT_SMALL = 0.875
CLOSE_JOINT_LARGE = 0.35
CLOSE_JOINT_FULL = 0.05
#: Grasping requires the drive finger joint at least this fraction of the way from open to closed.
FINGER_CLOSURE_FACTOR = 0.25
FINGER_CLOSURE_EPS = 1e-3
#: Robotiq 2F-85 finger_joint positions (rad) the gripper convention is derived from.
GRIPPER_OPEN_QPOS = 0.0
GRIPPER_CLOSED_QPOS = 0.7853982
#: Joint-openness stages: (comparison, threshold) on predicates.joint_fraction.
JOINT_STAGE_THRESHOLDS = {
    "OPEN_JOINT_SMALL": (">", OPEN_JOINT_SMALL),
    "OPEN_JOINT_LARGE": (">", OPEN_JOINT_LARGE),
    "OPEN_JOINT_FULL": (">", OPEN_JOINT_FULL),
    "CLOSE_JOINT_SMALL": ("<", CLOSE_JOINT_SMALL),
    "CLOSE_JOINT_LARGE": ("<", CLOSE_JOINT_LARGE),
    "CLOSE_JOINT_FULL": ("<", CLOSE_JOINT_FULL),
}
#: REACH counts touch only: a finger near an articulated body's centre says nothing about its handle.
REACH_BY_TOUCH_TASK_TYPES = DRAWER_TASK_TYPES
#: Task types TOUCH_AND_MOVE_JOINT is defined for: the drawers by direction, these either way.
EITHER_WAY_JOINT_TASK_TYPES = ("turn_faucet",)
JOINT_MOVE_TASK_TYPES = DRAWER_TASK_TYPES + EITHER_WAY_JOINT_TASK_TYPES
#: MOVE_JOINT_* (turn_faucet): openness moved either way by more than this fraction of the range.
MOVE_JOINT_THRESHOLDS = {
    "MOVE_JOINT_SMALL": OPEN_JOINT_SMALL,
    "MOVE_JOINT_LARGE": OPEN_JOINT_LARGE,
    "MOVE_JOINT_FULL": OPEN_JOINT_FULL,
}
#: POUR: the held main object's z axis tilted more than this (deg) from world up, its centre over the target's.
POUR_MIN_TILT_DEG = 90.0

# ------------------------------------------------------------------------------------------------
# Placement scoring: the thresholds PLACE_INTO / PLACE_ONTO read and the options a spec's `rubric:` block selects.
# ------------------------------------------------------------------------------------------------
#: Stricter containment (`rubric.place_check`: `inside`, `seated_strict`) so an object balanced on a rim fails: the
#: AABB centre at least this far inside the target's xy walls (m) ...
CONTAINER_WALL_MARGIN = 0.01
#: ... the object's bottom no more than this below the target's AABB bottom (m) ...
CONTAINER_FLOOR_TOL = 0.01
#: ... and its centre (`inside`) or bottom (`seated_strict`) this far below the target's top (m; `rubric.rim_margin`).
CONTAINER_RIM_MARGIN = 0.02
#: Upright: the body z axis within this many degrees of world up (a placement target's rest frame).
UPRIGHT_MAX_TILT_DEG = 20.0
#: Support: the main object's lowest point within this fraction of its height of the target's surface ...
SUPPORT_TOL_FRACTION = 0.2
#: ... but never less than this (m; contact offsets and planned-extent error) ...
SUPPORT_TOL_MIN = 0.005
#: ... nor more than the on-top tolerance (m).
SUPPORT_TOL_MAX = ON_TOP_Z_TOL
#: At rest on the target: box centre slower than this (m/s) relative to it, i.e. 3.3 mm per 15 Hz step.
REST_SPEED_MPS = 0.05
