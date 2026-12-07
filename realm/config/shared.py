"""Task rules and numeric constants shared by planning and scoring."""

from __future__ import annotations

import numpy as np

from realm.policy_conventions import (  # noqa: F401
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

#: The DROID benchmark suite under realm/config/tasks: `--task_id` N selects
#: `<DROID_SUITE>/<SUPPORTED_TASKS[N]>/default.yaml`. The REALM10 twins (wiki/REALM10-Twins.md) are
#: the only DROID suite. Drawer configs remain available for offline planning; execution is gated by
#: environments/availability.py until they are explicitly unparked.
DROID_SUITE = "REALM_DROID10_TWIN"

# (perturbation -> task types) the planner refuses with NotImplementedError. Every entry is a
# deliberate refusal with a reason, never an unimplemented branch:
#   SB-VRB   drawers: the drawer configs have no target object, so SB-VRB would have to inject a
#            "receiver" that has no placeable position on a cabinet task (1.x refusal).
#            push: no compatible skill for push (COMPATIBILITY_MATRIX["push"] is empty), so the cell would be
#            Default under another name; refused so validate and the twin matrix say the same (A-R1 a).
#   SB-NOUN  push: the switch task has no distractor to promote to main object (1.x refusal).
#   VB-MOBJ  drawers: gated so the drawer cells keep their 1.x verdict (the planner could scale the
#            cabinet -- lifting the gate is a VERSION-gated decision).
#   VSB-NOBJ push + drawers: SimReady ships static props only, so there is no second articulated
#            switch or cabinet to draw (1.x drew one from its own asset set); until custom_assets/ carries
#            alternates the swap cannot be performed and a no-op would silently duplicate Default.
UNSUPPORTED_BY_PERTURBATION = {
    "SB-VRB": {"open_drawer", "close_drawer", "push"},
    "SB-NOUN": {"push"},
    "VB-MOBJ": {"open_drawer", "close_drawer"},
    "VSB-NOBJ": {"push", "open_drawer", "close_drawer"},
}


# Environment and rollout constants.
DEFAULT_RESET_JOINTPOS = np.array([0, -1 / 5 * np.pi, 0, -4 / 5 * np.pi, 0, 3 / 5 * np.pi, 0.0])
DROID_BASE_HEIGHT = 0.863891
#: Renders before the warm-up steps (1.x warmup: 30 og.sim.render()); every DROID wave uses it.
WARMUP_RENDERS = 30
#: Reset settle (s) per scene kind, both engines (settle_steps): the plan's poses held this long, arms at their
#: start pose. A DROID desk scene (the DROID engine's, and its twins on the shared engine, whose task ``scene:``
#: carries ``droid_twin``) 2.0 s, 30 control steps at CONTROL_HZ before the warm-up; a shared-engine table scene 0.5 s.
SCENE_SETTLE_S = {"droid_desk": 2.0, "table": 0.5}
#: Belt speed (m/s) of a ``scene.conveyor`` without one: the shared engine drives what rests on it
#: (``realm.sim.shared_physics``), and the planner never rests clutter on a moving support.
DEFAULT_BELT_SPEED = 0.05
SETTLE_S = SCENE_SETTLE_S["droid_desk"]
#: DROID reset drop (m): every movable, non-articulated object is written with its lowest point (its
#: planned AABB bottom) this far above where the plan rests it -- its support, a container's floor, or
#: the object it is stacked on, itself already lifted -- and literally dropped onto it in the SETTLE_S
#: settle, as the 1.x warm-up did. Nothing starts in contact, so nothing is pushed apart by the solver.
#: At least SPAWN_DROP_MIN_M. A 5 cm fall lasts 0.1 s; SETTLE_S leaves 1.9 s to come to rest. The plan
#: (x / y / yaw and the planned rest z the journal and scoring use) is unchanged.
SPAWN_DROP_M = 0.05
SPAWN_DROP_MIN_M = 0.02
#: The drop on Newton (m): the minimum. MuJoCo-Warp resolves a 1 m/s landing in one 1/480 s step, on the
#: one contact point per shape pair the first collision pass finds, with about 0.4 restitution at the
#: 0.004 s contact time constant: a 12 g upright bottle that lands in its pan after the 5 cm drop takes an
#: off-centre impulse, leaves at +0.46 m/s with 1.6 rad/s and ends lying 10 cm away (PhysX keeps it
#: upright). After a 2 cm drop (0.63 m/s) it stands within 2.3 mm and 1 deg on DROID and G1D, as after
#: 1 cm and 5 mm; contact refresh rate and detection gap make no difference. PhysX keeps SPAWN_DROP_M, the value its twin evidence was taken with.
NEWTON_SPAWN_DROP_M = 0.02


def spawn_drop_m(physics_family: str) -> float:
    "The reset drop (m) both engines write movable objects with on ``physics_family`` (``newton`` / ``physx``)."
    return max(NEWTON_SPAWN_DROP_M if physics_family == "newton" else SPAWN_DROP_M, SPAWN_DROP_MIN_M)


#: Gap (m) the plan leaves between an object and the measured inner floor of the container it is planned in
#: (``realm.environments.resting.rest_height``): the floor is measured on the render mesh, the collider may
#: stand a little proud of it. The twin builder left the same gap over a container's collider floor.
CONTAINER_REST_CLEARANCE = 0.002
MASS_CLIP_KG = 2.0
#: PhysX: a main / target object whose mesh is thinner than this (m, mean thickness 2V/A of its closed
#: collider mesh, ``colliders.mesh_metrics``) collides as the ladder's convex rung instead of its authored
#: SDF. PhysX samples SDF-vs-convex contacts at the convex shape's vertices: between the Robotiq pads a
#: 0.9 mm teaspoon handle raised no contact at all (0 N on both fingers while the pads closed through it)
#: and a 3.4 mm mug wall gave point contacts that slid off in the lift or pushed a light mug out sideways;
#: a 5.9 mm bowl wall, 14 mm banana and thicker props behave.
THIN_GRASP_FEATURE_M = 0.005
#: Both engines, every movable object, and the planner (REALM's one mass rule, ``realm.assets.mass_rule``): an
#: asset's authored mass is kept only within this band around the rule's estimate (the material class's
#: density over the closed collider mesh / the body's hull for filled goods); outside it the body spawns with
#: the estimate. SimReady packages author masses the twin stand-ins showed implausible: a teaspoon 191 g
#: (steel shell 18.7 g), a wine glass 0.91 kg (glass 0.17 kg), a mug 2.24 kg; and too light: an empty 35 g
#: soda can for a filled one.
PLAUSIBLE_MASS_RATIO = (0.5, 1.5)
RECEIVER_MAX_DIM = 0.185
DISTRACTOR_MAX_DIM = 0.12
#: V-AUG, both engines. Each draw is a magnitude and a direction, each direction equally likely, with the
#: magnitude kept away from "no change" so every V-AUG example is visibly perturbed (draws near zero look
#: like Default). ``sigma``: blur (> 0) with that Gaussian sigma (px) or
#: sharpen (< 0, unsharp mask of |sigma|), |sigma| uniform in SIGMA_ABS_RANGE. ``alpha``: brightness gain,
#: a factor log-uniform in GAIN_RANGE applied as gain or 1/gain (brighten or darken).
SIGMA_ABS_RANGE = (1.0, 2.5)
GAIN_RANGE = (1.2, 1.6)
#: V-BG rooms, both engines. The order is the RNG index (``rng.integers(len(ROOMS))``): never reorder.
BACKGROUND_ROOMS = ("simple_room", "warehouse", "office", "hospital")
#: V-LIGHT, both engines: every light's authored intensity (dome included) times one log-uniform scale, and
#: one colour temperature (K, uniform in mired) for all lights. The range leans dark because the cameras
#: clip highlights long before shadows. Tuned on fresh renders of four twins (Default image means 80-149):
#: 0.25x is the darkest scale at which every object still reads on the darkest twin (rotate_mug, dark wood:
#: image mean 24-29 of 255, a third of the frame below 12; at 0.2x and below the chocolate bar sinks into the
#: table). 2x is the brightest at which the white dice still separate from the white round table
#: (put_banana_into_box mean 178; at 2.5x they merge) and the white marble does not clip (pick_spoon wrist
#: view 1.4 % of the pixels clipped at 2x, 5 % at 2.5x). 3500 K reads clearly warm and 12000 K clearly cool
#: against every room. Edits of a live stage lag in RTX's history and misled a first pass: tune on fresh scenes.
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
#: REALM 1.x clipped the drawer's ABSOLUTE euler-xyz yaw to DRAWER_YAW_CLIP_* (realm/helpers.py add_rotation_noise);
#: its cabinet's authored yaw was 0.1745 rad (euler xyz (pi/2, 0, 0.1745), REALM_DROID10/open_drawer/default.yaml:27),
#: so its yaw OFFSET was clipped to the window less that yaw: [-0.1745, 0.3955] rad (-10.0 .. +22.66 deg). The twins
#: face the robot at yaw pi, so 2.x clips the offset (Tasks-and-Perturbations); this is 1.x's offset window.
DRAWER_YAW_1X_AUTHORED_RAD = 0.17453288
DRAWER_YAW_OFFSET_MIN = [DRAWER_YAW_CLIP_MIN[0], DRAWER_YAW_CLIP_MIN[1], DRAWER_YAW_CLIP_MIN[2] - DRAWER_YAW_1X_AUTHORED_RAD]
DRAWER_YAW_OFFSET_MAX = [DRAWER_YAW_CLIP_MAX[0], DRAWER_YAW_CLIP_MAX[1], DRAWER_YAW_CLIP_MAX[2] - DRAWER_YAW_1X_AUTHORED_RAD]
TABLETOP_YAW_NOISE_STD = (0, 0, 3.14)
DEFAULT_BBOX_EXTENT = (0.08, 0.08, 0.08)
DROP_HEIGHT = 0.1
VIDEO_TARGET_HEIGHT = 480
#: Most pixels a shared-engine video row is tall: its views at the tallest one's height, full-res cameras (720) included.
VIDEO_ROW_HEIGHT = 720
#: The evaluation seed both engines and their CLIs default to (planner stream and simulator RNGs).
DEFAULT_SEED = 1234
CONTROL_HZ = 15.0
CONTROL_DT = 1.0 / CONTROL_HZ
TERMINAL_STEPS = 15
SHORT_TRAJECTORY_SAMPLES = 4
PLACEMENT_TASK_TYPES = ("put", "stack")


def settle_steps(seconds, control_hz):
    "Held control steps of a reset settle (both engines; truncated, as the shared engine always counted)."
    return int(seconds * control_hz)


# ------------------------------------------------------------------------------------------------
# Planner / placement
# ------------------------------------------------------------------------------------------------
TASK_TYPES = ("put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer")
DRAWER_TASK_TYPES = ("open_drawer", "close_drawer")
#: Task types whose main object is fixed to the stage.
FIXED_BASE_TASK_TYPES = ("push", "open_drawer", "close_drawer")
#: Number of distractors V-SC adds on top of the task's own (1.x: sampled at build time).
V_SC_NUM_DISTRACTORS = 3
#: A perturbed layout that cannot be placed (a drawn object does not fit on the support beside the others) is
#: discarded and drawn again from the same rollout stream, this many times, before the cell fails.
PLACEMENT_TRIES = 8
#: Placement: rejection-sampling attempts and the clearance between footprints.
PLACEMENT_MAX_ATTEMPTS = 25000
PLACEMENT_MIN_SEPARATION = 0.05
#: Gap between footprints when the spawn rectangle has no room at PLACEMENT_MIN_SEPARATION
#: (realm.placement fallback): objects may stand close, never inside each other.
PLACEMENT_FALLBACK_SEPARATION = 0.01
#: Margin kept free along the edges of a support's top when an object overflows the spawn rectangle.
SUPPORT_EDGE_MARGIN = 0.05
#: A rectangular support turned by more than this from the env axes (0 / 90 / 180 / 270 deg) is planned on
#: as its own rectangle, not as its env-frame bounding box (realm.placement.Top; the twin builder declares
#: it in the stage entry). Within it the box is the table: at 1 deg the box of a 2 m table reaches 1.7 cm
#: past its corners, inside SUPPORT_EDGE_MARGIN.
SUPPORT_AXIS_TOLERANCE_DEG = 1.0
#: Largest bbox dimension of a graspable VSB-NOBJ replacement.
GRASPABLE_MAX_DIM = 0.15
#: Fewest out-of-domain candidates a VSB-NOBJ cell may draw its replacement from; a smaller pool is a
#: plan-time error (environments/perturbations/out_of_domain.py), never widened.
VSB_NOBJ_MIN_POOL = 5
#: SB-NOUN on drawer tasks re-targets the instruction's "top" drawer to one of these.
DRAWER_LOCATION_ADJECTIVES = ("middle", "top")
#: Default extrinsics keys when a task config does not name its cameras (1.x env_config).
DEFAULT_CAM1_KEY = "default"
DEFAULT_CAM2_KEY = "CP3"
#: V-VIEW drops a DROID episode when either external camera is rolled about its optical axis by more than this.
#: DROID cameras stand on tripods (median |roll| 2.7 deg over the pool); a strong roll is far more likely a bad
#: extrinsic calibration than a camera mounted that way, and renders a view no real camera had. 4.6 % of the poses
#: and 7.5 % of the episodes are above 20 deg.
V_VIEW_MAX_ROLL_DEG = 21.0
#: V-VIEW pins the drawer tasks to this episode's camera pair (1.x v_view.py).
DRAWER_V_VIEW_KEYS = ("ep_001042_cam1", "ep_001042_cam2")
#: Wrist camera mount used when the robot definition YAML does not carry a `wrist_camera` block
#: (the SIM agent's definition is authoritative; this only keeps host plans buildable).
WRIST_CAMERA_FALLBACK = {
    "mount_link": "panda_link8",
    "offset_pos": [0.0, 0.0, 0.0],
    "offset_rot": [0.0, 0.0, 0.0, 1.0],
}

# ------------------------------------------------------------------------------------------------
# Predicates / task progression (values are the 1.x literals)
# ------------------------------------------------------------------------------------------------
#: Contact force (N) above which a robot link counts as touching an object: the one threshold of both scorers
#: (DROID: the filtered normal force of all robot links on the main object, per finger pad for the grasp; the shared
#: robots: each hand link's filtered normal-force vector). Well below the 0.4 N a resting 40 g block presses, above the
#: shared sensors' resting noise (P8 S8: DROID scored at 1 mN, the shared robots at 0.05 N).
CONTACT_FORCE_EPS = 0.05
#: Filtered contact force (N) above which the collision flags (robot self-contact, robot against anything but the
#: task objects) count a contact; a fault metric, not a stage input.
COLLISION_FORCE_EPS = 1e-3
#: OnTop: |mo AABB bottom - target AABB top| tolerance (m).
ON_TOP_Z_TOL = 0.02
#: Inside: fraction the target AABB is shrunk by in xy before the centre test.
INSIDE_XY_SHRINK = 0.10
#: ToggledOn: switch joint beyond this fraction of its range.
SWITCH_TOGGLE_FRACTION = 0.5
#: REACH: either finger within this distance (m) of the main object's centre.
REACH_DISTANCE = 0.1
#: ROTATED: |change of the object's table-plane heading since reset| above this (rad); see
#: predicates.heading_delta (1.x used the rotation vector's z component).
ROTATED_THRESHOLD = 1.1
#: LIFT_*: (distance moved, height gained) thresholds (m).
LIFT_SLIGHT_THRESHOLDS = (0.05, 0.01)
LIFT_LARGE_THRESHOLDS = (0.1, 0.075)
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
#: Grasping requires the drive finger joint to be at least this fraction of the way from open to
#: closed.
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
#: REACH counts touch only: a finger near an articulated body's centre says nothing about reaching
#: its handle. The lid task types exist only in shared (G1/YAM) specs.
REACH_BY_TOUCH_TASK_TYPES = DRAWER_TASK_TYPES + ("open_lid", "close_lid")
#: Task types TOUCH_AND_MOVE_JOINT is defined for: the drawers by direction, these either way.
EITHER_WAY_JOINT_TASK_TYPES = ("turn_faucet",)
JOINT_MOVE_TASK_TYPES = DRAWER_TASK_TYPES + EITHER_WAY_JOINT_TASK_TYPES
#: MOVE_JOINT_* (turn_faucet): openness moved from its reset value by more than this fraction of the joint's
#: range, either way; the fractions the OPEN_JOINT_* stages ask of a drawer opened from closed.
MOVE_JOINT_THRESHOLDS = {
    "MOVE_JOINT_SMALL": OPEN_JOINT_SMALL,
    "MOVE_JOINT_LARGE": OPEN_JOINT_LARGE,
    "MOVE_JOINT_FULL": OPEN_JOINT_FULL,
}
#: POUR: the held main object's z axis tilted more than this many degrees from world up (its opening at or below
#: horizontal), its centre over the target's (see POUR_MOVE_CLOSE_XY_DIST in realm/environments/ladder.py). REALM's own
#: threshold (no external source), signed off by the maintainer 2026-11-22.
POUR_MIN_TILT_DEG = 90.0

# ------------------------------------------------------------------------------------------------
# Shared (G1 / G1D / G1_unitree / YAM) engine scoring inputs. The predicates are the ones above
# (realm/environments/predicates.py); these are the shared engine's sensor threshold and the
# options a shared task spec selects in its `rubric:` block, each with the reason it exists.
# ------------------------------------------------------------------------------------------------
#: Stricter containment a shared spec selects with `rubric.place_check` (`inside`, `seated_strict`;
#: predicates.sunk_into / seated_in) for organisers, holders and baskets whose AABB-only test
#: would accept an object balanced on the rim: the AABB centre at least this far inside the
#: target's xy walls (m) ...
CONTAINER_WALL_MARGIN = 0.01
#: ... the object's bottom no more than this below the target's AABB bottom (m) ...
CONTAINER_FLOOR_TOL = 0.01
#: ... and its centre (`inside`) or bottom (`seated_strict`) this far below the target's top (m),
#: unless the spec sets `rubric.rim_margin`.
CONTAINER_RIM_MARGIN = 0.02
#: UPRIGHT (shared `upright` task type): the body z axis within this many degrees of world up.
UPRIGHT_MAX_TILT_DEG = 20.0
#: PLACE_INTO / PLACE_ONTO support (P8 S2): the main object's lowest point within this fraction of its own height of the
#: target's surface under it ...
SUPPORT_TOL_FRACTION = 0.2
#: ... but never less than this (m; contact offsets and planned-extent error) ...
SUPPORT_TOL_MIN = 0.005
#: ... nor more than the on-top tolerance (m).
SUPPORT_TOL_MAX = ON_TOP_Z_TOL
#: PLACE_INTO / PLACE_ONTO: the main object at rest on its target, its box centre moving slower than this (m/s)
#: relative to the target between two control steps (3.3 mm per step at DROID's 15 Hz): carried by the target, not
#: rolling, sliding or shoved. REALM's own threshold (no external source, as POUR_MIN_TILT_DEG), signed off by the
#: maintainer 2026-11-22.
REST_SPEED_MPS = 0.05
