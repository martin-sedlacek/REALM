# Release notes: REALM 1.5.0 (DROID)

REALM 1.5.0 moves the DROID benchmark to Isaac Lab: the Franka Panda with the Robotiq
2F-85 gripper on the ten REALM10 twin tasks (`REALM_DROID10_TWIN`, drawers included) under the 17 settings, on Isaac
Sim PhysX + Kit RTX (the default) and Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`).

**Validation.** This release was validated with scripted probes and references, summarised under
[Validation](#validation); no full trained-policy evaluation was run on this version (the pi0.5 probes are in
[Known issues](Known-Issues.md)), so policy success rates on this version are not established.

## Behaviour kept from 1.x

- `SB-NOUN` on `put_banana_into_box` and `stack_cubes` draws one layout: each scene has one distractor that can be
  promoted to the main object, so the setting has one variant. This is 1.x behaviour.
- The drawers' `V-VIEW` (`open_drawer`, `close_drawer`) is the one pinned 1.x camera pair: one variant. This is 1.x
  behaviour.
- The plans record the version: results of 1.5.0 are a condition of their own, not comparable with other
  versions ([Reproducibility](Reproducibility.md)).

## Robot model

- The simulated Franka (Isaac Sim 6.2 `franka.usd`) models every link as a point mass at its joint origin (inertia
  about 1e-6 kg m^2); robot gravity is disabled; the wrist keeps the Franka hand body (0.558 kg) under the Robotiq
  2F-85, which the real DROID arm does not carry. Joint control compensates the Coriolis term of the identified Panda
  model, not of these links ([Known issues](Known-Issues.md)).
- **The arm's passive dynamics are fitted to the real DROID arm (moves numbers).** Armature and viscous joint
  friction of joints 1-7 (`realm/robots/definitions/droid.yaml`) are identified by CMA-ES on open-loop joint replays
  of real DROID 1.0.1 episodes (16 train, 7 held out, stratified by speed; `tooling/robots/arm_replay/sysid.py`). The
  controller is unchanged (the DROID impedance gains, effort limits and Coriolis term of `realm/robots/droid_control.py`).
  On the 7 held-out episodes, steps before the first gripper close, the sim state after command t against the real
  state one control period later (row t + 2), median over episodes: objective 1.358 -> 0.757, worst-joint mean error
  1.18 -> 0.56 deg, hand position 0.60 -> 0.38 cm, extra lag of the real arm over the sim 1 -> 0 steps. The fitted
  arm is softer and slower than before, as the real arm is. Coulomb joint friction stays 0 and link masses are the
  asset's: a fit that also moved them (`--robot DROID_sysid28`, opt-in) tracked slightly better (0.689) but left a
  0.6-1.5 deg stiction dead band on joints 5-7. Hold drift at reset is 7e-8 rad over 10 s, joint 7 does not chatter,
  small joint steps converge, and same-seed runs are bit-identical (PhysX). The fit is on PhysX; Newton uses the same
  values. Results recorded before this change are reproduced with `--robot DROID_v15pre` (the pre-fit arm); they are
  not comparable with the default's.

## Known limitations on Newton + OVRTX

PhysX + Kit RTX gates this release; Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`) is reported beside it and is
not gated. What [Known issues](Known-Issues.md) states for it:

- `put_banana_into_box` cannot be done on Newton yet: in the hand probe the pads hold the banana at 40-52 N and it
  still slips out (0/16 carried at both grasps tried; PhysX carries 14/16). The cause is not explained.
- `open_drawer`: a sweep across the drawer front drags the drawer 13-15 % open on Newton and earns OPEN_JOINT_SMALL
  in 16/16 envs; on PhysX the same sweep earns nothing beyond touch. A stated property: the engines differ in path
 .
- Gripper: Newton's five Robotiq followers track the leader `finger_joint` through a soft equality; they briefly
  reach 1.27-1.55x the leader's 1.6 rad/s cap, for at most 8 steps (16.7 ms), and track it to 12.9 mrad. Stated,
  not a defect.
- Determinism: DROID cannot run `--deterministic` on Newton (more than 60 degrees of freedom). Same-seed Newton runs
  differ in the open gripper's closure by up to 7.6e-4 of its range and in the arm joints by up to 6e-6 rad; no
  scoring input moved.
- Rendering: OVRTX frames are darker than Kit RTX's at the same state, on every channel: by 8.2-43.2 grey levels over
  ten Default pairs (step-0 frames of external_0 and the wrist) and 27.5-41.4 on external_1.
- `V-LIGHT`: OVRTX 0.7, the renderer of the release image, authors no ambient term on its render products, so on
  Newton + OVRTX the draw scales the scene's lights and dome only; on Kit RTX it also scales the ambient term.

## Changes from 1.x

- Simulator faults are not scored: a rollout the simulator ended (`PHYSICS_NAN`, `PHYSICS_DIVERGED`, `BLANK_FRAMES`) has blank `binary_SR` and `task_progression` and counts in no statistic of the cell's summary; `summary.json` tallies it under `sim_faults` and `rollouts` counts the scored rollouts only. 1.x counted such a rollout as a failure. A success reached before the fault stands. Cells with no fault score as before.
- Thin-floor placement targets on PhysX: a placement target whose spawned collider measures thinner than 7 mm (the thinner of its central floor and its walls) gets a spawn-time contact offset of V_REF x dt - thickness + 2.5 mm (V_REF 1.716 m/s, a 150 mm fall; `realm/sim/colliders/thin_floor.py`), on the receiver only; Newton is unchanged. 1.x let released objects through those floors or flung them (put_banana_into_box's box: 91 of 264 releases at 5-135 mm; now 0/262). Plans are unchanged; the Default cells that change are put_banana_into_box (its box) and put_green_block_into_bowl (its bowl), plus the perturbation envs that draw a target under 7 mm; every other cell is bit-identical.
- PLACE_ONTO on a laid or measured target: a target the plan lays on its side, or one with a measured basin (a `containers` row in `top_profiles.yaml`, planned at 1.1x its `open_above_scale` or more), is read in its rest frame and the stacked object must rest on its surface; 1.x tested the box top of the target's world box, so a cube on a lying cutting board or in a deep plate was never credited. Plans are unchanged; 61 of 5,152 DROID twin envs can change (SB-VRB stack), no Default cell; upright targets score bit-identically.
- B-HOBJ: 1.x drew the velocity and joint-friction factors and never applied them (1.x `realm/environments/perturbations/b_hobj.py:15`, applied lines 18-27; mass scaled by U(0.25, 3)); 1.5 applies all six `exp(U(-1, 1))` factors, the velocity cap included (`realm/sim/hidden_physics.py:16`).
- Drawer joint friction: 1.x stepped the asset's unitless `physxJoint:jointFriction 1.0` (PhysX's coefficient model); in 1.5 it is not delivered on either engine (Known-Issues). 1.x drawers had no drive damping (0); 1.5 sets REALM's task-joint damping.
- Spawn heights now rest the delivered collider: every planned box's vertical bound is the delivered collider's under the planned rotation where it differs from the turned extent box by more than 1 mm (`COLLIDER_BOUND_TOL_M`); the source is the measured hull of the colliders both engines spawn (`realm/config/objects/rest_poses.yaml`, generated by the rest-pose generator (maintainer tool, not shipped)), scaled to the planned size (`realm/environments/collider_hull.py`). 1.x and earlier 2.0 trees dropped rest-turned objects by up to 51 mm (and planned a few proud hulls 1.2 mm into their support). Plans move in z only (no draw, xy or orientation change): 99 of the 340 DROID cells (10 twins x 17 settings x seeds 1234 / 2026; 2,056 of 8,050 rollout plans), and 490 of 1,734 plan-golden cells across the four robots; every other plan is byte-identical. An object the file does not measure keeps its rotated extent box, counted (`collider_hull.missing_hulls`).
- Scoring fixes for upstream issues #50, #51, #52 and #54 and the open_drawer touch credit. Plans and physics are unchanged; only scores and `object_drops` move:
  - ROTATED (rotate_mug, rotate_marker) also requires the object not tipped more than 20 deg from its reset attitude (`predicates.kept_upright`) and released, for the final stage's 0.5 s hold. 1.x credited a mug knocked onto its side or a marker still turning in the hand.
  - LIFT_LARGE (pick_spoon, pick_water_bottle) needs the object's lowest point 3 cm up (was 7.5 cm), still grasped, moved 10 cm and held 0.5 s. 1.x failed flat objects carried a few centimetres up.
  - `object_drops` counts a grasp loss only after the grasp reads false for 3 control steps in a row (`metrics.GRASP_RELEASE_STEPS`); 1.x counted every single-step flicker while the object was carried.
  - `put`'s MOVE_CLOSE (put_banana_into_box, put_green_block_into_bowl) measures from the object to the target's box, not to its origin (upstream issue #51): an object lowered into a corner of the 28.6 x 23 cm box could sit more than 0.125 m from the box's origin, so the ladder never read PLACE_INTO. Other task types keep the origin distance.
  - `open_drawer`'s TOUCH_AND_MOVE_JOINT needs the drawer opened by more than 2.5 % of its range while touched. 1.x tested `initial - openness < 0.025`, which an unmoved drawer passes, so touching the cabinet earned 2 of 5 stages (0.4 task progression; pi0.5 at Default: 10 of 16 rollouts scored 0.4 without opening the drawer). `close_drawer` already required the motion.
- Upstream issues #49 (contact-view proximity gating, an OmniGibson patch) and #53 (a leaning cube credited on top) do not apply: 1.5 reads contacts without OmniGibson, and PLACE_ONTO needs the object's lowest point on the target's top, released and at rest.

- DROID twin backgrounds: each twin's panorama is projected on its room's measured shape (wall distance every 5 deg, capture and ceiling height, from Poly Haven's room measurements) instead of a generic 4 m cylinder, and the robot stands at a measured free spot facing the room. Five twins moved to roomier Poly Haven interiors (pick_spoon: relax_inn_seaview_suite, pick_water_bottle: pine_attic, put_green_block_into_bowl: small_empty_room_3, both drawers: lythwood_lounge). This changes the policy's images on the twin stages, so twin numbers from earlier 1.5 builds are not comparable. The twin furniture files are now named `<class>_twin_<n>` instead of by BEHAVIOR model ID; their content and load order are unchanged.

- Opt-in render options, defaults unchanged: `--render_passes N` is shorthand for the query step's passes (`--n_pre_obs_renders N`; negative: `--no-render_on_demand`); `--video_every N` films every N-th control step at a fixed cadence (video at 15 / N fps) instead of every observation the policy is shown; `--rendering_mode fast` is `quality` with global illumination, reflections, ambient occlusion and translucency off (Kit RTX; on OVRTX it renders as `rt`). The same keywords on `realm.run.eval.evaluate`.

## Validation

PhysX + Kit RTX gates this release; Newton + OVRTX is measured and reported beside it. Seed 1234 unless stated.

- **Settings matrix.** DROID x 10 twins x 17 settings: every cell is ready or a declared refusal (158 pass, 9 refused,
  3 not applicable per preset). Every setting read back from the engine and renderer after reset equals the plan.
- **Plans.** Byte-identical per seed; host layout audits of 10 twins x 17 settings x 2 seeds x 25 rollouts at 0 reset
  overlaps. Visual-only settings leave the trajectory unchanged, semantic-only settings leave scene and frames unchanged.
- **Physics delivery.** What REALM declares (masses, joints, friction, colliders, drives) equals what each engine steps
  with, on 10 twins x {Default, B-HOBJ} x both presets: 0 unexplained mismatches. Objects rest, settle and stay on their
  support at reset; drop-into-receiver integrity fixed on PhysX (the thin-floor rule above).
- **Control.** Joint, `ee_absolute` and `ee_delta` step response, gravity hold, joint limits and unreachable targets on
  both presets; 23 real DROID 1.0.1 episodes replayed in three control modes; gripper convention per policy adapter;
  15 Hz control over 120 Hz physics with chunk boundaries at the model horizon.
- **Cameras.** Delivered intrinsics and poses read back from both renderers equal the plan (K within 1e-5 px, positions
  within 1e-7 m) on 163 cells.
- **Scripted references.** A waypoint script per task completes every ladder stage through physics at Default on PhysX,
  16/16 envs, except `put_banana_into_box` (6/16; the banana slips in the 2F-85's grasp) and `open_drawer` (8/8 with the
  release reference); the Newton exceptions are in [Known issues](Known-Issues.md).
- **Negative scoring.** Noise, sweep and push probes on 10 twins x 17 settings x both presets earn no grasp, lift,
  placement or joint stage they did not perform; the drawer sweep on Newton is the one stated exception (above).
- **Repeatability.** PhysX `--deterministic` is exact on all 10 twins; Newton same-seed runs stay within the spread above.
- **Release run.** 1,090 cells (10 x 17 x both presets); every result column present, finite and consistent
  (`realm check-run`); a gallery of the first policy frames of every ready cell on both renderers.
- **Clean install.** A fresh clone, a new data root and the image built as [Installation](Installation.md) describes:
  `realm validate --assets` at 0 errors, Quick-Start and `check-run` pass, the container preflight and tier-2 smoke
  tests pass, and `--deterministic` rollouts equal the frozen release tree's at atol 0.
- **After the twin background change.** Rerun on the final tree: the settings matrix with its first-frame gallery on
  both presets (158 pass, 9 refused, 3 not applicable each, the same as before), the tier-2 smoke tests (126/126),
  `realm validate --assets` at 0 errors, and a from-scratch twin asset build equal to the recorded digests (108/108).
  The release run and the fresh-clone determinism comparison above were measured on the earlier backgrounds.
