# R. DROID release track: REALM 1.5

Written by the planner on 2026-11-26 at the maintainer's request: "make a new set of work ... focused around DROID
only, whose outcome is a fully verified physics integrity, control integrity, scene augmentations, everything
working for the REALM tasks including drawers now ... get the repo to a state that we can cut out the droid part
and release it as REALM v1.5 before the full v2 release".

The ledger is [REALM-1.5-Release](REALM-1.5-Release.md) (R0.3): every gate's result is one row there.

## Outcome

One frozen commit of `main`, one image, on which:
1. all ten REALM10 twins (`REALM_DROID10_TWIN`, drawers included) x 17 settings run on DROID, with every cell either
   passing its gates or being a declared refusal with a reason;
2. every claim in the release notes (physics, control, augmentations, scoring) points to evidence taken on that
   commit, or on an earlier commit with a stated reason why it still holds;
3. a tool produces the DROID-only tree from that commit, and the tree passes its own host checks and a GPU slice
   from a clean clone with freshly fetched assets.

## Scope

- Robot: `DROID` (Franka + Robotiq 2F-85) with its three control modes (joint, `ee_absolute`, `ee_delta`).
  Out of the cut unless the maintainer says otherwise: every shared robot (`DROID_specialist`, `DROID_yubi` and
  `DROID_realm_usd` were removed from the repository on 2026-11-29), the native suites, Steel, the campaign tooling.
- Tasks: the ten twins. Settings: all 17. Seeds: 1234 for every gate; 2026 added where a gate is about layouts.
- Engines: PhysX + Kit is the release gate (the default). Newton + OVRTX runs every gate as a second column and
  must be free of crashes; its failures are listed in the release notes, they do not block (assumption A1 below).
- Image: the Newton 1.9 image (`realm_a57b989.sif` recipe). R starts on `main` after `newton19-port` merges.

## Rules

- Standing rules hold: no asset file edited, nothing written to the shared asset root, rules not objects, one
  setting for both engines unless a split is needed, host-testable logic, GPU work only in held L40S allocations
  through `srun --overlap`, stacked lanes verified in one batch, a passing representative slice closes a check.
  The one exception to "slice is enough" is R8, the release run, which is the full DROID matrix once.
- PhysX + Kit behaviour changes only through the maintainer. Unparking the drawers is asked for by the maintainer;
  every other PhysX-moving fix found here is a Q with before/after.
- Non-DROID code is not refactored for this track. Where DROID and the shared robots share a module, the module
  stays shared; the cut is a build product (R7), not a fork of the code.
- No `VERSION` change on `main`. The cut tree carries its own version file, written by the cut tool.
- Every gate result is one ledger row (R0.3). A gate without a row is not done.

## Assumptions I made (the maintainer may overrule; none blocks R0-R4)

- A1. PhysX + Kit gates the release; Newton is reported beside it.
- A2. No trained-policy evaluation for now (maintainer, 2026-11-27: "no trained policy evals now just
  development"): R6 is out of the track. R5.3's scripted reference rollouts are therefore the only positive evidence
  that every stage can be earned through physics and are required for all ten tasks on PhysX; R3.5's dummy-client
  test is the only check of what a policy receives. The release notes and the ledger say "validated with scripted
  probes and references only; no trained policy was evaluated on this version".
- A3. The drawers get a scripted probe that really pulls and pushes the drawer with the arm (R1.4). It lives in
  `tooling/physics/`, uses the shipped EE controller and is a probe, not a revival of `realm/expert`.
- A4. The cut is a tree produced on a local branch `release-1.5`; nothing is pushed anywhere and no destination
  repository is assumed.

## R0. Freeze the scope and the ledger (host, first)

1. Matrix file (`r15/matrix.json`, kept with the ledger's evidence) from `python -m realm validate --matrix` restricted to DROID:
   every (task, setting) with `ready` / `refused(reason)`; with the drawers counted as executable. State the
   expected totals (today: 162 ready + 8 declared gates).
2. Open-items census: every line of `wiki/Status.md#open`, `wiki/Newton-TODO.md`, `wiki/Known-Issues.md`,
   `wiki/Simulation-Truth.md` and `wiki/Benchmark-Parity.md` that touches DROID, the twins, the Robotiq, the DROID
   cameras or a setting, as one table: item, owner stage below (R1-R7), or "not release-relevant" with a reason.
   Nothing DROID-related may stay outside the table.
3. Ledger `wiki/REALM-1.5-Release.md`: one row per gate of this plan: gate id, what it proves, commit, command,
   evidence path, verdict, date. It replaces scattered "owed" lines for DROID.
4. Expected-changes list for the track (the rule: every change lists what it may move before it lands): what unparking the drawers and each planned fix may move,
   and what must not move (the eight executable twins' plan hashes and goldens, PhysX results of the eight twins).

## R1. Drawers (`open_drawer`, `close_drawer`)

Order matters: geometry and joint first, then the arm, then the settings, then the gate comes off.

1. Host: reset-geometry audit and layout rules on both drawer twins for all ready settings (0 pairs over 1 mm,
   robot start pose clear of the cabinet and the cut table); stage audit: no stage true at the end of the warm-up,
   margin to each threshold (`JOINT_MOVE_THRESHOLD` 0.025, OPEN/CLOSE small / large / full) as a table; the
   `close_drawer` start state (drawer out by how much, and whether that is CLOSE-credit-free).
2. Delivery census of the cabinet on both presets: every joint's limits, velocity cap (0.1 m/s authored on all
   five drawers), effort, stiffness, damping, friction, drive; body masses; collider kind per part; handle bar
   geometry. Declared vs engine, 0 unexplained rows.
3. Drawer force-step probe on both engines (owed in Newton-TODO): a force along the drawer axis on the drawer
   body, no robot: steady speed against the cap, travel reaches the limit, no rebound past range, the ladder walks
   REACH-free stages in order and holds FULL for the final hold; then released: the drawer stays (no creep over
   10 s at Default and at the B-HOBJ extremes).
4. Arm probe (A3): from the cabinet USD read the driven drawer's handle bar and joint axis (as the parked expert
   did), move to the bar with `ee_absolute`, pinch, pull along the axis (open) / push the bar (close). Per preset,
   16 envs, seeds 1234 and 2026: success rate, peak handle force, finger joint range, PHYSICS_DIVERGED / NaN,
   whether the pull needs more than the Robotiq's grip (slip count), joint-limit proximity of the arm over the
   pull. Gate: the task is solvable through physics on PhysX (>= 14 / 16 at Default) with no fault; Newton reported.
5. Settings on the drawers, each as "applied as planned + hold + arm probe on a slice":
   B-HOBJ (joint friction, damping, effort, velocity factors: the extremes must stay openable by the arm probe; if
   not, the factor range for articulated mains is a finding for the maintainer), V-SC (distractors on the cut
   table, none blocking the drawer's travel volume: add the swept volume of the drawer as occupied area if the
   planner does not have it), VB-POSE (cabinet pose range against reach: IK check over the whole pull at every drawn
   pose; one env per wave on Newton), SB-NOUN (the middle drawer found and scored), V-VIEW (no camera inside the
   cabinet or grazing it: the inside-geometry check on every calibrated pair), V-BG, V-LIGHT, V-AUG, S-*
   (the two "cabinet" audit hints reviewed against images). SB-VRB, VB-MOBJ, VSB-NOBJ stay refused; say why in
   Tasks.
6. Negative scoring on the drawers: hold, noise, sweep, push credit table (no stage beyond what the contact
   earns; in particular `close_drawer` must not be closed by a sweep that only brushes it, and `open_drawer`
   TOUCH_AND_MOVE_JOINT must not be earned by cabinet wobble).
7. Remove the gate (`realm/environments/availability.py`, `DRAWER_TASK_TYPES` use, the docs' "parked" lines, the
   Known-Issues row), add the drawers to the `scenes` suite level, the twin matrix and the determinism gate.
   One question to the maintainer with the tables before the merge.

## R2. Physics integrity (all ten twins, DROID)

1. Delivery census (P8.1) for DROID x 10 tasks x {Default, B-HOBJ} x both presets on the release image: masses,
   inertia, friction, restitution, combine mode, offsets, collider kind, joint limits and drives, solver iterations
   in effect. Gate: 0 unexplained mismatches; every explained one named in the ledger.
2. Value census for the same bodies: density 30-12,000 kg/m^3, mass 2 g to the clip, no fallback constant; the
   Franka and 2F-85 limits against the manufacturers' sheets (maintainer, 2026-11-27: "use Panda"; compare against
   the Panda sheet only, no FR3 side-by-side).
3. Rest and energy: every twin at Default, 10 s hold, 16 envs: drift, kinetic energy without robot contact,
   objects off support, tipping. Then the same over all 17 settings at seeds 1234 and 2026 as rates per cell
   (maintainer's bar: a low off-support rate is fine; ejections, NaN, crashes are defects).
4. The hand, with the drive the maintainer kept (17 N m/rad, 4 N m): squeeze force over time through the action
   path at 15 Hz and by direct target (cap, restart at each command), closing time against the 2F-85 sheet, and a
   carry test for every main object a task lifts or carries (block, banana, spoon, bottle, marker, mug, cubes):
   lift 15 cm, hold 5 s, move at arm speed; slip and tilt per preset. Fix the probe's `gripper_dof_force` read first.
5. Contact faults: the press-into-support cells at 16/1 on the release image (count of PHYSICS_DIVERGED; kept as a
   documented known behaviour unless it moved), put_banana NaN rate on Newton 1.9 (20 x 16 as before), the
   PhysX `pick_water_bottle` V-SC seed-1234 scene-build failure (`lid__v7`) and the VSB-NOBJ displaced bottle on
   DROID: reproduce or close each.
6. Cross-env independence and repeatability: PhysX `--deterministic` exact on all ten twins; Newton within the
   gate's spread; a 1-env vs 16-env comparison of the same rollout on PhysX (rate of stage flips, not bit-equality).
7. Remaining P8 rows that touch DROID (D-identity after the depenetration cap, incline on the twin supports).

## R3. Control and observation integrity

1. For joint, `ee_absolute`, `ee_delta` on both presets on the release image: step response (rise, overshoot,
   steady error), tracking of a chirp, gravity hold, behaviour at joint limits and at an unreachable EE target
   (no runaway, the command saturates as documented).
2. Real-episode replay on the release image: at least 20 DROID 1.0.1 episodes (today: 4), all three modes, both
   presets; mean absolute joint and EE error against the alignment bar (EE under 1 cm good; today 12-30 mm, mostly
   actuation lag: report with and without a fixed lag removed so the residual is visible); every replayed command
   inside the simulated joint, velocity and effort limits (P8.2.4). No gain is retuned.
3. Gripper channel: command convention (0/1, width, binarisation threshold) per policy adapter, closing and
   opening time, and the recorded gripper state convention in the observation, against DROID's data.
4. Action path timing: 15 Hz control over 120 Hz physics, chunk handling at the model's horizon (8 for pi0.5),
   no dropped or repeated action at chunk boundaries, render on demand delivering the frame of the query step
   (`tests/test_render_count.py` extended to the release matrix if cells are missing).
5. Observations against the DROID dataset contract: image sizes and order (the two default policy views (external_0, wrist); external_1 under --multi-view), intrinsics and
   extrinsics delivered vs `cameras.yaml` / `camera_extrinsics.yaml` (read back from the renderer), proprioception
   layout and units, instruction string per S-* setting as the client receives it. One host test with a dummy
   client that records exactly what a policy would get, per adapter (debug, openpi, DreamZero).
6. Kit vs OVRTX frames of the same state for the ten Default cells: a contact sheet and per-channel statistics;
   stated as a known difference with numbers, not gated.
7. Controller model vs simulated arm (added 2026-11-27): the engine's mass, centre of mass and inertia of every Franka link of
   the Nucleus `franka.usd` on both presets (from R2.1's census) against `droid_control.panda_chain()`, link by
   link, with link5's CoM x sign stated; on the host, the Coriolis torque of both models (current file and the
   franka_ros sign) against the engine-derived model along the R3.2 replay trajectories (max and mean per joint);
   on GPU, joint tracking error on the R3.2 replay with each sign (probe override only). A sign change moves DROID
   on PhysX and goes to the maintainer with the before / after; every differing link goes in the release notes.

## R4. Scene augmentations: every setting does what its row in Tasks-and-Perturbations says

For each of the 17 settings x 10 tasks (ready cells), seeds 1234 and 2026:
1. Applied as planned, by read-back from the engine or renderer after reset, compared with the plan journal:
   V-AUG (the image op and its parameters on the delivered frame), V-VIEW (camera poses), V-SC (models and poses,
   main and target fixed), V-LIGHT (light scale and temperature on every light incl. dome and ambient; pixel mean
   moves in the drawn direction on both renderers), V-BG (room, work light where the table is dim: all four rooms,
   every twin), B-HOBJ (mass and joint factors), VB-POSE (pose), VB-MOBJ (scale, volume and axis caps), VSB-NOBJ
   (model, noun), SB-NOUN / SB-VRB (main, ladder, receiver, instruction), S-* (instruction only; scene bit-equal
   to Default).
2. "Only what it says": for visual-only settings the physics state trajectory under hold equals Default's (PhysX
   exact, or the stated reuse noise); for semantic-only settings scene and frames equal Default's.
3. Layout diversity per cell: distinct plan hashes and main-object poses over the suite's rollouts; minimum
   pairwise distance; no setting collapses to one layout.
4. Validity per cell from R2.3's rates plus reset geometry at 0 violations.
5. Known items closed or stated: SB-VRB orange planned on the bowl rim, V-BG work light beyond seed 0, warehouse
   lights not following V-LIGHT, V-LIGHT in place on Newton (G7) with PhysX rebuilding.
6. Gallery for the maintainer: first policy frame of every ready cell (the two default policy views (external_0, wrist); external_1 under --multi-view, on a multi-view set), both renderers, one page
   per task; the maintainer's visual sign-off is a ledger row.

## R5. Scoring integrity on the ten twins

1. Negative: the credit table (hold, noise, sweep, tracked push) for 10 tasks x 17 settings on both presets on the
   release image; no stage that names a grasp, lift, placement or joint motion earned without it. Reuse R2.3 runs.
2. Predicate audit per stage kind used by the ten tasks (cheapest satisfying state), including the drawer stages
   and the switch; thresholds without a source (POUR is not in this suite; `REST_SPEED_MPS`, the rotate threshold,
   the lift height, the joint thresholds) listed with their source or "chosen" for the release notes.
3. Positive without a policy: for each task one scripted reference rollout that completes it through physics
   (R1.4's arm probe pattern generalised: a fixed EE waypoint script per task type read from the plan, tooling
   only), so that every stage of every ladder is seen true on GPU at least once per preset and the success hold
   and horizon rules are exercised. A task whose reference cannot complete on PhysX is a release blocker to
   discuss; on Newton it is a listed limitation.
4. Report columns: every column of `Result-Columns.md` present, finite and consistent for DROID runs (success vs
   last stage, progress monotone, fault verdicts exclusive), on the R8 output.

## R6. Trained-policy acceptance (out of the track for now, A2)

`pi05_droid_jointpos` through the openpi server, one tree, one image: ten tasks x Default, both presets, 16 envs x
16 repeats; then a slice of settings (one visual, one semantic, one behavioural per task). Read: success with
CI, per-stage progress, fault rates, and a review of every credited success and a sample of failures on video
(false credit and false refusal counts). An EE-control checkpoint if one exists, to exercise `ee_*` with a policy.
This is the only stage that shows the benchmark measures what a policy does. It is out for now (A2), so the release
notes say "validated with scripted probes and references only; no trained policy was evaluated on this version".

## R7. The cut

1. Dependency census (host): the import closure of every DROID entry point (`python -m realm` evaluate / validate /
   audit with robot DROID, the DROID tests, the policy clients for DROID) and the data closure (task YAMLs, stage
   and twin configs, object rows the ten twins and their pools can draw, robot and camera configs, goldens).
   Output `tooling/release/droid_manifest.yaml`: kept paths, and for each shared module kept, why.
2. `tooling/release/cut_droid.py`: writes the tree (kept files, a version file `1.5.0`, a README and wiki subset
   regenerated for DROID: Quick-Start, Installation, Containers, Tasks, Tasks-and-Perturbations, Control-Modes,
   Result-Columns, Known-Issues, Reproducibility, the release notes from the ledger). Deterministic: same commit,
   same tree hash.
3. Gates on the cut tree: `make check` green; no import of a path outside the manifest (a test that fails on a
   shared-robot import); no internal paths, hostnames, user names, job ids or tokens (grep gate over the tree);
   no 1.x dataset keys, no bimanual names unless the manifest justifies the file; licences and the asset
   `MANIFEST.csv` rows for every asset the cut can fetch; `CITATION.cff` current.
4. Clean-room run: clone the cut into a fresh directory, fetch assets with the documented command into a NEW
   data directory (never the shared root), build or pull the image by the documented steps, run Quick-Start and the
   DROID tier-2 suite on a held L40S. Every step that needed knowledge not in the docs is a doc defect to fix.
5. Plans from the cut equal plans from `main` for all DROID cells (hash-equal), and a PhysX `--deterministic`
   rollout from the cut equals `main`'s.

## R8. Release run and sign-off

On the frozen commit and image: 10 tasks x 17 settings x both presets, seed 1234, the suite's rollout count, hold
policy and the reference scripts (no trained policy, A2). Output: the release table (per cell: ready / refused,
fault counts, off-support rate, reference success, build and run time, env-steps/s), the gallery, the ledger with
every row filled. Then one question to the maintainer with the table, the list of known limitations and the open
decisions. The tag and any push are the maintainer's.

## Order and lanes

- Host lane, now (no GPU, no dependency on the image switch): R0, R1.1, R4.3, R5.2, R7.1, R3.5's dummy-client
  test, the R0.2 census.
- First GPU queue (drawers; evidence `r15/laneA/`): R1.2 -> R1.3 -> R1.4 -> R1.5 -> R1.6 -> maintainer review -> R1.7.
- Second GPU queue (eight executable twins, in parallel on a second GPU; evidence `r15/laneB/`): R2.1 -> R2.3/R5.1 (one run feeds both) ->
  R2.4 -> R3.1-R3.4 -> R4.1-R4.2 -> R2.5-R2.7.
- Then R5.3 on all ten (required, A2), R7.2-R7.5, R8 last; R6 is out.
- Batch rule: lanes merge to `main` in batches with one GPU verification per batch; the drawers' unpark is its own
  batch because it changes the suite.

## What this track does not do

G1D, YAM, the native suites, swappable grippers, Steel, the non-DROID gripper force work (owned by a colleague),
scripted experts as a product, DROID100, reproduction of the paper's numbers.
