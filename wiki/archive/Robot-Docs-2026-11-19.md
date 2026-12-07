# Robot and system docs: sections moved out on 2026-11-19

The second docs pass of 2026-11-19 trimmed the robot and system pages (Bimanual, Grippers, Profile and
Architecture; YAM only lost repetition) to what a user or contributor needs. The sections below were engineering history, measurement logs
and decision narratives on those pages; they are copied verbatim from `4eaed9a` (headings demoted one level), with
relative link targets rewritten for this directory. Some values were already stale when they were moved (for
example the YUBI servo and pad friction under "What is modelled", superseded by the grip of 2026-11-18, and the
module paths `realm.sim.cameras.fisheye_outside` / `FisheyePhotometry`, which live in `realm.sim.camera_rules`).
The live pages are authoritative.

## From Shared manipulation engine (`wiki/Bimanual.md` at `4eaed9a`)

#### Physics backends

Isaac Sim PhysX with Kit RTX cameras is the default of both engines. `--sim_preset newton` runs the
same scenes on Newton MuJoCo-Warp with kitless OVRTX cameras at the same per-robot rates (`--sim_preset newton --renderer isaacsim_rtx` for
Kit RTX on Newton, `--sim_preset smoke` for the Warp rasterizer). Pour tasks use rigid
foam balls (`rubric.n_foam_balls`) and run on either engine; on PhysX they keep the historical CPU
simulation device. See [Evaluating policies](../Running-Evaluations.md).
`realm/sim/bimanual/backend.py` owns the differences:

- PhysX knobs (CCD, friction correlation, bounce threshold, contact-last) apply only on PhysX;
  Newton uses its own collision pipeline (`use_mujoco_contacts=False`), as DROID does, with
  4 solver substeps per physics step (`config/engine.py` `NEWTON_SUBSTEPS`, the same count as DROID) and stiff contacts
  (solref 0.004 s, solimp 0.95–0.99; tuned after reset by `sim/newton_setup.py`). With MuJoCo's default
  soft contacts a Dex1 squeeze pushed the apple out of a PhysX-validated grasp.
- MuJoCo-Warp enforces no joint velocity limits. On Newton each joint target moves toward the
  command at the joint's limit every substep, matching PhysX's 0.17 s Dex1 closing time.
- Newton builds its model when the scene is cloned and keeps only `env_0` in USD, so robot edits
  (`configure_articulation`) are authored by the spawn function on the prototype.
- MuJoCo-Warp ignores `physxRigidBody:disableGravity`; gravity-free G1/YAM bodies get
  `mjc:gravcomp = 1`. The official Unitree G1 keeps gravity.
- Dex1 mimic joints stay MuJoCo equality rows on Newton, stiffened to `newton_eq_solref` (0.004 s), and
  the follower is passive as on PhysX (`newton_driven_followers` false): two saturated 40 N drives alone
  have no lateral stiffness and let the fingers and a held object slide 2-4 cm sideways. MuJoCo-Warp runs
  elliptic friction cones (impratio 1000). `BIMAN_NEWTON_FINGER_MIMIC=0` restores drive-only fingers.
  Measurements: [archive](Bimanual-2026.md).
- Newton orders contact partners by body name; the engine remaps them to the configured filter
  order. Static colliders (table, ground) have no body column on either backend.
- The legacy `physxJoint:jointFriction=200` on the Unitree hand and the PhysX pad friction combine
  mode are PhysX-only; Newton does not read them.
- The official Unitree G1 asset declares each link's collider on a `collisions` Xform (with a
  `collisionmeshes` collection), which only PhysX reads; Newton imported it without a single
  collider. On Newton the collision schemas are moved onto the listed meshes and primitives.
- Props spawn with the SimReady `Newton` physics variant selected. Newton clips a convex hull to
  64 vertices *inside* the mesh (up to 8 mm on the apple, which then rolled 27° at rest against
  PhysX's 6°), so `convexHull` colliders keep their full hull. CoACD slivers of decal shells
  (below 1 mm³; MuJoCo refuses to compile them) are dropped, and `[0, 0]` revolute joints
  (SimReady toolbox handle and lock) become fixed joints.
- Scripted-expert raycasts run on Newton's collision shapes (`backend.newton_raycast`) with
  PhysX's result format. PhysX's scene query sees props at their spawn pose (before they settle,
  about 1 cm higher); Newton sees their current pose.

PBD liquid (no shipped task uses it) and the PhysX articulation audit refuse on Newton: Newton's particle solvers (MPM,
XPBD, VBD) are separate solvers, not coupled to MuJoCo-Warp in Isaac Lab 3.0.0.

#### Chiral provenance and dynamics gap (2026-11-12)

A fresh clone of [ponimatkin/chiral](https://github.com/ponimatkin/chiral) at
`554fb5eaf5561278eb3fa559c2949d2ebc051160` confirms that all 119 shared custom robot asset files, including `g1s.usd` and
`SOURCE.json`, are byte-identical to its versions (`tmp/chiral_comparison.json`). Both custom rigs derive from Unitree
`unitree_ros@7d6075f`: `g1s` replaces the G1-D's arms with native G1 arms. The separate
`G1_unitree` profile comes directly from the official Unitree Isaac Lab USD archive above;
it is not the custom hybrid plus an identification fit.

[Current Chiral's embedded fit](https://github.com/ponimatkin/chiral/blob/554fb5eaf5561278eb3fa559c2949d2ebc051160/biman/robots/g1_spec.py#L565)
is enabled by default there (Chiral's `BIMAN_ARM_DYNAMICS=g1d_sysid`). It supplies identified Coulomb friction,
viscous friction and armature for all seven G1D arm joints, with a fitted wrist-camera payload.
For G1 (`g1s`), it transfers the fit only to shoulder pitch/roll/yaw, elbow and wrist roll;
wrist pitch/yaw retain nominal values and the G1D payload is omitted. Chiral attributes the
identification to A. Basl's lab-robot thesis work, fit `sysid/20261026-174034_fit`.

For **G1D** (the maintainer's target), `fitted_dynamics("g1d")` applies all seven identified joint values, and `G1Robot.articulation_cfg` maps static/dynamic Coulomb
efforts and viscous coefficients into Isaac Lab's implicit actuator. The associated payload adds
**0.5022 kg per Dex1 base link** at left COM `(-0.07907, -0.00679, -0.04789)` m, mirrored in y
on the right. The upstream 0.687 kg fit includes the Dex1 mass correction already in our asset;
adding the full 0.687 kg again would double-count that correction. The runtime spawn overlay
combines COM and inertia by the parallel-axis theorem before replication, without rewriting assets.

Gains, gripper settings and latency are unchanged. Provenance records the fit source, all seven
joint indices and payload. Custom G1 keeps nominal dynamics by default; both official Unitree
profiles remain unchanged. Chiral's partial G1 transfer is opt-in:

| `BIMAN_ARM_DYNAMICS` (G1 only) | Arm joints with the G1D fit | Payload |
|---|---|---|
| `nominal` (default) | none | none |
| `g1d_sysid` | shoulder pitch / roll / yaw, elbow, wrist roll (0-4), as in Chiral | none |
| `g1d_sysid_all` | all seven | none |

Gains are unchanged. Provenance records the preset and the fitted joint indices
(`fitted_dynamics(model, arm_dynamics)` in `realm/robots/g1_spec.py`). G1D always uses its full fit, whatever this
setting. Chiral's G1 policy evals ran with `g1d_sysid`, and so does the
[Chiral-parity G1 policy evals](../Running-Evaluations.md#chiral-parity-g1-policy-evals) recipe.
Missing JSON files do not establish the absence of upstream sys-ID: these values are embedded.

#### Arm dynamics validation (2026-11-13)

The G1D fit was replayed against the real G1-D. The input was the thesis's joint probe: 10,815 commanded steps
in hold, step, sine and sweep segments, with the real reference the mean of three robot runs
(`master-thesis/data/sim2real/20261026-*_real.npz`). The replay used
`controller_response replay --robot G1D --actions ... --states ...`, with the table moved out of reach
(`BIMAN_TABLE_Z=-1.0`), because the forward holds otherwise push the arm into the task scene's table. The
comparison pairs the sim state after step k with the real state measured before step k+1. Joint RMSE to the
real robot, in mrad, per segment kind (snapshot 27dd2ae, G1D without the camera payload):

| | hold | step | sine | sweep |
|---|---|---|---|---|
| PhysX, nominal | 7.7 | 5.4 | 6.3 | 9.9 |
| PhysX, fitted | 7.1 | 5.1 | 4.5 | 6.6 |
| Newton, nominal | 7.7 | 5.5 | 6.4 | 10.1 |
| Newton, fitted | 7.7 | 5.3 | 5.4 | 6.8 |
| Thesis (PhysX), nominal / fitted | 6.7 / 7.5 | 4.3 / 3.3 | 5.6 / 4.0 | 9.1 / 5.6 |

The port reproduces the thesis's improvement on both engines. The real run-to-run spread is 0.3-2 mrad.
G1 step responses (`controller_response step`, 0.2 rad) agree between PhysX and Newton for every preset. The fit
damps the shoulder pitch: overshoot drops from 18 % to 1.7 %, and the 90 % rise time grows from 100 ms to
167 ms. This is a tracking check against hardware; task success on the real robot is not part of it.
Reproduce: `ENGINE=physx sbatch ... tooling/bimanual/arm_replay/run.sbatch OUT` (the probe is in that
directory), then `python tooling/bimanual/arm_replay/compare.py OUT`, which prints these tables; the real
runs are read from the master-thesis sim2real data (`--real`, or `REALM_SIM2REAL`).

G1 retains Chiral's original `g1s.usd` appearance, including its stand. The temporary decorative-leg
overlay was removed by maintainer request. For a full-body G1 with legs use `G1_unitree` or
`G1_unitree_native`.

#### Hand friction and contacts

Upstream's `friction=200` represented a legacy PhysX coefficient. Isaac Lab 3.0.0 documents
actuator friction as static Coulomb **effort** (`actuators/actuator_base_cfg.py:131`).
A 200 N effort exceeds the drive force across the 44.5 mm finger range and could lock it.
REALM therefore authors `physxJoint:jointFriction=200` on the four hand joints and leaves the
actuator field unset. Whether Isaac Sim 6.2 preserves that legacy interpretation remains open.

Each opposing finger has three collision-bearing links. Grasp requires contacts on both finger
groups; task-object filtering excludes unrelated contacts. Official pad materials are excluded
from REALM's pad-friction rewrite. The articulation root API is on the fixed `root_joint`,
with `fix_root_link=True` and ground height 0.

The D435 head camera uses `d435_link`; wrist cameras use `*_hand_base_link`.
There is no head stereo pair; requesting one raises explicitly. Ground-truth sensor types and
persistence limits are described in [Evaluating policies](../Running-Evaluations.md).

### Upstream ideas requiring separate review

[Unitree mjlab motor constants](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_g1/g1_constants.py)
may inform inertia/limit comparisons once hardware generations match.
YAMLab pad-aware grasp checks and held-out material/HDRI splits would change benchmark semantics.
Keep all randomization at plan time; review and version such changes separately.

## From Swappable grippers (`wiki/Grippers.md` at `4eaed9a`)

### What is modelled

| | Specialist | YUBI |
|---|---|---|
| Source | `specialist_description` `robots/specialist_actuated` (MJCF, STL) | `yubi-hw` `YUBI Gripper Assy_Dynamixel_ver2` (STEP) with its UR5e flange stack |
| Visual meshes | the description's meshes, every triangle | the CAD tessellation at 0.06 mm, every triangle |
| Mass | 0.475 kg: base 0.413 (with the 180 g X3), fingers 0.029 / 0.034, from the MJCF | 0.529 kg: base 0.338, fingers 0.094 / 0.097, from the BoM materials and print settings |
| Colliders | the description's own: 3 boxes on the base, 3 boxes and 14 CoACD hulls per finger | a convex hull per CAD part on the base; CoACD pieces per jaw part; gears without colliders |
| Finger travel | SDK closed stop -0.262 rad, pads meet -0.152 rad, open 0.698 rad | pads meet 0 rad, open 0.785 rad (AIRoA's range), limit 0.94 rad |
| Servo | kp 116 N m/rad, kv 1.27 + back-EMF 0.62 N m s/rad, 1.96 N m (stall 2.94), 4.72 rad/s, armature 0.023 | the Toyota design (XM430-W350): kp 11.8 N m/rad, back-EMF 0.85 N m s/rad, 2.67 N m (stall 4.1), 4.82 rad/s, armature 0.015 (guess); `REALM_GRIPPER_SERVO=omakase_v5`: OmakaseAI's faster unit (below) |
| Pads | grip tape, friction 1.0 | Hyper V rubber, friction 1.0 |
| Pad contact | torsional (MuJoCo condim 4 on every tip hull of the source MJCF), coefficient 0.01 m (the source's MuJoCo default, 0.005 m, lets a carried cube turn 3-4 degrees under this engine's solver) | torsional (condim 4 on the finger hulls of `yubi-real2sim`), coefficient 0.05 m |
| Look | black prints, fluorescent yellow tips, black tape, bright screws, AprilTag stickers | black prints, red jaws lined with black rubber up to the tip face, black flaps, aluminium flange, black screws |

### Model audit

Model audit (`tooling/bimanual/grippers/model_audit.py`, 2026-11-13): every collider is closed and convex;
every body's centre of mass lies inside its colliders' hull and its inertia is physical. Fit to the
visuals (collider surface off the visual surface, p50 / p95; visual surface within 2 mm of a
collider): Specialist base 1.1 / 12 mm, 100 % (the makers' three boxes, coarse but faithful), jaws
0.3 / 4.5 mm, 93-95 %; YUBI base 0.4 / 6.5 mm, 99.6 %, jaws 0.2 / 2 mm, 85-88 %. Densities: Specialist
556 (base, X3 included) / 705-820 kg/m3 (printed jaws); YUBI base 965; YUBI jaws 2,470-2,820 kg/m3,
high because 12-15 % of each jaw has no collider while the BoM mass covers all of it (their centres of
mass sit 5-7 mm from the nearest collider). Jaws: no overlap while opening; Specialist pads touch at
`pads_meet`, YUBI pads 0.22 mm apart at 0 rad. Mounted at the start pose: YUBI's flange stack overlaps
YAM's `link_5` by 0.44 mm and the G1D wrist by 0.03 mm, bodies of one arm that do not collide at
runtime; the Specialist overlaps nothing. The Specialist's base box encloses its X3 (as in the MJCF).

Convex hulls keep at most 64 vertices (MuJoCo-Warp's hull size); a larger hull is rebuilt from its
own extreme points and stays within 0.25 mm of the original. The gripper materials are not named
`pad`, so the shared engine's Dex1 pad-friction rewrite does not touch them.

### Jaw coupling

One servo drives two mirrored jaws. In the shared engine both jaw joints are driven with half the
servo each, on both engines, and a mimic couples them as the servo's gear train does: a PhysX mimic
joint, on Newton a MuJoCo joint equality. Without the coupling (`REALM_GRIPPER_PHYSX=free`), two
saturated half-servos push with constant, opposite torques and nothing holds the pair's common
angle: a Specialist closed on a 30 mm cube (its close target -0.262 rad lies 0.22 rad behind the
pads, about 13 N m of drive error against a 0.98 N m cap per jaw) swung its jaws together by 0.13
rad peak to peak while carrying it, 0.063 rad shut on each other, and failed the stroke check on
closing (overshoot 0.021 rad, 0.01 rad jitter); YUBI, its drive below the cap, swung 0.0035 rad.
Coupled, both swing 0.000 rad and the YAM arm tracks as without it (2026-11-14, PhysX, pick_place
and the stroke tool). The coupling with only one jaw driven (`REALM_GRIPPER_PHYSX=mimic`: the right
jaw carries the servo, the left follows) leaks torque into the arm when the jaws squeeze each
other: the YAM wrist pitch drifted 0.034-0.051 rad on a shut Specialist. DROID keeps its own mimic
on PhysX. The jaws collide with
each other on both engines, so a closed command ends with the pads pressed together, not at the
commanded stop behind that contact. Every other pair inside a gripper and its arm is filtered as
for the stock profile.

### Wrist cameras against the real dataset

The wrist fisheyes are black outside the lens's image circle (`realm.sim.cameras.fisheye_outside`, from
the f-theta polynomial and the field of view), in RGB and depth on both engines: Kit RTX fills those
pixels with the background, OVRTX left them black. The Specialist's is the frame's inscribed circle
(21 % of the 720 x 720 frame black), YUBI's only the 640 x 480 frame's extreme corners: the whole
traced 200-degree field (387 px), as real YUBI wrist frames are lit to 392-400 px
(OmakaseAI/yubi_d1_v5_bimanual_20260622), not the L180's nominal 180 degrees (367 px).

The whole dataset was compared with the sim (2026-11-13): 187 episodes, 144k frames per wrist.
`tooling/bimanual/grippers/real/scan.py` scans the real frames. `tooling/bimanual/grippers/wrist_view.py` renders the
sim views at 20 openings with depth and robot segmentation. `tooling/bimanual/grippers/real/compare.py`
compares the two.
- **Jaw silhouettes.** In each real opening bin, the jaws are where the frame stays still across the
  frames in which the gripper does not move. The sim jaws are the robot pixels within 0.25 m.
  - Left wrist: inner edges at full open are 128 / 502 px in sim against 126 / 494 real, and the tops
    312 against 310-316. The mask IoU is 0.64-0.72 over the open bins and the 0.02-0.14 rad bins
    (mostly on an object). The best-matching sim opening is the real bin's own opening, so the
    opening scale agrees.
  - Right wrist: the real jaws sit 12-28 px further right at every opening (IoU 0.43-0.61). The sim's
    two cameras are identical, so this reads as that unit's camera turned about 4 deg; the CAD pose
    is kept.
- **Photometry, modelled** (`realm.sim.cameras.FisheyePhotometry`, the camera's `photometry` in
  `grippers.yaml`; `REALM_CAMERA_PHOTOMETRY=0` turns it off). Per frame, after the circle is blanked:
  the lens falloff, then an auto-exposure gain to the real mean level.
  - Real: frames average sRGB 126 inside the circle (p10-p90 116-144). A median 3.6 % of pixels clip
    at 250 or more (p90 15 %); 24 of 187 left-wrist and 43 of 187 right-wrist episodes clip above
    10 % for most of the episode.
  - Falloff: `tooling/bimanual/grippers/real/photometry.py` takes each ring's linear-light mean over the
    centre's, frame by frame. The 95th percentile over 29k frames, over its centre plateau, is 1.0 to
    32 deg off the axis, 0.84 at 55, 0.66 at 71, 0.47 at 84 and 0.29 at the 100-deg edge.
  - Sim: an orange-pyramid wrist frame goes from mean 186 to 126 with the falloff visible. Our studio
    scenes are evenly lit, so the exposure rarely clips them (real clipping is a white tub under lab
    lights against a dark room). A tone curve fitted to the real level histogram on our scenes needed
    a luminance power of 4-5 and darkened the jaws and colours, so `contrast` and `flare` stay
    neutral.
- **Compression, opt-in.** `REALM_CAMERA_JPEG=<quality>` passes every gripper fisheye frame (both
  grippers) through JPEG and back after the photometry: YUBI's ELP streams MJPEG, the Insta360 H.264
  (approximated). Off by default: neither stream's quality is published.
- **Switches.** `REALM_CAMERA_PHOTOMETRY=0` (falloff and exposure off), `REALM_CAMERA_JPEG=<quality>`
  (compression on), `REALM_CAMERA_STREAM=0` (both grippers' camera clocks off: a live view). The image
  circle's blanking stays (no light reaches those pixels).
- **Timing, modelled.** The video runs 3-4 frames (100-133 ms) behind the recorded opening in every
  episode where the fingertips can be tracked (correlation above 0.7; mean 3.6 frames). YUBI's camera
  `stream` is 30 Hz with a 0.10 s latency: 0.117 s old on average.
- **Jaw speed: an opt-in variant.** The default stays the Toyota design (yubi-hw BoM, one XM430-W350,
  as AIRoA runs it). `REALM_GRIPPER_SERVO=omakase_v5` selects this unit's timing (`servo_variants`
  in `grippers.yaml`). The dataset's action is a copy of its state, so the state shows how the real
  jaws move, and the video follows it 4 frames later.
  - Real: free closes (rest open to the pads touching, 379 events) reach 95 % in 0.13-0.15 s median
    (p10 0.10 s), peaking at about 10 rad/s. That is above an XM430-W350's 4.82 rad/s through YUBI's
    1:1 gears, so OmakaseAI's YUBI v5 has a faster drive.
  - `omakase_v5`: velocity 10 rad/s, with back-EMF 4.1 / 10 = 0.41. At that damping the old loop (kp 11.8)
    overshot open by 0.11 rad. A critically damped loop, kp 40 and 1.55 N m s/rad in all, reaches
    95 % in 0.13 s (PhysX) / 0.14 s (Newton) with no overshoot, peaking at 8.9 / 8.2 rad/s.
  - Unmeasured and unchanged: stall torque 4.1 and current limit 2.67 N m (the XM430-W350's), so the
    grip force of anything thicker than a few mm is unchanged. With it `GRASP_BENCH` stays 11/14 on
    PhysX (pen, pencil and teaspoon fail, as with the default).

### PhysX validation

PhysX, the same tools (`--sim_preset physx`, both jaws driven and coupled by the mimic, 480 Hz,
YAM single arm; 2026-11-15): free stroke 0.198 s Specialist / 0.220 s YUBI to 95 %, peak at the
servo's velocity limit (4.72 / 4.82 rad/s), no overshoot (`omakase_v5`: 0.13 s, 8.9 rad/s, at 120
Hz); `GRASP_BENCH` cubes 30 / 45 / 55 mm, cylinder 40 mm, soda can, sphere 40 mm lifted, held 2 s
and shaken: 6/6 for each gripper, the Specialist at most 2.5 deg and 2.5 mm in the hand (the 55 mm
cube; the rest at most 1.4 deg and 0.9 mm), YUBI at most 9.8 deg and 11.6 mm (the soda can; the
rest at most 1.5 deg and 0.8 mm). A 200 g 45 mm cube moves 0.0 / 2.8 mm and the pads never drop
below 11.2 / 8.4 N. At 1200 Hz the same bench moved the Specialist's 45 mm cube 7.2 mm and YUBI's
can 12.6 mm; at 120 Hz at most 3.1 mm (Specialist) and YUBI turned the cylinder 17.3 deg. The
gripper smoke (`tests/test_gripper_smoke.py`) passes on all eight YAM, G1D and G1 profiles at 480
Hz: mirrored jaws, the shut opening as expected, arm drift at most 0.0001 rad.
With the YUBI grip of 2026-11-18 (below; YAM_yubi, 480 Hz, the former grip in the same job by its
knobs): the bench 6/6 again, the cubes and the cylinder at most 0.1 deg and 0.1 mm, the sphere 5.0 deg
and 0.4 mm (former 0.7 deg), the soda can (399 g) 3.2 deg and 13.1 mm (former 10.7 deg and 10.2 mm);
the 200 g 45 mm cube 1.4 deg and 0.6 mm (former 2.8 mm) on 4 N per pad, the 400 mA cap (former 16 N);
the free stroke 0.225 s to 95 % at 4.82 rad/s, no overshoot (former 0.220 s). The gripper smoke
passes on all eight profiles.

**Ported from the makers' simulator** (specialist_description 56985a8, specialist_sim 9a6a4d4;
2026-11-14). What PhysX can carry of `specialist_sim/env.py` `_physics` and the MJCF:
- **Physics rate.** A YAM or G1 robot carrying either gripper steps PhysX at 480 Hz (`physx_hz`,
  `Manipulator.gripper_physics_hz`; `REALM_GRIPPER_PHYSX_HZ` overrides), not the makers' 1200 Hz
  (`PHYSICS_DT`): the lowest rate tested without the recoil, at under half its cost. At the
  rigs' 120 Hz a closing jaw travels 0.04 rad per step, so it meets a held object a step late, sinks
  in and springs back: the Specialist's jaws (its target 0.22 rad behind the pads, the drive
  saturated all the way) passed a 30 mm cube by 0.041 rad and rebounded at 1.9 rad/s, ringing 3
  control steps; YUBI's drive brakes before contact and rebounded at 0.85 rad/s once. Past the
  rest angle at 240 / 480 / 1200 Hz: 0.020 / 0.0007 / 0.0009 rad (Specialist); YUBI 0 at each. A
  pick-and-place episode takes 99 / 116 / 161 s at 240 / 480 / 1200 Hz (about 80 s of it start-up).
  DROID's gripper profiles keep the REALM-DROID preset's rate.
- **Frictions.** The MJCF sets none, so every geom has MuJoCo's 1.0 (`body_friction` was 0.5),
  and the pads' priority 1 makes theirs govern; PhysX takes the larger of the two
  (`friction_combine: max`, MuJoCo's rule for equal priorities). `Gripper.configure` authors both
  frictions and the combine on the composed stage, over the module's built values.
- **Not carried, with the reason.** The contact's SOLREF (0.002 s, critically damped) and SOLIMP
  (0.95, 0.99) as PhysX compliant contact (acceleration spring k = 1 / (d tau^2), b = 2 / (d tau)):
  at 120 Hz it rebounded harder (3.2 rad/s), and the time constants MuJoCo itself would use at 120
  Hz (it raises SOLREF to twice the step) let the pads sink through the cube (jaw at -0.18 to -0.26
  rad, the grasp lost); at 480 Hz rigid contact already rests 0.0006 rad past the contact. A 4 mm
  contact offset or speculative CCD on the jaws changed nothing; a 0.5 m/s depenetration cap cut
  the rebound but left the jaws 0.009 rad deeper. The jaw equality's SOLREF 0.004 s is shorter than
  a step: the mimic stays hard. Elliptic cones and IMPRATIO 100 have no PhysX counterpart. The
  pads' torsional coefficient stays 0.01 (MuJoCo's 0.005 turned the 55 mm cube 3.7 deg against 0.6
  at 1200 Hz). The joints' 3 N m force range and missing velocity limit (the CAD export's
  defaults) stay the SDK's 1.96 N m and the datasheet's 4.72 rad/s. Already matching: the servo
  (kp 116, kv 1.27, armature 0.023, friction 0.02 on the driven joint, here split over the coupled
  jaws), masses, colliders, tags and the lens pose.

### YUBI grip (tuned against UMI policy grasps)

Since 2026-11-18 the YUBI's defaults grip the way a real UMI-trained policy uses it. A UMI policy closes
the jaws to about the contact angle: its demonstrations record the jaw while a person squeezes the rubber
pads onto the object. With rigid pads, pad friction 1.0 averaged and the former soft servo (now the
`openarm` variant), the jaw reached its target with the pads only touching (measured minus commanded
opening +0.006 rad) and a grasped cup slid out on the carry every time. The defaults now
(`grippers.yaml` yubi):
- **Servo**: current-based position control as YUBI-Real2Sim emulates the XM430-W350 (airoa-org/yubi-real2sim
  c1d5d41 `spec_nominal.yaml`): kp 120 N m/rad, kd 6 N m s/rad (5.15 + the motor's 0.85 back-EMF), torque
  capped at 1.783 N m/A x 400 mA = 0.7132 N m. The stiff loop saturates the cap 6 mrad past contact, so a
  target at the contact angle grips with the full torque. Formerly AIRoA's openarm-pipeline driver (kp 11.8,
  1500 mA, 2.67 N m), kept as `REALM_GRIPPER_SERVO=openarm`.
- **Pad friction 4, combine `max`**: YUBI-Real2Sim's pad friction at contact priority 1, so the pad governs
  every contact (`yubi_right.xml` `finger_*_pad_collision`).
- **Compliant pads 3000 N/m** (PhysX compliant contact, critically damped for 50 g): the give of a real grasp
  (rubber pads, printed fingers, the object), so a jaw closed past contact loads the pads as a squeeze does.

Evidence (PhysX, 480 Hz; branch `georgy/yubi-physics-tune`): AIRoA's public pi0.5 cup policy
(huggingface.co/airoa-org/yubi-real2sim-policies `pi05_cup`) run on G1-D and ABC's YAM, every grasp traced,
then replayed from the instant before it (arm and object set to the traced state): close, lift 10 cm, carry
15 cm, hold 2 s, shake.

| Setting (PhysX) | G1-D grasps kept (slip < 5 mm) | ABC YAM grasps kept (slip < 5 mm) |
|---|---|---|
| former: pad friction 1.0 averaged, `openarm` servo | 15 / 28 (10) | 5 / 10 (1) |
| pad friction 4, `max` | 23 / 28 (20) | 9 / 10 (4) |
| + 2 mm rigid rest offset | 21 / 28 (16) | 7 / 10 (7) |
| + compliant pads 1000 N/m | 26 / 28 (24) | 9 / 10 (5) |
| + compliant pads 3000 N/m | 27 / 28 (26) | 9 / 10 (6) |
| + YUBI-Real2Sim servo | 23 / 28 (23) | 10 / 10 (6) |
| + servo + compliant pads 3000 N/m (**default**) | **28 / 28 (28)** | 9 / 10 (6) |

Closed loop, the same policy on its cup-on-plate task under a strict check (the cup released, upright, on
the plate): ABC YAM 8 / 10, G1-D 8 / 10, G1 5 / 10 (YUBI-Real2Sim's own reference, which welds a grasped
object to the hand: 5 / 10); with the former grip 0 of 6. Open, measurable on hardware with a lift, carry
and shake: the real driver's goal current (400 or 1500 mA) and the pad stiffness. Newton: the grippers stay
parked; `REALM_GRIPPER_NEWTON=1` runs one as an experiment (G1-D cup 6 / 10, 4 runs non-finite).

### AIRoA-0 on YUBI (work in progress)

`--policy airoa0` of `tooling/bimanual/eval_policy.py` (`realm/inference/airoa0_client.py`) runs
AIRoA-0's post-trained checkpoints on `YAM_bimanual_yubi` through AIRoA's own policy server (openarm-pipeline
`policy/airoa0_inference`, HTTP `POST /infer`). The client sends both wrist frames and the right tip's pose in
the left tip's frame with the two finger openings, puts each 20 Hz row of relative tip targets on the measured
tips, solves the arm joints by IK and resamples to 30 Hz; before the first query it moves both arms to AIRoA's
ready pose. `tooling/bimanual/airoa0/tasks/orange_pyramid.yaml` scores the four-orange pyramid. No run has
succeeded yet (0/8 on Newton, 0/16 on PhysX); post-training on simulated demonstrations is paused until AIRoA
releases its datasets. Tools: `tooling/bimanual/airoa0/{expert,dataset,openloop}.py`. Run log and the public
YUBI datasets checked: [archive](Grippers-2026.md#airoa-0-on-yubi-work-in-progress).

### Specialist tasks

`SPECIALIST/pick_place` and `SPECIALIST/sort_lego` are the makers' two tasks (specialist-ai/specialist_sim
9a6a4d4, `tasks/pick_place.py`, `tasks/sort_lego`), scored with REALM's protocol: REALM's stages,
holds, perturbations and time limit, not specialist_sim's evaluation. The makers' policy interface
(10 Hz steps executing 5 actions of a 50 Hz chunk; each hand as its base tag's pose and the opening)
waits for their example data and policy.

| Task | Theirs | Here |
|---|---|---|
| pick_place | a 30 mm, 12 g cube onto a 26 mm tape square; won when its middle rests within 23 mm of the tape's, released, for 0.5 s; lost if it falls off the desk | `place_on_mark` (REACH, GRASP, LIFT_SLIGHT, ON_TARGET) with `target_margin` 0.010 and ON_TARGET held 15 steps; the tape a flat 0.8 mm solid; no fall-off failure |
| sort_lego | a TILLGANG tray and a red and a blue AkroBin 30210 at the desk's far edge; 1 to 8 of twelve 2 x 4 bricks in the tray, the rest parked in their bins; success: every started brick in its colour's bin; a missorted brick ends it | `put_all`, place_check inside, two bricks of each colour in the tray and four parked per bin; the bins open boxes (no front ramp or label lip); the layout shifted so the tray is 0.22 m in front of the torso; no failure ends it |

Their frictions (desk 0.26, bricks 0.8, plastic 0.5) are not carried over: REALM's object
material applies. Primitives take the makers' masses (`asset.mass`). The YAM expert solves pick_place
with the stock gripper (success, 147 steps), and `tooling/bimanual/grippers/demo.py` solves it with the
Specialist (lifted 11.5 cm, no slip). Neither grasps a brick in sort_lego: the expert's fingertips
reach below the tray's floor and the demo finds no room for the open jaws.

### YUBI's arm flanges

**YUBI's arm flanges** (`grippers.yaml` `yubi.flanges`). Toyota's assembly guide screws
`BRACKET_GRIPPER` to the gripper's upper plate and bolts it to a `UR5e_FLANGE` on the robot. yubi-hw
ships replacements for the UR5e part on other arms (README "Supported Robot Flanges"). The build
places each part by its holes: every hole lands on a bracket hole of the same diameter (G1 flange 4,
attachment 8), counterbores face away from the bracket, and the Franka flange nests in the attachment's
7 mm recess (its face 0.5 mm proud of the rim).

| Arm | Parts (printed PLA) | Arm face below the bracket | Arm axis from the grasp point | Module |
|---|---|---|---|---|
| G1, G1-D | `UNITREE_G1_FLANGE` | 8.0 mm (UR5e 16.5) | 1.7 mm (UR5e spigot 17 mm) | `yubi_g1.usd` |
| DROID (Franka) | `YUBI_ATTACHMENT` + `FRANKA_FLANGE` | 15.0 mm | 0.7 mm | `yubi_droid.usd` |
| YAM | none in yubi-hw: the UR5e stack on a 12 mm stand-in cylinder | 16.5 mm | 17 mm | `yubi.usd` |

The UR5e flange and its screws and pins leave those two modules; the fingers, camera and frame D are
unchanged, so `measured.json` keeps one set of hinges, TCP and camera, with each module's hash and
masses under `flanges`. The gripper's yaw about the arm axis stays as before (the parts' locating pins
are not matched to the arms' pin holes). janos95/yubi-yam designs a YAM wrist flange for a YUBI
re-motored with the YAM's own DM4310 (not built yet; not Toyota's design), so YAM keeps its stand-in.
The Specialist adapters are plain cylinders and boxes; its makers publish none.

The build's packages other than MuJoCo are unpinned, and a rebuild with newer trimesh or usd-core
writes the same geometry and masses with faces reordered: the committed `specialist.usd` and
`yubi.usd` were kept when the flanged modules were added (2026-11-14).

### Cameras

Each gripper carries its own camera, traced through an f-theta fisheye projection
(`FisheyeCameraCfg`, `fisheyePolynomial`: the angle from the axis as a polynomial of the pixel
radius), which OVRTX and RTX follow beyond 180 degrees. The OpenCV fisheye distortion stops at a
hemisphere and is not used.

| | Specialist: Insta360 X3 | YUBI: ELP-USBFHD01M-L180 |
|---|---|---|
| Device | 114 x 46 x 33.1 mm, 180 g, f/1.9, 1/2" sensors; the rear lens streams 720 x 720 at 30 Hz, an exact 4x downscale of its 2880 px image circle (`insta360_driver`) | OV2710 1/2.7", 1920 x 1080, 3.0 um pixels; M12 lens f = 1.67 mm; 38 x 38 mm board, about 30 g |
| Pose | the lens seat of `specialist_sim` (`camera/lens.py`), moved 4 mm along its axis to the outside of the lens dome | the module in Toyota's CAD (board normal as optical axis, tilted 10 degrees to the jaws), 10 mm behind the lens front as in `yubi-real2sim`; 2 mm and under a degree from that project's registered wrist camera |
| Lens | `specialist_sim`'s calibrated MEI lens (xi 1.948): about 208 degrees across the inscribed disc | `yubi-real2sim`'s `elp-mean-wrist-rgb`: the mean OpenCV-fisheye board calibration of 9 ELP wrist units (f 270.47 px, centre 320.5, 242.5, k1..k4), valid to 100 degrees off the axis |
| Frame | 720 x 720, black outside the disc, as the policy reads it (`reduce_frame`) | 640 x 480, the calibration's own size; the corners lie outside the lens and are black |
| Device stream | 29.97 Hz, a frame reaches the host 0.12 s after its shutter: modelled, see below | MJPEG 640 x 480 at 120 Hz (`yubi-sw`); no latency figure is published, so the view is live |
| Mass in the model | 180 g (published; the description's CAD has 138 g, its inertia is scaled) | 30 g, in the BoM mass model |

The X3's calibrated lens seat lies inside the camera body, which `specialist_sim` hides from its
tracer. No mesh can be hidden from one camera here, so the view point sits just outside the dome
(`lens_advance` in `measured.json`); past 90 degrees the lens sees its own body as the dark rim of
the disc, as the device does. The f-theta polynomial follows the MEI law to 0.13 degrees over 90 % of
the disc radius and 0.5 degrees at its rim (`ftheta_error_deg`).

DROID traces the same lens at its 1280 x 720 wrist resolution, scaled to the frame height and
centred. Not modelled: the X3's rolling shutter, in-camera sharpening and H.264
compression; the ELP's unit-to-unit spread (the calibration is a mean of nine) and
`yubi-real2sim`'s colour gains (`wrist_rgb_calibration.json`, fitted to its own renderer). The
f-theta polynomial follows the ELP calibration to 0.18 degrees over 90 % of the image radius and
0.8 degrees at 100 degrees off the axis. YUBI policies read the frame padded to 224 x 224.
Calibrate both cameras on the real devices before comparing images with recordings.

#### The Specialist's camera lag

The X3 runs on its own clock and its frames arrive late; a policy trained on recordings has only
ever seen such frames. `realm/sim/camera_stream.py` (`Stream`) puts the same thing in front of the
observation, for the Specialist's wrist views on every arm and in both engines:

| | Value | Source |
|---|---|---|
| Frame clock | 30000/1001 Hz, free-running, not locked to the control loop | `specialist_sim` `camera/shutter.py` (`CAMERA_HZ`) |
| Phase | uniform over one frame period, drawn per episode and per lens from the run id; no plan RNG is consumed | `specialist_sim` `Env.reset` draws one per hand per episode |
| Latency | 0.12 s from shutter to host | `specialist_sim` `Cfg.camera_latency`, "the sensor's own delay"; `insta360_driver` measures 148 ms glass to arrival, which is 120 ms plus half a frame period and the test monitor |
| Age of the frame in hand | 0.120 to 0.153 s, 0.137 s on average | latency plus the time since the last shutter |

An observation holds the newest frame whose shutter fell at least 0.12 s before it. The frame
delivered is the engine's render nearest that shutter, so with one render per control step the age
is exact to half a control step: four or five steps back at 30 Hz (YAM, G1), two at DROID's 15 Hz.
`specialist_sim` traces each exposure at its own 1/1200 s physics step instead. An episode opens
with the camera taken to have been running on the opening view, as there. Depth and masks of the
same camera lag with the colour frame. `env.streams[key].age` is the age of what was delivered;
`tests/test_gripper_smoke.py` closes the jaws in view and checks that every delivered frame is
bit-for-bit the earlier render the clock names. Remove `stream` from `grippers.yaml` (and from
`droid_specialist.yaml`) for a live view.

What is not modelled, and why: the host's decode and handoff (6 ms median, `insta360_driver`), the
spread of the camera's own delay (not separable from the measurement method in the makers'
figures), and any delay on the command side. The servo bus runs at 250 Hz (`specialist_sdk`
`bus_rate_hz`), under half a physics step here, and the sources publish no command latency; the
finger's response itself is the servo model above. The proprioceptive state is not delayed
either: `specialist_sim` returns it at the observation's own row. YUBI's camera streams at 30 Hz
with a 0.10 s latency, 0.117 s old on average: the lag of a real YUBI's wrist video behind its
recorded opening (below).

A Specialist policy reads two images per hand, both derived from the 720 x 720 wrist frame by
`realm.robots.grippers.Gripper`:

| View | Function | Definition |
|---|---|---|
| wide | `wide_view(frames)` | `specialist_camera.image.to_image`: block-averaged to 360 x 360 (rounded half up) and zero outside the disc of radius 0.5 widths |
| zoom | `zoom_view(frames)` | a 360 x 360 pinhole along the lens axis, 82.5 degrees across, sampled bilinearly |

No repository defines the zoom view; it appears as `observation.images.<hand>_zoom` in the makers'
state-layer recordings. Its geometry is fitted to the finger tags detected in that video (1.7 px
rms of 281 on both hands) and must be replaced by the makers' definition when it is known. The
same gripper model puts the base tag within 4 px (of 281) of its place in their real wide frames.
No policy client consumes these views yet.

## From Simulator profiles (`wiki/Profile.md` at `4eaed9a`)

### Headline

**DROID against G1D on Newton (P5, 2026-11-17): 2.25x = 2.00 from 15 Hz vs 30 Hz control x 1.12 real cost.**
DROID's 169 env-steps/s against G1D's 381 is not a 2.25x cost gap. A DROID env-step simulates 1/15 s and a G1D
env-step 1/30 s. Per simulated second DROID costs 1.12x G1D. Details:
[DROID step cost against G1D](#droid-step-cost-against-g1d-p5).

### Current (2026-11-15, `1f5bc21`, L40S)

From [Status](../Status.md): one L40S per run, 16 envs x 800 steps, debug hold policy, render on demand, the
second run of two so the render cache is warm (`tmp/profile/l40s_1f5bc21/`). Env-steps/s, whole run /
excluding build and reset:

| profile | PhysX + Kit | Newton + OVRTX | Newton / PhysX (excl.) |
|---|---|---|---|
| DROID | 134.6 / 171.8 | 106.6 / 176.2 | 1.03x |
| G1D | 182.3 / 220.4 | 182.0 / 413.7 | 1.88x |
| YAM crank bimanual | 196.8 / 242.7 | 174.6 / 387.3 | 1.60x |

- Newton steps faster (G1D physics + render 16 s against 47 s on PhysX) but builds slower (33-37 s against
  11-15 s), so short runs favour PhysX and long ones Newton.
- DROID on Newton pays for physics, not control. The unsynchronised split above (control 48 s, 3.5 ms per
  call, physics 14 s) charges asynchronous physics to the control phase's first read (`control_readback`,
  26.6 s). Synchronised (`--perf sync_profile`; T9, 2026-11-16, `bd531bc`, Newton + OVRTX, 16 envs x 800
  steps, hold policy): physics 51.4 s (3.7 ms per 240 Hz physics tick of two solver substeps), control
  33.1 s, `control_readback` 1.6 s, the Coriolis term (`control_dynamics`) about 1.7 s per run. Why DROID
  is slower per env-step than G1D: [below](#droid-step-cost-against-g1d-p5).
- DROID's `policy_observe` bucket (up to `91ca724`, about 0.9 s) became `policy` (about 0.2 s) plus separate
  `status`, `collisions` and `terminal_snapshot` buckets. It is not a rename: do not compare `policy_observe`
  with `policy` across commits.
- Env-steps/s do not compare across control rates: DROID steps at 15 Hz, G1D and YAM at 30 Hz.
- Phase timings are unsynchronized wall clock unless taken with `--perf sync_profile`; asynchronous GPU
  work can be charged to a later phase.

### DROID step cost against G1D (P5)

P5, 2026-11-17, `533764e`, one L40S, Newton + OVRTX, cameras on, render on demand, debug hold policy, 16 envs
x 800 steps. DROID: twin `put_green_block_into_bowl`. G1D: `DROID10/put_green_block_into_bowl` (the same
seven objects); `G1/put_fruit_on_plate` (T9's cell) agrees. Throughput from unsynchronised `profile` runs;
the split from a synchronised run plus a probe that times the Newton tick and replays its captured CUDA
graphs (collision, solver substeps, sensors) on the live scene. Probe, runner and analysis:
`tmp/p5/` of the P5 worktree (gitignored).

Env-steps/s excluding build and reset: DROID 169.2, G1D 380.7, so G1D is 2.25x faster per env-step.

- **2.00x is simulated time, not cost.** DROID's control rate is 15 Hz, G1D's 30 Hz, so a DROID env-step
  simulates twice as long. Both engines run MuJoCo-Warp at 480 Hz and collide at 240 Hz. DROID does this
  as 16 ticks of 240 Hz x 2 substeps, colliding once per tick. G1D does 4 ticks of 120 Hz x 4 substeps,
  colliding every second substep.
- **1.12x is real extra cost.** Per simulated second (16 envs), DROID takes 1419 ms of wall time and G1D
  1261 ms.
- **Solver settings are identical.** Both engines use `mjwarp_solver_fields`: elliptic cones,
  implicitfast, impratio 1000, Newton's collision pipeline, and Isaac Lab's 100 / 50 iterations at
  tolerance 1e-6. About 3.2 solver iterations are used per world on both.

Where DROID's extra cost per simulated second comes from (synchronised wall ms, 16 envs):

| part | DROID | G1D | DROID - G1D |
|---|---|---|---|
| host impedance control, every 240 Hz tick (`control`) | 549 | 0 | +549 |
| Newton GPU, whole tick graph | 812 | 662 | +149 |
| of which collision (1.09 ms against 0.29 ms per pass, 240 passes/s each) | 261 | 71 | +190 |
| of which solver substeps | 310 | 482 | -172 |
| of which sensors | 19 | 49 | -30 |
| of which the rest of the tick graph (not split) | 222 | 61 | +161 |
| Isaac Lab around the tick (Newton host, `sim.step`, write, `scene.update`) | 321 | 529 | -208 |
| render | 135 | 204 | -69 |
| scoring (DROID `snapshot`; G1D `score` + `collisions` + `observe`) | 80 | 269 | -189 |
| rest of the loop | 69 | 147 | -78 |
| total, synchronised | 1965 | 1811 | +154 |
| total, unsynchronised | 1419 | 1261 | +158 |

- **Host control is the largest single part.** DROID computes its impedance torque on the host every
  240 Hz tick: 36.6 ms of a 131 ms synchronised control step. The parts are `control_state` 13.1 ms,
  `control_effort` 11.7 ms, and readback + Coriolis + upload 4.7 ms. G1D's implicit PD runs inside the
  solver.
- **Scene content drives collision cost.** A DROID world has 311 collision shapes (292 convex hulls),
  92,208 mesh triangles and 508,272 explicit shape pairs. G1D's world has 123 shapes, 20,316 triangles and
  99,488 pairs. Contacts and constraint rows per world are comparable: 65 against 82 contacts, 100
  against 120 rows. One DROID collision pass costs 3.7x G1D's. A DROID solver substep is cheaper
  (0.73 ms against 0.94 ms; nv 73 against 61, but 6 actuators against 34).
- **G1D pays more around the tick and in scoring**, which offsets part of DROID's control cost. These two
  rows are shared-engine candidates, not DROID ones: after P4 the shared engine scores through one path.
  - **Scoring row, G1D 269 ms per simulated second.**
    - `collisions` 206: the per-step read of one contact sensor per arm body, filtered on every robot body
      and obstacle (`configure_collision_sensors`), through `reads.contacts` in `realm/wave.py`.
    - `score` 56: the packed object / hand / joint snapshot and the batched predicates.
    - `observe` 7.
    - DROID's 80 is its whole `snapshot`, which holds its scoring.
  - **"Isaac Lab around the tick" row, G1D 529 ms per simulated second.**
    - `scene.update` 436: 3.6 ms per 120 Hz tick against DROID's 0.9 ms per 240 Hz tick. Split per entity
      in P5c (below): the 7 filtered hand contact sensors cost more than the 22 per-arm-body ones.
    - Newton host launch and bookkeeping 66.
    - `scene.write_data_to_sim` 17.
    - `sim.step` around Newton 10.
- **Neither engine captures the whole decimation loop in one graph** (`_is_all_graphable` is false):
  each tick is one `sim.step` and one graph launch.

Counterfactual, measured for speed only: DROID at 120 Hz x 8 ticks with 4 substeps. This keeps the 480 Hz
solver and 240 Hz collision rates and halves the host ticks. It ran 182.8 env-steps/s, 1.08x faster, with
no PHYSICS_NAN, drops or moved distractors under the hold policy. Physics validity was not judged.

**The sweep's first-step forearm swing (P5c, 2026-11-18).** At the sweep probe's first command the shoulder
joints run at their 2.175 rad/s velocity limit and the uncommanded forearm joints swing in reaction, in every env and
on both engines (joint 3 by 2.5-5.4 deg, joint 7 by 7.6-10.5 deg). That reaction has two branches (about 2.6 or
4.4 deg on joint 3 for the same command); a small change such as joint7's armature can move an env from one to the
other, which is the 2.2-2.5 deg / 2.4 cm "rotate_mug transient" over steps 2-4 (gone by step 6). Main already
splits two envs with the same command across the branches; PhysX + Kit takes the low branch in both, bit-identically.

**The robot's support, reduced (P5c-D, 2026-11-18).** Newton splits the desk mesh into connected components and
decomposes each with CoACD; Newton's narrow phase pays every piece's hull against the robot and every object in the
env. The rule (`support` in the robot definition, `realm/sim/colliders/newton_coacd.py` `support_hulls`) builds the
pieces once, at spawn, for both engines:

- CoACD with the definition's settings and seed, single-threaded, in a child process. Threaded CoACD gave 145, 146
  and 147 pieces on four cold builds of the same desk. In-process single-threaded runs also differed between
  simulator processes. The child process is reproducible: 4 container and 3 simulator cold builds gave one hash.
- Each piece becomes the sub-hull of its own vertices within 0.5 mm (Euclidean; worst 0.4990 mm).
- A piece is cut in two while it is over a PhysX GPU convex limit (`GuCookingConvexMesh.cpp`): 64 vertices,
  64 polygons, or internal extent / internal radius >= 100. Above 100 the cook falls back to CPU collision ("oblong
  shape"); over 64 vertices or polygons, PhysX re-hulls the piece itself. REALM estimates the ratio
  (`hull_extent_ratio`) and splits at 50.
- The result ships as `realm/sim/colliders/derived/support_<key>.npz` (238 KB), keyed by the geometry and the
  rule. A build loads it in under 1 s. Without a matching file, the build decomposes once and fills the collider
  cache (`~/.cache/realm/colliders` by default: the host home under Apptainer, shared by every lane and cell;
  under `run_docker.sh` it is persisted under `$REALM_DATA_PATH/isaac-sim/cache/realm`, so Docker runs share it
  too).

Measured on the desk:

- 151 CoACD pieces, 35,775 hull vertices -> 323 pieces, 4,649 vertices.
- With the limits lifted, PhysX's first cook rejected 18 of the 151 pieces, all as oblong: planks 0.55-1.81 m
  long and 2.3-9.9 mm thick. Five other pieces had 72-116 faces. The estimate agrees with PhysX on all 151
  (rejected >= 105, accepted <= 97). With the rule, the cook reports 0 fallback pieces.
- Newton + OVRTX, 16 envs x 800 steps, hold: 210.6 -> 257.3 env-steps/s (1.22x). Reducing task objects instead gave
  1.00x and both together 1.27x (round 3), so only the support is reduced.
- PhysX + Kit: 160.0 -> 162.2 (round 4, unsplit pieces).

Corrections to round 4:

- Its "130,548 -> 2,589 vertices" counted every mesh point, not hull vertices.
- Its "0.4995 mm" was a face-plane distance, which under-reads beyond edges (0.544 mm Euclidean before the fix).
- Its "10 of 146 not GPU-compatible" came from a decomposition that cannot be reproduced.

**Impedance inside the graph (P5c option C): not worth doing on current data; ceiling 5 %.** After the GPU
Coriolis term (P5c-B) and the 120 Hz tick, the DROID loop is GPU-bound. Synchronised (16 envs, hold): physics
855, render 160 and snapshot 78 ms per simulated second, 1093 ms in all; the unsynchronised loop takes 1147 ms.
The host control (221 ms synchronised: state 74, Coriolis 39, effort 64) already runs while the GPU steps, so one
graph per control step could save at most about the 54 ms that do not overlap, 5 % (about 106 ms, 9 %, with B
alone at 240 Hz). Reopen only with new data, e.g. a cheaper physics tick that leaves the host on the critical
path.

**Shared engine: `scene.update` and the contact read, on one basis (P5c, 2026-11-18).** G1D on the P5 cell
(`DROID10/put_green_block_into_bowl`, 16 envs x 800 steps, hold policy, Newton + OVRTX, `e329e0f`), every entity's
`update` timed with a CUDA synchronisation before and after (`tmp/code-quality/p5c/g1d_probe.py`):

| part, synchronised | ms per 120 Hz tick | share |
|---|---|---|
| `scene.update`, whole | 4.42 | 100 % |
| 7 filtered hand contact sensors (`contact_main`, 6 Dex1 finger / base links), 0.25-0.28 ms each | 1.84 | 42 % |
| 22 per-arm-body collision sensors, 0.058 ms each | 1.28 | 29 % |
| 7 rigid objects | 0.42 | 10 % |
| 3 cameras / articulation | 0.18 / 0.14 | 4 % / 3 % |

The contact read in scoring (`collisions`) is 6.0 ms per control step synchronised (about 180 ms per simulated
second), `score` 1.9 ms. How this squares with T9 (`bd531bc`, 2026-11-16), which measured
`sensor_update_per_control_step` (every scene buffer updated once per control step instead of every tick) as no
gain on G1D (0.977x [0.92-1.03]) and P4b then retired:
- T9 timed the whole run unsynchronised; this split is synchronised per entity. Synchronised, each sensor's
  small kernels are charged in full; unsynchronised they run while the GPU steps the physics, and the loop
  is GPU-bound, so skipping 3 of 4 updates saved no wall time.
- Same policy (the hold, no contacts) and the same sensors (T9 deferred all of them; nothing here
  separates the hand sensors from the arm sensors in wall time).
- So the candidates (one any-contact sensor per arm, hand sensors updated only when scored, the contact
  read once per control step) are bounded by what they save unsynchronised, which T9 found to be within
  noise for the update part; each needs its own unsynchronised A/B before it is worth a change.

#### Scene build (first wave, synchronised)

Build: DROID 39.6 s, G1D 34.7 s (34.2 s on `put_fruit_on_plate`). One phase dominates on both engines,
and all build steps run in one `InteractiveScene` construction followed by `sim.reset()`:

| step | DROID s | G1D s |
|---|---|---|
| `InteractiveScene.__init__` | 29.4 | 25.6 |
| of which clone preparation (`ReplicateSession.__enter__`), almost all the OVRTX renderer start: settings bindings for the shader-cache redirect about 13.6 s, `create_renderer` about 6.6 s (cProfile) | 20.9 | 20.4 |
| of which spawning entities (REALM collider and mass rules, about 3.3 and 2.7 s under cProfile on DROID) | 4.9 | 1.4 |
| of which Newton replication into the builder (`ReplicateSession.__exit__`) | 3.6 | 3.7 |
| `sim.reset()`: `start_simulation` (model finalize about 3.1 s, sensor and camera initialisation) | 8.2 | 7.3 |
| `sim.reset()`: `initialize_solver` (MuJoCo-Warp model, collision pipeline) | 1.1 | 0.9 |
| everything else (scene cfg, catalogue, handles, simulation context) | 0.9 | 0.9 |

- **The first reset adds** 13.2 s on DROID (960 settle and warm-up ticks, 5.1 s of them physics; CUDA
  graph capture 0.6 s) and 7.8 s on G1D (60 ticks).
- **Kernel loading is small:** warp module loads take about 0.5 s of each build.
- **The OVRTX renderer start is about 20 s of every fresh build.** Against that, a `reuse_scene` rebind
  costs about 0.05 s plus a 3-4 ms renderer reset on Newton + OVRTX (P3), set against a 16-38 s build. A
  reused wave skips the renderer start along with the rest of the build ([Performance](../Performance.md)).

## From Architecture (`wiki/Architecture.md` at `4eaed9a`)

### Execution and ownership

```text
CLI / evaluate()
  → seeded planner → recorded plan
  → build or reset a compatible tiled scene
  → observe → refill action chunks → physics substeps → score
  → finalize report, trajectories and optional video
```

Each evaluation owns one seeded generator. Perturbations consume it at plan time, before scene
construction; repeats continue the stream. Never remove/reorder draws or re-sort candidates in
a refactor. Structural shared settings require serial waves; incompatible cells fail explicitly.
Plan compilation establishes dependencies, not physical solvability.

DROID layout legality is one ordered, draw-free pipeline, `environments/layout_rules.py` `LAYOUT_RULES`,
applied by `legalize(spec, "authored")` in `build_env_spec` and `legalize(spec, "perturbed", robot_boxes)`
after each perturbation in `build_plan`: support edge (authored) → rest poses (perturbed) → solids apart →
light bodies apart → robot clearance (perturbed). Every rule moves through
`environments/legalize.move_to_nearest_free(spec, obj, why)`; a swap keeps its support with
`replace_on_support`. The order is part of every plan (plan golden; `tests/test_layout_rules.py` pins it).

DROID builds `ScenePlan`/`EnvSpec` objects and exposes each tiled slot through `EnvView`.
The shared engine builds a task, optional object pool and per-episode pose/camera/light changes.
Both retain completed-slot metrics independently and replay planning when resuming; interrupted
physics and remote policy state restart. Mutable progression dictionaries must never cross slots.

The default scene/context lifecycle is the correctness baseline. Reuse, deferred updates, batched
cameras/scoring and policy batching are separately journaled opt-ins. Cache invalidation at
physics/reset/pose writes and ownership of transferred arrays are part of their contracts.
See [Performance](../Performance.md) for implementation details and required A/B gates.

### Policy adapters

`policy_conventions.py` defines wire units and gripper direction; it does not declare adapter
availability. DROID's `inference/client.py::ADAPTERS` and shared `inference/policy.py::make_policy`
select active adapters. Chunk queues, query fan-out and connection ownership for both engines live in `inference/chunks.py`.
Debug needs no server; openpi/DreamZero and shared policy contracts are described in
[Evaluating policies](../Running-Evaluations.md), [Bimanual](../Shared-Robots.md) and [YAM](../YAM.md).

Unregistered GR00T/MolmoAct prototypes and their unused ZMQ transport were removed from the active
tree; checkpoint `71657c7` retains them. Restoring an integration requires a reviewed wire/action
contract and real checkpoint tests, not simply registering the old prototype.

### Physics and controllers

Every embodiment defaults to Isaac Sim PhysX with the Kit RTX renderer (`sim/presets.py`
`DEFAULT_PRESET`, the one place the default is named; the shared engine's `backend.DEFAULT` derives from
it); `--sim_preset newton` selects Newton MuJoCo-Warp with the kitless OVRTX renderer, and `smoke` a Warp
rasterizer. On PhysX the DROID engine spawns registry stand-ins as the SimReady packages they wrap,
colliders as shipped (`assets/shipped.py`, applied where a scene is built; plans are engine-independent);
Newton spawns the registry wrappers. DROID's `sim/presets.py` timing
preserves the 15 Hz control period. Shared profiles keep their declared control/physics rates on either
engine (`sim/bimanual/backend.py`); PBD liquid stays PhysX-only (the shipped pour tasks use rigid foam balls). Neither engine starts one process per slot.

Both builders finish every spawned object through one wrapper, `sim/spawn_normalize.py` `finish_spawn`
(source materials, `sim/colliders/` rules, SimReady variants and zero-range joints on the shared engine,
then the spawn normaliser). Both importers read the stage through OpenUSD's `UsdPhysics` parser; where
they still diverge the normaliser authors PhysX's reading explicitly, in memory:

- a disabled rigid body (`rigidBodyEnabled = false`, static on PhysX, free on Newton) also gets
  `kinematicEnabled = true`;
- on Newton, a collider whose body-relative transform holds shear or a reflection (a per-axis spawn scale
  over a rotated part) has the map baked into its points, a primitive one first becoming the convex mesh of
  its surface. PhysX reads the same lossy descriptor; baking there too would be a PhysX result change.

Constructs both importers read alike (nested bodies, colliders without a body, MassAPI precedence,
physics-purpose materials, joint frames, a sphere under non-uniform scale) are left as authored.
Engine-specific values stay per engine; logic lives once.

Colliders and mass: one implementation for both engines and both builders. `realm.sim.colliders` is a
package whose `__init__` re-exports the submodules, so `from realm.sim.colliders import ...` works.

| Module | Holds | Extension point |
|---|---|---|
| `sim/colliders/geometry.py` | pure numpy/scipy mesh measurements: `concavity_depth`, `mesh_metrics`, `hull_mesh`, `solid_properties` | new metric the ladder reads |
| `sim/colliders/ladder.py` | pure decisions: `LADDER` (ordered rule rows over a `ColliderCase`), `choose_collider`, `effective_depth`; the `REALM_COLLIDER_*` / Newton depth switches, read at call time | new rung or engine exception: a `LADDER` row (bump `COLLIDER_RULES_VERSION`) |
| `sim/colliders/newton_coacd.py` | Newton's CoACD wrapper (`newton_decomposition_filter`), `merge_pieces` with CoACD injected, disk cache | piece cap / thickness rule |
| `sim/colliders/author.py` | USD side: `plan_colliders`, `auto_colliders`, `apply_collider_rules` (the spawn entry point), log lines | — |
| `sim/mass.py` | the mass rule's stage side: `body_mass_facts` -> pure `summarise_body`, `mass_shares`, `apply_mass_rule`, inertia fixes | — |
| `assets/mass_rule.py` + `config/objects/mass_classes.yaml` | the host decision (classes, densities, `decide_body`); hint phrases (overrides, nouns) in YAML | new noun: the YAML (coverage test in `tests/test_mass_rule.py`) |

Object spawn, engine configuration and Newton setup:

| Module | Holds |
|---|---|
| `sim/objects.py` | `object_cfg`: a planned DROID `ObjectSpec` -> Isaac Lab cfg, for the DROID scene builder and the shared engine's twin objects (`sim/bimanual/twins.py`); the pxr readers of the referenced asset |
| `sim/frames.py` | numpy plan-centre / prim-origin / view-body conversions (scene builder, `environments/object_snapshot.py`, shared twins) |
| `sim/presets.py` | preset names and the one resolver for both engines (`resolve_preset` for DROID, `resolve_shared` behind the shared engine's `backend.resolve`); builds `PhysicsCfg` / `SimulationCfg`; re-exports `newton_cfg` and `render_cfg` |
| `sim/newton_cfg.py` | Newton + MuJoCo-Warp fields: capacities, substeps (one count for both engines), contact refresh, detection gap, `tune_newton_contacts`, `set_newton_contact_gap` |
| `sim/render_cfg.py` | camera renderers: Kit RTX render modes, the OVRTX render-product hook and ambient term |
| `config/engine.py` | frozen `EngineSettings`: every `REALM_NEWTON_*`, `REALM_GRIPPER_*`, `REALM_MJWARP_*`, `REALM_PHYSX_*`, `REALM_OVRTX_SETTINGS`, `REALM_SHIPPED_ASSETS` knob; `NEWTON_SUBSTEPS` (4, both engines), `DEPTH_CAP` |
| `sim/newton_setup.py` | around `sim.reset()` on Newton, for both builders: `before_reset(pad_links)`, `after_reset(tuning)` (equality rows, geom contacts, a mounted gripper's pads, contact gap); values from the pure `droid_tuning(env)` / `shared_tuning(knobs, gripper, env)` |
| `sim/newton_math.py` | NumPy references of the Newton patches (depth cap, face-axis depth, box seeds, support plane, velocity-limit targets and coverage, monitor verdict); the Warp kernels in `sim/newton_*.py` are ports tests compare against them |
| `sim/launcher.py` | DROID launch; `install_newton_patches`; prints the engine-settings record |
| `sim/articulation.py` | joint/drive authoring shared by both engines, e.g. `author_jaw_mimic` |
| `sim/step_rules.py` | the shared engine's step and reset rules on plain values: substep plan, slew rate, start rows, reset predicates |

`EngineSettings` defaults are the benchmark values; functions take it as an argument and read the
environment only when none is passed. `sim/launcher.launch` prints its record (`engine settings:
defaults`, or the non-default fields plus any other set engine variable, such as the `REALM_COLLIDER_*`
knobs `sim/colliders/ladder.py` reads itself).

DROID arm implicit KP/KD stay zero. `robots/droid_control.py` applies the original joint/task
impedance law every 120 Hz physics tick (both engines), with reference-model Coriolis in joint mode (computed on the
simulator's device, `TorchCoriolis`, pinned against the MuJoCo reference `tests/droid_dynamics_reference.py`). Absolute/delta
EE commands use `robots/ee_control.py` and the original native DM mapper through `ik_worker.py`.
Its `/opt/realm-control-venv` has an isolated MuJoCo pin; MuJoCo supplies reference kinematics/
dynamics, while episode physics stays in Isaac. Gain and limit constants live in the controller.

Shared robot plugins provide joint names, actuator settings, finger limits, torso transforms,
cameras and assets; `JointLayout` owns canonical-to-joint mapping. G1 rigs are fixed-base and their
parameters are not sys-ID validated. See [Bimanual](../Shared-Robots.md) for robot identity and provenance.

Shared-engine overrides are `BIMAN_<FIELD>` knobs, typed in `config/bimanual.py` as four frozen groups:
`PlanKnobs` (`asset_swap`, `artic_scale`, `object_scale`, `block_size`: applied by
`environments/task_specs.py` `prepare_spec`), `RobotKnobs` (fingers, arm dynamics, contacts, scene
physics, the expert's drive), `RenderKnobs` and `DebugKnobs`. `BimanualKnobs` is all four, flat; a robot carries one snapshot and every plan records it
as `configuration`, which the runtime adopts. The bimanual object registry and the stand-in shapes of
unregistered objects (`config/objects/stand_in_shapes.yaml`) load in `assets/bimanual_registry.py`.

### Artifacts and compatibility

Both engines write `reports/*.csv` and summaries, `plans/*.jsonl`, and per-task Parquet files under
`qpos/`, `actions/`, and optional `videos/`. `realm_logging.py` owns writing, `metrics.py` defines
the result schema, `stats.py` aggregates/compares, and `artifacts.py` validates complete cells.
`run_state.py` enforces resume identity and a committed contiguous prefix. Layout is a public
contract for the result viewer and downstream tools; see [Results and artifacts](../Logging.md).

Default Parquet writes replace completed files atomically. Opt-in row groups publish on close;
they are not a crash-recovery journal. Streaming video uses bounded owned buffers and backpressure.
Numeric trajectory conversion preserves legacy schema/metadata without boxing every sample.

### Verification boundary

`uv run make check` runs Ruff and strict host tests, including the G0 goldens (plan hashes per
robot, the collider/mass snapshot's host half, `install_newton_patches` and `finish_spawn` step
order); a restructuring must keep them green without regenerating them. Register tests in `tests/run_suite.py` and
never run `pytest tests/`: script drivers can launch simulators. Most planning/math/configuration
modules are host-importable on Python 3.9; simulator bindings and transports defer to their runtime.

Changed simulator calls must cite Isaac Lab 3.0.0 file:line and carry `VERIFY-IN-CONTAINER` until
exercised. Native Linux control, physics, rendering, contacts, trained policies and performance
still require their [verification gates](../Verification-Protocol.md). Source/test fingerprints
invalidate stale reports after a refactor. Current software coverage is not original REALM parity,
physical calibration or an end-to-end generalization result.
