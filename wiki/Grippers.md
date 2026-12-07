# Swappable grippers: Specialist and YUBI

Two robot grippers mount on every shared-engine arm in place of its stock gripper: the actuated **Specialist** (Feetech STS3215
servo, Insta360 X3 camera) and the **YUBI** Dynamixel gripper (XM430-W350-R servo, ELP fisheye camera). Only the
robot grippers are modelled, not the handheld data-collection devices. Geometry and masses come from the makers'
descriptions; drive parameters are datasheet and source values, none identified on hardware. The grippers run on
PhysX + Kit only ([parked on Newton](#newton)). What is validated on GPU is in [Status](Status.md).

```sh
python -u examples/02_evaluate.py --viz none --robot G1D_yubi --task G1/put_fruit_on_plate \
  --model_type debug --model_name debug --port 0 --max_steps 3 --repeats 1 --no_record
python -u tests/test_gripper_smoke.py --robot YAM_crank_bimanual_specialist --viz none --frames /logs/grippers
```

## Profiles

| `--robot` | Arm | Engine | Action | Physics (PhysX) |
|---|---|---|---|---|
| `YAM_specialist`, `YAM_yubi` | single YAMLab arm, `high_pd` gains | shared | 6 joints + opening | 480 Hz |
| `YAM_crank_bimanual_specialist`, `YAM_crank_bimanual_yubi` | `YAM_crank_bimanual_aligned_pd_control` with the gripper swapped (ABC's crank arm and cell) | shared | 14 values, left first | 480 Hz |
| `G1D_specialist`, `G1D_yubi` | stationary G1-D | shared | 16 values | 480 Hz |
| `G1_specialist`, `G1_yubi` (parked) | G1 arms on the G1-D base | shared | 16 values | 480 Hz |

- Arms, controllers, start poses, torso mounts and head cameras are those of the stock profile; the stock profiles,
  their plans and assets are unchanged.
- The opening is continuous (1 = open). DROID carries no swappable gripper: `DROID_specialist` and `DROID_yubi`,
  built on the 1.x in-repo `droid.usd`, were removed with it on 2026-11-29.
- UnifoLM and LBM are Dex1-specific and refuse the G1 gripper profiles. The YAM policy contracts
  and openpi accept them, but no policy has been trained for these embodiments.

## Assets

| File | Contents |
|---|---|
| `custom_assets/bimanual/assets/robots/grippers/{specialist,yubi}.usd` | one gripper each in frame D: `base`, `left_finger`, `right_finger`, two hinges, masses, colliders, materials |
| `<arm>_<gripper>.usda` beside each arm USD | a layer that references the arm, deactivates its stock gripper and attaches the module |
| `realm/robots/grippers/measured.json` | masses, hinges, grasp point, camera pose, module hashes |
| `realm/config/robots/grippers/grippers.yaml` | drive parameters with their sources, servo variants, cameras, mounts, flanges |

Frame D has its origin at the mount face centre, +z along the approach direction and +y along the opening axis; the
left finger is at +y and a positive angle opens it, the right finger mirrors it. In a layer the bodies are
`<prefix>grip_base` and `<prefix>grip_{left,right}_finger`, the joints `<prefix>grip_{left,right}_finger_joint` and
`<prefix>grip_mount_joint`; the arm's tool frame (`eef_link`) moves to the gripper's grasp point. The modules sit in
the shared asset tree so that `scripts/prepare_assets.sh` stages them with the G1 layers.

Rebuild everything from the pinned sources (host, no GPU):

```sh
uv run --no-project --python 3.12 --with usd-core --with mujoco==3.3.7 --with trimesh --with coacd \
    --with rtree --with networkx --with shapely --with mapbox-earcut --with moms-apriltag --with scipy --with pyyaml --with numpy \
    python tooling/assets/build_gripper_usds.py --sources DIR --cache tmp/coacd_cache
uv run --with usd-core python -m tooling.robots.inspect_yam        # YAM planning snapshot
scripts/prepare_assets.sh --data-path "$REALM_DATA_PATH"  # restage the shared tree
```

`DIR` holds `spec/specialist_description` at `56985a8` and `yubi/yubi-hw` at `dd8bd13` with the gripper STEP
assembly converted to GLB (`cascadio`, 0.06 mm). Hashes are in `measured.json`, source commits in `PROVENANCE`,
licences in `MANIFEST.csv` (MIT and CERN-OHL-W-2.0). Only MuJoCo is pinned: a rebuild with newer trimesh or usd-core
writes the same geometry and masses with faces reordered.

## What is modelled

| | Specialist | YUBI |
|---|---|---|
| Source | `specialist_description` `robots/specialist_actuated` (MJCF, STL) | `yubi-hw` `YUBI Gripper Assy_Dynamixel_ver2` (STEP) with its UR5e flange stack |
| Visual meshes | the description's meshes, every triangle | the CAD tessellation at 0.06 mm, every triangle |
| Mass | 0.475 kg: base 0.413 (with the 180 g X3), fingers 0.029 / 0.034, from the MJCF | 0.529 kg: base 0.338, fingers 0.094 / 0.097, from the BoM materials and print settings |
| Colliders | the description's own: 3 boxes on the base, 3 boxes and 14 CoACD hulls per finger | a convex hull per CAD part on the base; CoACD pieces per jaw part; gears without colliders |
| Finger travel | SDK closed stop -0.262 rad, pads meet -0.152 rad, open 0.698 rad | pads meet 0 rad, open 0.785 rad (AIRoA's range), limit 0.94 rad |
| Servo (default) | kp 116 N m/rad, kv 1.27 + back-EMF 0.62 N m s/rad, 1.96 N m (stall 2.94), 4.72 rad/s, armature 0.023 | current-based position control as YUBI-Real2Sim emulates it: kp 120 N m/rad, kd 6 N m s/rad (5.15 + back-EMF 0.85), torque capped at 0.713 N m (1.783 N m/A x 400 mA; stall 4.1), 4.82 rad/s, armature 0.015 (guess) |
| Servo variants (`REALM_GRIPPER_SERVO`) | none | `openarm`: the former default, AIRoA's openarm-pipeline driver (kp 11.8, 2.67 N m); `omakase_v5`: OmakaseAI's faster unit (kp 40, 10 rad/s) |
| Pads | grip tape, friction 1.0, combine `max` (body friction 1.0) | Hyper V rubber, friction 4.0, combine `max` (body friction 0.5); compliant contact 3000 N/m |
| Pad torsion | condim 4 on every tip hull of the source MJCF, coefficient 0.01 m | condim 4 on the finger hulls of `yubi-real2sim`, coefficient 0.05 m |
| Look | black prints, fluorescent yellow tips, black tape, bright screws, AprilTag stickers | black prints, red jaws lined with black rubber up to the tip face, black flaps, aluminium flange, black screws |

- **Colliders.** Every collider is closed and convex and every body's centre of mass lies inside its colliders
  (`tooling/grippers/model_audit.py`). Convex hulls keep at most 64 vertices (MuJoCo-Warp's hull size); a
  larger hull is rebuilt from its own extreme points within 0.25 mm. The gripper materials are not named `pad`, so
  the shared engine's Dex1 pad-friction rewrite leaves them alone.
- **AprilTags.** The Specialist carries its three tags (tagStandard41h12, 18 mm on a 20 mm sticker) at the
  description's tag frames: 2000-2002 on a left-hand gripper, 2003-2005 on a right-hand or single one.
- **Jaw drive.** One servo drives two mirrored jaws. Both jaw joints are driven with half the servo each, and a mimic
  couples them as the gear train does (a PhysX mimic joint; on Newton a MuJoCo joint equality). Without the coupling
  a saturated pair swings while carrying; with one jaw driven the arm drifts (`REALM_GRIPPER_PHYSX`, [Knobs](#knobs)).
  The jaws collide with each other, so a closed command ends with the pads pressed together. DROID keeps its own
  mimic on PhysX. Every other pair inside a gripper and its arm is filtered as for the stock profile.
- **Physics rate.** On the shared engine a robot carrying either gripper steps PhysX at 480 Hz (`physx_hz`;
  `REALM_GRIPPER_PHYSX_HZ` overrides): at the rigs' 120 Hz a closing jaw meets a held object a step late and recoils.
  The makers' own simulator runs at 1200 Hz.
- **YUBI grip.** The defaults (servo, pad friction 4 and compliant pads, since 2026-11-18) are tuned so that a
  UMI-trained policy, which closes the jaws to about the contact angle, holds what it grasps. Which goal current the
  real driver runs (400 or 1500 mA) and the real pad stiffness are open.

The measurements behind these choices (model audit, jaw coupling, rate study, the makers' contact parameters, the
YUBI grasp replays) are in the
[archive](archive/Robot-Docs-2026-11-19.md#from-swappable-grippers-wikigrippersmd-at-4eaed9a).

## Validation

PhysX, 480 Hz, both jaws driven and coupled:

| Check | Specialist | YUBI |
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

The Specialist carries its three AprilTags (tagStandard41h12, an 18 mm tag on a 20 mm sticker) at
the description's tag frames, oriented as on the makers' units: 2000 base, 2001 left finger and
2002 right finger on a left-hand gripper, 2003 to 2005 on a right-hand one. The module holds both
sets; a left arm shows the first, a right arm and a single arm the second.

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

## PhysX validation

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

## YUBI grip (tuned against UMI policy grasps)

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

## YUBI-Real2Sim policies on YUBI

`--policy yubi_real2sim` (`realm/inference/yubi_real2sim_client.py`) runs AIRoA's public pi0.5 checkpoints
(huggingface.co/airoa-org/yubi-real2sim-policies: `pi05_cup`, `pi05_box_bs`, `pi05_box_ct`) on any bimanual robot
with YUBI grippers: `YAM_crank_bimanual_yubi` (ABC's YAM), `G1D_yubi` and `G1_yubi`. Server: `tooling/bimanual/yubi_real2sim/serve_policy.py` (openpi e6b0441 with YUBI-Real2Sim's
configs). The policies are UMI policies: both hand cameras and the right hand root's pose in the left's in,
per-hand pose deltas and jaw angles out (10 Hz, 32 rows, 16 run), run on any arm through IK; before the first
query both hands move to the task's start (`umi_start`: grip07 for the cup, duo_init_high for the box; at
`umi_start_x` ahead of the torso per arm family). Tasks `YUBI_REAL2SIM/cup_on_plate` and six
`pack_<object>_<hand>` (`bimanual: true`; per arm family `per_embodiment`, `realm.environments.task_specs.
for_embodiment`). Objects: `scripts/build_yubi_real2sim_assets.py` from YUBI-Real2Sim's MJCF (not tracked,
~150 MB; the yubi-real2sim checkout with `airoa-org/yubi-real2sim-assets`). Client knobs (`ClientSettings`):
`REALM_YUBI_CONTRAST`, `REALM_YUBI_IK_STEP`, `REALM_YUBI_IK_POSITION_FIRST`, `REALM_YUBI_READY_X`,
`REALM_YUBI_DUMP`, `REALM_YUBI_TRACE`.

Scored as YUBI-Real2Sim scores them (task type `yubi_eval`, stage `YUBI_EVAL`, `realm.environments.ladder`):
- cup (`robosuite_env/tasks/success/cup_on_plate.py` `resting_on_plate`, the Flat release's
  `cup_above_plate_test: lowest`): the cup touching the plate (its contact sensor on the plate), its middle over
  the plate disc (90.27 mm + 3 mm), its lowest point not below the plate floor; any orientation, no release.
- box (`box_pack.py`, into the box): the object's origin in YUBI-Real2Sim's own box cavity (`_derive_box_cavity`,
  5 mm inside its walls) with no robot link touching it, latched. Its box-left-the-table failure is not checked.
The plate disc and the cavity are measured with YUBI-Real2Sim's code by the asset builder (`PLATE_DISC`,
`BOX_CAVITY`). Differences that remain: YUBI-Real2Sim's headline is the last frame of a fixed-length rollout
(the Flat cup: frame 299 of 300 at 10 Hz) and REALM latches the first success and stops; its grasp is a weld
(`grasp_mode: rule`), REALM's the tuned friction grasp above; its policy images composite a 3DGS room.

## Newton
<a id="newton-parked-2026-11-13"></a>

**Parked (maintainer, 2026-11-14): grippers run on PhysX + Kit only.** Both env constructors refuse a
gripper robot on Newton (`availability.require_gripper_engine`, `NotImplementedError`). The Newton-only
code paths stay for when it is reopened:

| Newton-only path | What it does |
|---|---|
| DC-motor jaws (`Gripper.motor`, Isaac Lab `DCMotorCfg`) | per jaw half the servo, torque-speed line from the stall torque to zero at the no-load speed, capped at the firmware current limit; `REALM_GRIPPER_MOTOR=implicit` restores the implicit drive |
| Jaw mimic as a joint equality (`Gripper.configure`) | the PhysX mimic authored on Newton too, stiffened by `newton_eq_solref`; `REALM_GRIPPER_MIMIC=0` drops it |
| Pad contacts (`sim/newton_setup.py`, after reset) | per-gripper `pad_solref`; `REALM_GRIPPER_PAD_SOLREF` / `REALM_GRIPPER_PAD_FRICTION` override the condim-4 pad geoms |
| Substeps | a robot carrying a gripper runs MuJoCo-Warp at the gripper's `newton_substeps` (8) |

Open when it was parked: held objects lost pad contact while the arm accelerated (fixed for the
`GRASP_BENCH` shakes by 8 substeps) and Newton gripper runs were unstable. Measurements and the A/B
history: [archive](archive/Grippers-2026.md#newton).

## AIRoA-0 on YUBI (work in progress)

`--policy airoa0` of `tooling/bimanual/eval_policy.py` (`realm/inference/airoa0_client.py`) runs
AIRoA-0's post-trained checkpoints on `YAM_crank_bimanual_yubi` through AIRoA's own policy server (openarm-pipeline
`policy/airoa0_inference`, HTTP `POST /infer`). The client sends both wrist frames and the right tip's pose in
the left tip's frame with the two finger openings, puts each 20 Hz row of relative tip targets on the measured
tips, solves the arm joints by IK and resamples to 30 Hz; before the first query it moves both arms to AIRoA's
ready pose. `tooling/bimanual/airoa0/tasks/orange_pyramid.yaml` scores the four-orange pyramid. No run has
succeeded yet (0/8 on Newton, 0/16 on PhysX); post-training on simulated demonstrations is paused until AIRoA
releases its datasets. Tools: `tooling/bimanual/airoa0/{expert,dataset,openloop}.py`. Run log and the public
YUBI datasets checked: [archive](archive/Grippers-2026.md#airoa-0-on-yubi-work-in-progress).

## Specialist tasks

`SPECIALIST/pick_place` and `SPECIALIST/sort_lego` are the makers' two tasks (specialist-ai/specialist_sim
9a6a4d4, `tasks/pick_place.py`, `tasks/sort_lego`), scored with REALM's protocol: REALM's stages,
holds, perturbations and time limit, not specialist_sim's evaluation. The makers' policy interface
(10 Hz steps executing 5 actions of a 50 Hz chunk; each hand as its base tag's pose and the opening)
waits for their example data and policy.

| Task | Theirs | Here |
|---|---|---|
| Free stroke to 95 % (`stroke`) | 0.198 s at 4.72 rad/s, no overshoot | 0.225 s at 4.82 rad/s, no overshoot (`omakase_v5`: 0.13 s) |
| `GRASP_BENCH` lift, 2 s hold and shake (cubes 30 / 45 / 55 mm, cylinder 40 mm, soda can, sphere 40 mm) | 6 / 6 | 6 / 6 |
| Gripper smoke on the YAM, G1D and G1 profiles | pass | pass |
| AIRoA pi0.5 cup grasps replayed (lift, carry, hold, shake), G1-D / ABC YAM | | 28 / 28, 9 / 10 |
| The same policy closed loop, cup on plate: ABC YAM / G1-D / G1 | | 8 / 10, 8 / 10, 5 / 10 |

Per-object slip, forces and rate comparisons: [archive](archive/Robot-Docs-2026-11-19.md#physx-validation) and
[YUBI grip](archive/Robot-Docs-2026-11-19.md#yubi-grip-tuned-against-umi-policy-grasps). Before using a profile for
results, inspect the saved wrist and head frames, run a grip test against the datasheet force, and check the start
pose of each task for contact with the table.

## Mounts

| Arm | Flange link | Mount |
|---|---|---|
| YAM | `link_6` | replaces the whole stock gripper (housing, fingers, D405 and bracket); a 12 mm, 50 g cylinder stands in for the flange part |
| G1, G1-D | `<side>_wrist_yaw_link` | at the Dex1 base joint, 41.5 mm along the wrist; YUBI on yubi-hw's `UNITREE_G1_FLANGE` |

YUBI's arm flanges (`grippers.yaml` `yubi.flanges`) replace the stock UR5e flange with yubi-hw's parts for that arm,
placed by their holes; fingers, camera and frame D are unchanged, so `measured.json` keeps one set of hinges, grasp
point and camera, with each module's hash and masses under `flanges`. The Specialist adapters are plain cylinders (its
makers publish none). DROID's mount and the `yubi_droid.usd` flange module went with the DROID gripper variants
(2026-11-29).

| Arm | Parts (printed PLA) | Arm face below the bracket | Arm axis from the grasp point | Module |
|---|---|---|---|---|
| G1, G1-D | `UNITREE_G1_FLANGE` | 8.0 mm (UR5e 16.5) | 1.7 mm (UR5e spigot 17 mm) | `yubi_g1.usd` |
| YAM | none in yubi-hw: the UR5e stack on a 12 mm stand-in cylinder | 16.5 mm | 17 mm | `yubi.usd` |

## Cameras

Each gripper carries its own camera, traced through an f-theta fisheye projection (Isaac Lab `FisheyeCameraCfg`, the
angle from the axis as a polynomial of the pixel radius), which OVRTX and RTX follow beyond 180 degrees.

| | Specialist: Insta360 X3 | YUBI: ELP-USBFHD01M-L180 |
|---|---|---|
| Device | 114 x 46 x 33.1 mm, 180 g, f/1.9, 1/2" sensors; the rear lens streams 720 x 720 at 30 Hz, an exact 4x downscale of its 2880 px image circle (`insta360_driver`) | OV2710 1/2.7", 1920 x 1080, 3.0 um pixels; M12 lens f = 1.67 mm; 38 x 38 mm board, about 30 g |
| Pose | the lens seat of `specialist_sim` (`camera/lens.py`), moved 4 mm along its axis to the outside of the lens dome | the module in Toyota's CAD (board normal as optical axis, tilted 10 degrees to the jaws), 10 mm behind the lens front as in `yubi-real2sim`; 2 mm and under a degree from that project's registered wrist camera |
| Lens | `specialist_sim`'s calibrated MEI lens (xi 1.948): about 208 degrees across the inscribed disc | `yubi-real2sim`'s `elp-mean-wrist-rgb`: the mean OpenCV-fisheye board calibration of 9 ELP wrist units (f 270.47 px, centre 320.5, 242.5, k1..k4), valid to 100 degrees off the axis |
| Frame | 720 x 720, black outside the disc, as the policy reads it (`reduce_frame`) | 640 x 480, the calibration's own size; the corners lie outside the lens and are black |
| Stream (`stream`) | 29.97 Hz, 0.12 s from shutter to host: a delivered frame is 0.120-0.153 s old (0.137 s on average) | 30 Hz, 0.10 s latency (the lag of real YUBI wrist video): 0.117 s old on average |
| Mass in the model | 180 g (published; the description's CAD has 138 g, its inertia is scaled) | 30 g, in the BoM mass model |

- **Image circle.** Pixels outside the lens's image circle are black in RGB and depth on both renderers
  (`realm.sim.camera_rules.fisheye_outside`).
- **Photometry.** YUBI's frames get the measured lens falloff and an auto-exposure gain to the real mean level
  (`realm.sim.camera_rules.FisheyePhotometry`, `photometry` in `grippers.yaml`).
- **Camera clock.** `realm/sim/camera_stream.py` (`Stream`) runs each camera on its own free-running clock, with a
  per-episode phase drawn from the run id (no plan RNG is consumed). An observation holds the newest frame whose
  shutter fell at least the latency before it; depth and masks lag with the colour frame. `env.streams[key].age` is
  the age of what was delivered.
- **Not modelled:** the X3's rolling shutter, sharpening and H.264 compression; the ELP's unit-to-unit spread; host
  decode and command-side latency. Calibrate both cameras on the real devices before comparing images with recordings.

A Specialist policy reads two images per hand, derived from the 720 x 720 wrist frame by
`realm.robots.grippers.Gripper`; no policy client consumes them yet:

| View | Function | Definition |
|---|---|---|
| wide | `wide_view(frames)` | `specialist_camera.image.to_image`: block-averaged to 360 x 360 (rounded half up) and zero outside the disc of radius 0.5 widths |
| zoom | `zoom_view(frames)` | a 360 x 360 pinhole along the lens axis, 82.5 degrees across, sampled bilinearly; fitted to the finger tags in the makers' recordings (no repository defines it) |

The comparison with 187 real YUBI episodes (jaw silhouettes, photometry, timing, jaw speed) is in the
[archive](archive/Robot-Docs-2026-11-19.md#wrist-cameras-against-the-real-dataset).

## Specialist tasks

`SPECIALIST/pick_place` and `SPECIALIST/sort_lego` are the makers' two tasks (specialist-ai/specialist_sim `9a6a4d4`),
scored with REALM's stages, holds, perturbations and time limit rather than specialist_sim's evaluation. The makers'
policy interface (10 Hz steps executing 5 actions of a 50 Hz chunk) waits for their example data and policy.

| Task | Theirs | Here |
|---|---|---|
| pick_place | a 30 mm, 12 g cube onto a 26 mm tape square; won when its middle rests within 23 mm of the tape's, released, for 0.5 s; lost if it falls off the desk | `place_on_mark` (REACH, GRASP, LIFT_SLIGHT, ON_TARGET) with `target_margin` 0.010 and ON_TARGET held 15 steps; the tape a flat 0.8 mm solid; no fall-off failure |
| sort_lego | a TILLGANG tray and a red and a blue AkroBin 30210 at the desk's far edge; 1 to 8 of twelve 2 x 4 bricks in the tray, the rest parked in their bins; success: every started brick in its colour's bin; a missorted brick ends it | `put_all`, place_check inside, two bricks of each colour in the tray and four parked per bin; the bins open boxes (no front ramp or label lip); the layout shifted so the tray is 0.22 m in front of the torso; no failure ends it |

REALM's object material applies, not the makers' frictions; primitives take the makers' masses. Known limit:
`tooling/grippers/demo.py` does not grasp a brick in `sort_lego` yet (it solves `pick_place`).

## Newton
<a id="newton-parked-2026-11-13"></a>

**Unparked (2026-11-22): grippers run on both engines, no flag.** On Newton every robot steps at DROID's 120 Hz x 4
substeps, each hand's pads take their row of `realm/config/robots/grippers/pad_materials.yaml`, and MuJoCo-Warp 3.12's
elliptic cone Hessian carries mujoco_warp#1660 (a light many-hull object at rest no longer NaNs the world: YUBI cup
0 of 20 against 5 of 20). The Newton-only code paths:

| Newton-only path | What it does |
|---|---|
| DC-motor jaws (`Gripper.motor`, Isaac Lab `DCMotorCfg`) | per jaw half the servo, torque-speed line from the stall torque to zero at the no-load speed, capped at the firmware current limit; `REALM_GRIPPER_MOTOR=implicit` restores the implicit drive |
| Jaw mimic as a joint equality (`Gripper.configure`) | the PhysX mimic authored on Newton too, stiffened by `newton_eq_solref`; `REALM_GRIPPER_MIMIC=0` drops it |
| Pad contacts (`sim/newton_setup.py`, after reset) | per-gripper `pad_solref`; `REALM_GRIPPER_PAD_SOLREF` / `REALM_GRIPPER_PAD_FRICTION` override the condim-4 pad geoms |
| Substeps | a robot carrying a gripper runs MuJoCo-Warp at the gripper's `newton_substeps` (8) |

Open when it was parked: held objects lost pad contact while the arm accelerated, and Newton gripper runs were
unstable. Measurements and the A/B history: [archive](archive/Grippers-2026.md#newton).

## AIRoA-0 on YUBI (work in progress)

`--policy airoa0` of `tooling/campaign/eval_policy.py` (`realm/inference/airoa0_client.py`) runs AIRoA-0's
post-trained checkpoints on `YAM_crank_bimanual_yubi` through AIRoA's own policy server (openarm-pipeline
`policy/airoa0_inference`, HTTP `POST /infer`). The client sends both wrist frames and the tip poses, turns each
20 Hz row of relative tip targets into arm joints by IK, resamples to 30 Hz, and first moves both arms to AIRoA's ready
pose. `tooling/policies/airoa0/tasks/orange_pyramid.yaml` scores a four-orange pyramid. No run has succeeded yet;
post-training on simulated demonstrations waits for AIRoA's datasets. Run log:
[archive](archive/Robot-Docs-2026-11-19.md#airoa-0-on-yubi-work-in-progress).

## Knobs

Environment variables; each default is the validated behaviour.

| Variable | Default | Effect |
|---|---|---|
| `REALM_GRIPPER_SERVO` | unset: `servo` | a gripper's `servo_variants` entry laid over its servo (YUBI: `openarm`, the former default; `omakase_v5`, OmakaseAI's faster unit) |
| `REALM_GRIPPER_PHYSX` | `split` | `free`: both jaws driven without the mimic (a saturated pair swings); `mimic`: the right jaw carries the servo and the left follows (the arm drifts) |
| `REALM_GRIPPER_PHYSX_HZ` | `480` | PhysX rate of a shared-engine robot carrying a gripper (`120`: the rigs' own; the jaws recoil on contact) |
| `REALM_GRIPPER_MOTOR` | `dc` | Newton: `implicit` restores the implicit jaw drive |
| `REALM_GRIPPER_MIMIC` | `1` | Newton: `0` drops the jaw equality (mirrored drives only) |
| `REALM_GRIPPER_PAD_SOLREF`, `REALM_GRIPPER_PAD_MARGIN` | the gripper's own (unset) | Newton: the pad contacts' solref [s] and contact margin [m] (A/B) |
| `REALM_GRIPPER_PAD_FRICTION`, `REALM_GRIPPER_FRICTION_COMBINE` | the gripper's `pad_friction`, `friction_combine` | the pads' friction (both engines) and the PhysX friction combine (A/B) |
| `REALM_GRIPPER_PAD_STIFFNESS`, `REALM_GRIPPER_PAD_DAMPING` | the gripper's `pad_stiffness` (YUBI 3000 N/m), critically damped for 50 g | PhysX compliant pad contact [N/m], [N s/m]; `0` turns it off |
| `BIMAN_NEWTON_SUBSTEPS` | 4 (every robot) | Newton: substeps per physics step (probe) |
| `REALM_CAMERA_PHOTOMETRY` | `1` | `0`: no lens falloff or auto-exposure |
| `REALM_CAMERA_STREAM` | `1` | `0`: the gripper cameras' clocks off, a live view |
| `REALM_CAMERA_JPEG` | unset | `<quality>`: every gripper fisheye frame through JPEG and back |
| `REALM_A0_READY_X`, `REALM_A0_READY_Y` | AIRoA's (0.20 m, 0.117 m) | the A-0 ready pose's tip x and \|y\| in the robot root (A/B) |
| `REALM_A0_TRACE` | unset | one line per A-0 query: the motion asked of each tip and the IK residual |

## Tools

| Folder | What |
|---|---|
| `tooling/grippers/` | `demo` (scripted pick and place, `GRASP_BENCH` shakes, `--trace`), `demo_two_hands`, `stroke`, `model_audit`, `tag_check`, `wrist_view`; `tasks/` for the demos |
| `tooling/grippers/real/` | real wrist-camera datasets against the sim: `scan`, `photometry`, `compare` (`uv run --with av python -m ...`) |
| `tooling/policies/airoa0/` | A-0: `openloop`; `tasks/` for its scenes |

## Verification

| Check | Command |
|---|---|
| Parameters, mirrored mapping, mounts, refusals (host) | `uv run python -m pytest -q tests/test_grippers.py` |
| Modules and layers: hashes, bodies, hinges, colliders, zero-pose consistency (pxr) | `tests/test_gripper_usd.py`, in the `preflight` level |
| Arm hold, mirrored jaws, jaw contact at the closed stop, travel, wrist views (GPU) | `python tests/run_suite.py --level grippers --jobid JOB` |
| The models as physical models: colliders closed / convex / tight against the visuals, density, centre of mass, inertia, the jaws through their range, the mounted gripper against the arm's colliders (host) | `python -m tooling.grippers.model_audit` (usd-core, trimesh, rtree, scipy) |
| A free stroke of the jaws against the servo's limits: travel, closing time, peak speed, overshoot (GPU) | `python -m tooling.grippers.stroke --robot YAM_<gripper> --viz none` |
| A scripted pick and place with video, and how far the object turns and moves in the hand; a `GRASP_BENCH` task (no target) is lifted, held 2 s and shaken; `--trace` per step, `--mass` for a primitive cube (GPU; YAM profiles) | `python -m tooling.grippers.demo --robot YAM_bimanual_<gripper> --task DROID10/stack_cubes --viz none --output DIR` |
| AprilTags in the Specialist's wrist frames: the hand's ids, each within 12 px of the lens model's prediction (host, on saved frames) | `uv run --with usd-core --with pupil-apriltags --with opencv-python-headless python -m tooling.grippers.tag_check --frames DIR` |
