# Handheld gripper pairs (UMI-style)

Two handheld data-collection grippers as shared-engine robots, one pair (left and right) per profile:

| Profile | Device | Spec |
|---|---|---|
| `UMI_xtac_g1` | Xense XTac-UMI-G1 | `realm/config/robots/handheld/xtac_umi_g1/spec.yaml` (device lane `umi-xtac`) |
| `UMI_dm_dataclaw` | Daimon DM-DataClaw / TacClaw | `realm/config/robots/handheld/dm_dataclaw/spec.yaml` (device lane `umi-daimon`) |

A profile is registered exactly when its device spec is in the tree. `realm/config/robots/handheld/_example/` is a
**fake** device for the host tests; it is never a profile.

The purpose is to evaluate policies trained on handheld (UMI-style) demonstrations in REALM's scenes and tasks: the
policy sees what the device's wrist camera saw and commands what the operator's hand did, an absolute TCP pose and
a jaw opening per hand. There is no arm and no IK.

## Layout

The embodiment is a pair, so the package is bimanual by construction; nothing in it is per device. A device is data
(its `spec.yaml`), the code is one package for both devices and both engines:

| Module | Holds |
|---|---|
| `realm/robots/handheld/spec.py` | the device spec schema and loader (below) |
| `frames.py` | the virtual chain (pose <-> joints) and the per-dataset frame adapters |
| `controller.py` | the pose reference (speed and acceleration limits) and the chain drive gains |
| `jaw.py` | opening <-> finger joints, the squeeze offset, the force limit, the finger gains |
| `lens.py` | the wrist lens models, the f-theta fit and the remap fallback |
| `body.py` | the articulation as data (bodies, joints, shapes) and the planner's occupancy |
| `robot.py` | `HandheldRobot` (a `SharedSuiteRobot`) and `ROBOTS`, one profile per device spec |
| `drive.py` | `HandheldDrive`, what the env drives (a `Manipulator`) |
| `realm/sim/handheld_usd.py`, `handheld_cfg.py` | the USD authored from the spec; the Isaac Lab articulation config |
| `realm/inference/handheld_client.py` | the openpi-style policy client (`--model_type openpi_handheld`) |
| `tooling/handheld/` | the staged GPU checks: `smoke`, `replay` (+ wrist frames), the replay's host half |

The profiles register through `realm.robots.manipulators` (the shared engine's `ROBOTS`), so `realm.robots.registry`
routes them to the shared engine and the DROID release cut leaves them out with it (`tooling/release/cut_droid.py`
drops `realm/config/robots/handheld/` and this note by rule; the modules are reached only through the profiles).
Shared code changed for them, behaviour-identical for every other robot: `environments/env.py` takes a robot's
`drive_class` (default `JointDrive`), `environments/view_setup.py` takes a robot's own `occupancy_model()` (default
the measured JSON), `environments/workspace.py` has a `("handheld", 2)` envelope, `inference/policy.py` and
`policy_conventions.py` name the client.

## Spawning: a 6-DoF virtual joint chain per hand

Each hand rides on a fixed-root chain, `x, y, z` (prismatic along the torso axes) then `yaw, pitch, roll` (revolute
about z, y', x''), the three rotation axes meeting at the TCP; the device's base link is fixed to the chain's end and
its two fingers are the spec's jaw joints. Both hands are one articulation (`hands_root` fixed at the env origin), as
the YAM pair is. Chosen over free rigid bodies driven by wrenches because:

- **compliant tracking and stable contact on both engines with the engines' own drives.** The chain joints carry
  implicit PD drives (PhysX joint drives, MuJoCo-Warp position actuators): unconditionally stable on PhysX, implicit
  damping on MuJoCo, the same gains on both. A wrench law on a free body is an explicit force each substep, whose
  stiffness is bounded by the step and whose contact behaviour differs between the two solvers.
- **the shared engine as it is.** Fixed-root articulations, joint-state resets, joint reads, the Newton spawn path,
  contact sensors per link and the planner's occupancy all work unchanged; a floating base would need root-state
  writes and reads through the whole env.
- **no IK.** The prismatic joints are the TCP position and the revolute joints its orientation, so a pose target is
  its joint targets (`frames.tcp_joints`), continuous from step to step (each angle unwrapped, the nearer of the two
  Euler branches).

The chain's one singularity (pitch +-90 degrees) is placed where handheld data does not go: the chain end frame is
the TCP turned 90 degrees about its approach axis, so the singular set is **the jaw's opening axis pointing straight
up or down** (a top grasp holds it horizontal; a forward reach too). `frames.singularity_margin_deg` measures it, and
at the singular set itself yaw keeps its previous value and roll takes the turn (no jump, the pose still exact).
Recorded closest passes: XTac 1.4 deg (p0.1 4.2 deg), Daimon 0.07 deg (0.10 % of frames under 5 deg). Near it the
joint targets stay continuous and exact (`tests/test_handheld_frames.py` sweeps both margins) but yaw and roll swing
fast, `1 / sin(margin)` times the body rate; the angular joint velocity cap is 25 x the reference's limit so the
drives can follow. Expected extra orientation lag at the closest pass (host model: decoupled implicit PD at 4 Hz on
the inertia bound): about 2-3 deg at 2 rad/s and 5-6 deg at 4.6 rad/s over the lag far from it, for the few frames of
the pass; position is unaffected (the prismatic joints carry it).

Gravity is off on the hand bodies (an operator holds them; Newton compensates them, `newton_gravity_compensation`);
a grasped object keeps its weight, which the drives carry within their effort limit. Virtual links weigh 10 g each.

## Controller

Per hand, every physics substep (240 Hz), on both engines (`HandheldDrive.substep_control`):

1. `PoseReference` moves a reference pose towards the commanded absolute TCP target: the speed along the error is the
   discrete braking curve (the largest speed that still stops within the remaining distance), capped at
   `max_speed`, reached within `max_accel` (norms of the linear and angular velocity). A recorded trajectory within
   the limits passes a few substeps behind; a jump is smoothed; it never overshoots by more than one acceleration
   step.
2. The chain joints get the reference's joint values as position targets and their rate as velocity targets
   (feed-forward: no `2 zeta v / omega` lag).
3. The drives are critically damped for `natural_freq_hz` (`kp = I omega^2`, `kd = 2 zeta I omega`) on the hand's
   mass and, for rotation, on a Gershgorin upper bound of its inertia about the TCP, so a lighter axis is overdamped,
   never underdamped. Effort limits are 3 x (inertia x max acceleration) plus a 1 kg payload (9.81 N; 0.98 N m at
   0.1 m): what the hand can push the scene with when a target lies inside an obstacle.

The limits come from the spec (`controller`), set above the device's recorded envelope (the lanes report it).

## Jaw and force limit

Opening [m] (the pad separation) maps to the finger joints through the spec's `jaw.map`, piecewise linear (a rack is
two rows, a linkage as many as its curvature needs). A handheld recording's opening stops at the object's width
(the pads stop, the operator squeezes): played back as a position target it would hold an object with no force. The
finger drives therefore target `squeeze_offset_m` inside the commanded opening, with a stiffness that saturates at
the force limit exactly at the offset: free, the jaw sits `squeeze_offset_m` below the command (the pads' compression
at full force); on an object it squeezes with `min(F, F depth / offset)`. The effort limit is `force_limit_n`
through the jaw's lever (virtual work at mid-stroke: `tau = F d(pad travel)/dq`, pad travel half the opening), both
fingers driven, a `mimic` keeping them mirrored (`author_jaw_mimic`, read by both importers). The finger stiffness is
capped so that `omega dt <= 0.5` at the MuJoCo-Warp step (its actuator stiffness is explicit); the force limit is then
reached a little deeper. The opening target is slewed at `max_speed_m_s`.

## Cameras

The wrist camera is mounted on the base link at the spec's pose and renders the **raw fisheye at the recorded
resolution**, the policy's input; the head camera (optional, pinhole) hangs on the root at the torso. The twins need
one pinhole policy camera that sees the main object at reset (`twin_transfer.require_visible_task`; fisheyes are not
judged at plan time), so a device without a head camera cannot plan the twins. A device without a calibrated head
camera (XTac: the PICO's lens is no defensible pinhole; Daimon: no head pose at all) gets a **REALM-chosen** pinhole
(`head_camera: {source: realm_choice, ...}`, below), registered as `head_left` like any shared robot's, its mount, FOV
and size recorded in every plan's provenance (`head_camera.status: realm_choice`). It is in the observation only when
the policy asks (`head_image: true` in its server metadata); with `dataset.head` the wire carries its pose.

What the renderers support (Isaac Lab in the current image, `realm.sif` of 2026-11-26,
`workspace/isaaclab/source/isaaclab/isaaclab/sim/spawners/sensors/sensors_cfg.py`):

- `FisheyeCameraCfg` (line 297): projection types `fisheyePolynomial` (the f-theta polynomial: angle as a degree-5
  polynomial of the pixel radius, isotropic), `fisheyeSpherical`, `fisheyeKannalaBrandtK3`, `fisheyeRadTanThinPrism`,
  `omniDirectionalStereo`. REALM's swappable grippers render their fisheyes as `fisheyePolynomial` on Kit RTX and
  OVRTX, validated beyond 180 degrees (wiki/Grippers.md); OVRTX renders the camera prim's own USD attributes
  (`isaaclab_ov` passes the camera prim; ovrtx 0.7.0), Kit fills the pixels outside the image circle, OVRTX leaves them
  black (REALM blanks both).
- `OpenCvFisheyeDistortionCfg` (line 112, the `omni:lensdistortion:opencvFisheye` API on the camera, fx/fy/cx/cy +
  k1..k4): documented as honoured natively by RTX and OVRTX, and consumed by the Newton Warp renderer as distorted
  rays (`newton_warp_renderer.py:242`, `max_fov` its domain). The exact model of an OpenCV-calibrated device, but not
  yet exercised in REALM: an A/B candidate (staged below), not the default.

So a device lens takes one of two paths (`lens.render_plan`):

- **direct**: an `opencv_fisheye` lens whose isotropic f-theta fit reproduces every ray of its calibrated field within
  0.25 px (fit and `fx != fy` together) renders as that polynomial, the validated path.
- **remap** (the fallback, for a lens the polynomial cannot reproduce: anisotropic, strongly curved, or a pinhole with
  tangential terms): the renderer traces a proxy (an equidistant f-theta `theta = r / f_p`, square and centred, for a
  fisheye; an undistorted pinhole for a pinhole lens) with at least 1.25 x the target's densest pixel spacing over its
  field, and each frame is resampled on the host: target pixel centre -> the calibrated model's ray -> the proxy's
  pixel -> bilinear (RGB) or nearest (depth, labels); pixels outside the calibrated field are black. The remap is exact
  up to the bilinear interpolation of an oversampled image (`tests/test_handheld_lens.py` traces both and compares).

Pixel coordinates are OpenCV's (top-left pixel centre (0, 0)); the renderer's optical centre is taken as `cx + 0.5`
(its origin the pixel corner), to be confirmed on GPU with the wrist export. The camera's clock (`stream`) runs
through `realm.sim.camera_stream` as the grippers' do.

## TCP frames per device

REALM's TCP is the same for every device and both hands: between the pads at the fingertips, `+z` approach, `+y` the
opening axis (left finger towards `+y`), `+x = y x z`. What each dataset writes is the spec's `dataset` block, mapped by
`frames.DatasetFrames`: `X = W S_w D S_t A^-1` (README *Frames* below), round-trip tested for both sides.

- **XTac-UMI-G1, "mirrored-v1"**: the left hand's poses are written mirrored, so one policy reads both hands alike.
  Modelled as `mirror.left = {world: <axis>, tcp: <axis>}` (a reflection of the dataset world and of the TCP axis);
  the axes, the world rotation and the TCP offset are the XTac lane's to fill.
- **Daimon DM-DataClaw, base_link `+X up, +Y right, +Z forward`**: those are exactly REALM's TCP axes (`x = y x z`), so
  `tcp_rotation` is the identity and `tcp_offset` the base_link origin in the TCP frame (along `-z`, behind the pads);
  the Daimon lane fills the offset and the world.

## Policy interface

`--model_type openpi_handheld` (`realm/inference/handheld_client.py`), one websocket per env or one batched server,
like the G1 client. Per hand `<side>` (`left`, `right`), every request carries:

| Key | Value |
|---|---|
| `observation/<side>/wrist_image` | (H, W, 3) uint8, the raw fisheye at the recorded resolution (no resize, no JPEG) |
| `observation/<side>/tcp_pose` | float32, the TCP in the dataset's convention: `[x, y, z]` then the quaternion in `observation/quat_order` (7), or with `quat_order` `rot6d` the first two columns of R (9) |
| `observation/<side>/opening` | (1,) float32, the dataset's opening [m] |
| `observation/<side>/tcp_pose_sim` | (7,) float32, the REALM TCP in the sim world (env) frame, `[x, y, z, qx, qy, qz, qw]` (scalar last, always) |
| `observation/state` | float32, `[left tcp_pose, left opening, right tcp_pose, right opening(, head_pose)]`: 16 values with quaternions, 29 for TacVerse's 6D head-view layout |
| `observation/head_pose` | the head camera's pose in the dataset world, when `dataset.head` |
| `observation/head_image` | (H, W, 3) uint8, when the spec has a head camera |
| `observation/quat_order`, `observation/dataset` | `xyzw` or `wxyz` (the dataset's); its name |
| `prompt` | the task instruction |

The reply's `actions` is (T, 16), per row the same layout as `observation/state`: **absolute** TCP targets and
openings in the dataset convention (the policy composes them itself). The first `--horizon` rows run, one per control
step; each becomes the canonical action (per side the chain's joint values, continuous with the previous row's, and
the opening's fraction of the stroke). Quaternions on the wire have a nonnegative scalar part.

## What is staged for GPU

Not run (no GPU on this lane); the acceptance each needs is in the tool's docstring.

```sh
# 1. spawn smoke in a REALM twin scene, both engines: start pose (< 2 mm, 1 deg), hold drift (< 1 mm),
#    a 5 cm / 30 deg move tracked (< 3 mm, 1.5 deg), the jaws shut and open, recorded-size wrist frames
python -m tooling.handheld.smoke --robot UMI_xtac_g1 --sim_preset physx --viz none
python -m tooling.handheld.smoke --robot UMI_xtac_g1 --sim_preset newton --viz none
python -m tooling.handheld.smoke --robot UMI_dm_dataclaw --sim_preset physx --viz none
python -m tooling.handheld.smoke --robot UMI_dm_dataclaw --sim_preset newton --viz none
# 2. replay a recorded episode, wrist renders exported (render_<side>.npz: rgb, gripper_mask, opening, video_time)
#    XTac: tooling.handheld.xtac.export_replay's .npz, one shared world, lowest TCP on the table top
python -m tooling.handheld.replay --robot UMI_xtac_g1 --placement /data/handheld/xtac_ep0.npz --worlds shared \
    --table-height 0.75 --out /logs/handheld/xtac_ep0_physx --sim_preset physx --viz none
#    Daimon: each hand's own frame-0 world dropped onto the table, jumps filtered, each hand's unit
python -m tooling.handheld.replay --robot UMI_dm_dataclaw --placement /data/handheld/dm_ep0.npz --worlds per_hand \
    --units left=DAG911262R000153,right=DAG911262R00197E --table-height 0.80 --out /logs/handheld/dm_ep0_physx \
    --sim_preset physx --viz none
# 3. a policy-answer trajectory (dataset poses and openings) through the policy wire
python -m tooling.handheld.replay --robot UMI_xtac_g1 --trajectory /data/handheld/xtac_policy_ep0.npz \
    --out /logs/handheld/xtac_policy_ep0 --sim_preset physx --viz none
# 4. a debug-policy rollout through the evaluation entry point (the HoldPolicy: the hands hold their start)
python -u examples/02_evaluate.py --robot UMI_xtac_g1 --task REALM_DROID10_TWIN/pick_spoon/default.yaml \
    --model_type debug --model_name debug --port 0 --max_steps 30 --repeats 1 --no_record --viz none
```

Each runs inside the image (`scripts/run_apptainer.sh python ...`) on an L40S allocation; the same with
`UMI_dm_dataclaw` and `--sim_preset newton`. Owed checks marked `VERIFY-IN-CONTAINER` in the code: velocity targets
reach the implicit drives on both engines; the mimic keeps the fingers mirrored; the renderer's pixel origin
(`RENDER_PIXEL_ORIGIN`); the OpenCV-fisheye distortion API as an A/B against the f-theta path; pad friction (the
devices' tactile gel is not modelled: default material).

## What the device lanes deliver

A `spec.yaml` filled from the schema below (values the sources lack written `{missing: ...}`), plus, in the lane's
report:

- the data envelope of the TCP (p99.9 linear and angular speed and acceleration) and of the opening rate, to set
  `controller` and `jaw.max_speed_m_s` above it;
- the minimum `singularity_margin_deg` over the data (the opening axis' angle from vertical), which must stay above a
  few degrees;
- the dataset convention (`dataset`: world, TCP axes and offset, mirroring, quaternion order, opening scale) with one
  recorded frame whose sim pose is known, to check the adapter end to end;
- the lens calibration at the recorded resolution and its valid field; meshes as USD files under
  `${REALM_HANDHELD_MESH_ROOT}/<device>` (TacClaw's never in the tree), with `size` on mesh collision shapes;
- one recorded episode as a placement replay (`tooling.handheld.trajectory.load_placement`: per side
  `<side>_T_in_world`, `<side>_finger_angle` or `<side>_opening`, `<side>_video_time`), with its wrist video.

Envelopes reported so far (p99.9, recorded): XTac 0.43 m/s, 2.2 m/s², 2.0 rad/s, 17 rad/s², opening rate 1.5 /s;
Daimon 0.79 m/s, 15 m/s², 4.6 rad/s, 32 rad/s², jaw 1.5 rad/s. `controller` limits go above them (Daimon's raw
stream needs the replay's jump filter: spikes reach 43 m/s).

The fake `_example` spec shows the shape of every block; none of its values is a device's.

## Device spec schema

One `spec.yaml` per device directory, `schema: realm.handheld/1`, read by `realm.robots.handheld.spec.load_spec`
(every key validated; unknown keys are refused). Units are SI (m, kg, N, s, rad) unless the key says `_deg`.
Quaternions are `xyzw`. Rotation matrices are rows-major 3x3 whose **columns are the rotated frame's axes** in the
parent frame, and must be proper rotations (det +1); a reflection is `dataset.mirror`, never a matrix.

### Frames

- **`B`**, the device base link (`base_link`): the frame of the device's CAD / URDF base. Links, jaw joints, the TCP
  and the wrist camera are given in it.
- **REALM TCP `T`** (`tcp`, a pose in `B`): origin between the pads at the fingertips (where a grasped object's centre
  sits), `+z` the approach direction (out of the fingers), `+y` the opening axis, the **left finger moving towards
  `+y` as the jaw opens**, `+x = y x z`. The same convention for every device and both hands; the loader checks the
  finger direction of a prismatic jaw.
- **Torso `O`**: the shared engine's planning frame. `embodiment.torso_position` places it in the env frame (the
  articulation root sits at the env origin, axes aligned: `+x` forward towards the table, `+z` up).
- **Dataset frames** (`dataset`): how the training data writes a hand's pose. A dataset TCP pose `D` (in the
  dataset world `W_d`) and the REALM TCP pose `X` (in `O`) are related by

  `X = W · S_w · D · S_t · A⁻¹` (for a mirrored side; drop both `S` otherwise), with `W` = (`world_rotation`,
  `world_origin`) the dataset world in `O`, `A` = (`tcp_rotation`, `tcp_offset`) the dataset TCP in `T`, and
  `S_w`, `S_t` the reflections of `mirror.<side>.world` and `.tcp` (`diag` with -1 on that axis). Mirroring is an
  involution, so one map serves both directions (`realm.robots.handheld.frames`). `A` and `W` may differ per hand
  (`dataset.sides`): XTac's mirrored-v1 is a **rotation** (the left TCP is the right's turned 180 degrees about its
  x), with offsets that are not mirror images, so it is per-side `A` and no `mirror`. A world anchored at each hand's
  start (`world_anchor: hand_start`, Daimon) is gravity aligned, its origin `anchor.offset` from the hand's dataset
  TCP at the start, its `anchor.heading_world_axis` the horizontal projection of the TCP's `anchor.heading_axis`.
- Camera frames are OpenCV axes: `+z` the optical axis, `+x` image right, `+y` image down.

### Keys

| Key | Type | Meaning |
|---|---|---|
| `schema` | str | `realm.handheld/1` |
| `device` | str | the directory name (`xtac_umi_g1`, `dm_dataclaw`) |
| `profile` | str | the `--robot` name (`UMI_xtac_g1`, `UMI_dm_dataclaw`) |
| `example` | bool | `true` only for `_example` (default false) |
| `description`, `provenance` | str, [str] | free text: the sources (datasheet, CAD revision, calibration run) of the values |
| `mesh_root` | str or null | where the meshes are: any environment variable (`${REALM_XTAC_DESCRIPTION}`, `${REALM_DAIMON_VENDOR_ROOT}`, default `${REALM_HANDHELD_MESH_ROOT}`) or `${REALM_ASSET_ROOT}` / `${REALM_REPO}`. Meshes are never copied into the tree (TacClaw: no licence). A mesh is a USD file (referenced) or the vendor's STL / OBJ (read and authored inline, `realm.robots.handheld.meshes`) |
| `base_link` | str | the link that carries the TCP, the camera and the jaw joints |
| `tcp` | pose | REALM TCP in `B`: `{position: [x, y, z], quat_xyzw: [...]}` |
| `links.<name>` | link | exactly the base link and the two fingers (below) |
| `jaw` | jaw | below |
| `wrist_camera` | camera | below |
| `controller` | controller | below |
| `dataset` | dataset | below |
| `embodiment` | embodiment | below |
| `sides` | mapping | optional, when the two hands are different models (XTac's left and right masters): per side `{links, jaw_joints, urdf}`, the same link and joint names on both; `links` / `jaw.joints` may then be left out |
| `units` | mapping | optional: unit serial -> that unit's own calibration `{lens: {partial lens}, opening_angle: {offset, scale}, calibration_date, note}` (Daimon publishes K for 11 of 36 devices); a hand without a unit takes the shared (fallback) values |
| `default_units` | mapping | optional: `{left: serial or null, right: ...}`, the units a profile runs (a run may name others: `HandheldRobot(units=...)`, `tooling.handheld.replay --units`) |
| `extras` | mapping | anything else the lane wants to keep with the spec (not read) |

**link**: `mass_kg`; `com` [m] in the link frame; `inertia` `[ixx, iyy, izz, ixy, ixz, iyz]` [kg m²] about the
centre of mass in the link frame (positive definite, a physical body's triangle inequality); `collision`: shapes, at
least one; `visual`: shapes (optional); `visual_fallback`: `collision` renders the collision shapes when a visual mesh
is missing on this host, null refuses to build (the wrist camera sees the fingers: a substitute changes the image).
Finger links are given at zero jaw travel. `mass_kg`, `com` and `inertia` may be `{missing: <why>}` (see *Missing
values*).

**shape**: `kind` one of `box` (`size`: full extents), `sphere` (`radius`), `capsule` / `cylinder` (`radius`,
`height` along the shape's +z), `mesh` (`mesh`: path under `mesh_root`, `scale`, and `size`: the mesh's bounding
box, full extents about `pose` before `scale`, which the planner keeps clear without reading the mesh); `pose` in the link frame (default
identity); `rgba` (visual only). A collision mesh is used as its convex hull on both engines: give pads and fingers
as boxes or several convex meshes where the hull would fill a concavity the scene can touch.

**jaw**:

| Key | Meaning |
|---|---|
| `type` | `prismatic` or `revolute` (both fingers the same) |
| `joints.left`, `joints.right` | `{name, child, axis (unit, in B), origin (the child frame in B at q = 0), limit: [lower, upper]}` |
| `map` | rows `[opening_m, q_left, q_right]`, the opening strictly increasing from the closed jaw (first row) to the stroke (last row); interpolated piecewise linearly. A rack is two rows; give a linkage as many rows as its curvature needs (the interpolation is the model). The opening is the **pad separation** in metres |
| `force_limit_n` | the squeeze force between the pads at which the drive saturates [N] (the device's measured maximum grip force), or `{missing: <why>}` (a passive handheld has none) |
| `map_status`, `map_note` | how `map` was obtained: `measured` (default), `derived` (e.g. sampled from CAD: XTac's 11 points), `assumed`; and why |
| `max_speed_m_s` | the opening rate limit [m/s] |
| `squeeze_offset_m` | how far inside the commanded opening the drive targets, default 0.003 m: the recorded opening of a grasp is the object's width (the pads stop there), so without it a replayed grasp would squeeze with no force. Use the pads' compression at full force (soft tactile pads: a few mm) |
| `coupling` | `mimic` (default: the fingers stay mirrored under load, as the device's linkage keeps them) or `independent` |
| `stiffness`, `damping` | optional finger drive gains; default: saturation at `squeeze_offset_m`, critically damped |
| `pad_links` | the links whose contacts count as the grasp (default the two fingers) |

**wrist_camera**: `mount` (the camera frame in `B`, OpenCV axes), `size: [W, H]` (the **recorded** resolution: the
policy receives raw frames at it), `lens`, `near_m` (default 0.01), `stream` (`{rate_hz, latency_s}`: the camera's
clock and the shutter-to-host latency, which may be `{missing: <why>}`; null: a live view) and optional `sides:
{left: ..., right: ...}` with per-hand overrides of `mount`, `lens` (merged key by key), `stream`, `near_m`; a
selected unit's `units.<serial>.lens` merges over those.

**lens**: `model` `opencv_fisheye` (Kannala-Brandt: `r = f (t + k1 t³ + k2 t⁵ + k3 t⁷ + k4 t⁹)` of the off-axis
angle `t`, as `cv2.fisheye`) or `opencv_pinhole` (`k = [k1, k2, p1, p2(, k3)]`, as `cv2.projectPoints`); `fx, fy, cx,
cy` [px] at `size` (OpenCV pixel convention: the centre of the top-left pixel is (0, 0)); `k`; `max_fov_deg` (the
full angle over which the calibration is valid); `circle_fov_deg` (the image circle's full angle; pixels outside it
are black; default `max_fov_deg`). An equidistant fisheye is `opencv_fisheye` with `k: [0, 0, 0, 0]`; `k` may be
`{missing: <why>}` (Daimon: no unit publishes distortion), which the defaults make zero.

**controller**: `position` and `rotation`, each `{natural_freq_hz, damping_ratio (>= 1), max_speed, max_accel}`
(m/s, m/s² and rad/s, rad/s²); `workspace_half_extent_m: [x, y, z]` (TCP travel about the torso). Set the limits
**above the recorded envelope** of the device's data (report its p99.9 speed and acceleration of the TCP, linear and
angular), so the controller never clips a recorded motion.

**dataset**: `name`; `rotation` of the wire: `quat` (default; then `quat_order` `xyzw` or `wxyz` is required; either
sign of a quaternion is accepted) or `rot6d` (the first two columns of R, `r1..r3` then `r4..r6`, as TacVerse);
`head` (bool: the head pose follows the hands on the wire, TacVerse's 29-D head-view layout; needs a head camera)
and `head_rotation` (the dataset's head axes in the head camera frame, default identity); the world: `world_rotation`,
`world_origin` (the dataset world in `O`), or per hand in `sides.<side>.world_rotation` / `world_origin`, or
`world_anchor: hand_start` with `anchor: {offset, heading_axis, heading_world_axis}`; the dataset TCP in `T`:
`tcp_rotation`, `tcp_offset`, or per hand in `sides.<side>`; `mirror: {left: {world: <axis>, tcp: <axis>} | null,
right: ...}`; the opening: `opening_scale`, `opening_offset_m` (dataset opening = scale x pad separation + offset;
defaults 1, 0), or `opening_angle: {finger, offset, scale, status, note}`: the dataset's value `a` drives finger
`finger`'s joint `q = offset + scale a`, then the pad separation through `jaw.map` (XTac: gripper.pos, `scale`
0.50475, `status: assumed`; Daimon: the recorded angle, `offset` 0.38 and per unit, `scale` 0.8, `status:
uncertain`); a unit's `units.<serial>.opening_angle` overrides `offset` / `scale` for its hand.

**embodiment**: `torso_position` (the torso in the env frame); `table_height_m` (the table top above the env floor);
`start: {left: pose, right: pose}` (REALM TCP in `O` at reset); `start_opening_m`; `head_camera` (optional): a
calibrated one `{pose (in O, OpenCV axes), size, fx, fy, cx, cy, near_m}`, or a REALM choice `{source: realm_choice,
size, hfov_deg, mount, pose, near_m, note}`: a centred square-pixel pinhole of `hfov_deg` across `size`, its `pose`
(OpenCV axes) relative to `mount`: `dataset_head` (the dataset's head, default identity: the camera looks along the
head's axes `dataset.head_rotation`, in a fixed dataset world: XTac), `torso` (`O`) or `table` (the table top under the
torso, `O`'s axes: Daimon, no head pose); `control_hz` (optional, default 30: the dataset's
action rate, a divisor of the 240 Hz physics rate).

### Missing values

A value the sources do not give is written `{missing: <why>[, candidates: [...]]}`, never guessed: `links.*.mass_kg`,
`com`, `inertia`, `jaw.force_limit_n`, `wrist_camera.stream.latency_s` and `wrist_camera.lens.k`. At load each takes
the maintainer's runtime value from `realm/config/robots/handheld/defaults.yaml`, a separate file clearly marked as
not device values (`status: proposed` until the maintainer signs it off; `com: collision_centroid` and `inertia:
collision_boxes` derive them from the link's collision boxes and its default mass). Every use is recorded on the
spec (`HandheldSpec.defaulted`) and in the robot's provenance in every plan, with the defaults' status. A device
lane never edits the defaults; a missing value without a default is refused.

Pad friction: the devices' tactile gel pads are not modelled. The pairs' hand is `handheld` in
`realm/config/robots/grippers/pad_materials.yaml`, `applied: engine_default` (no material authored; Newton's
default shape friction 1.0, PhysX's default material), a REALM choice until pad friction is measured.
