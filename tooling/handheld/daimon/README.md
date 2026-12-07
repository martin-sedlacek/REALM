# Daimon DM-DataClaw / DM-TacClaw: device model, conventions and real2sim analysis

Host-only work for the Daimon handheld gripper lane (2026-11-27). The device spec, the single source, is
[`realm/config/robots/handheld/dm_dataclaw/spec.yaml`](../../../realm/config/robots/handheld/dm_dataclaw/spec.yaml)
in `realm.handheld/1` (profile `UMI_dm_dataclaw`; schema in `realm/robots/handheld/README.md`); every number is
cited in its `extras.citations`, values the sources lack are `{missing: ...}`, and the lane's measurements that the
schema has no key for (the three CAD gap columns, angle fits, envelopes, data layout) are in `extras`. Nothing here
needs a GPU. Tests: `tests/test_handheld_daimon.py` (tools on synthetic sessions), `tests/test_handheld_daimon_spec.py`
(the spec) and `tests/test_handheld_daimon_export.py` (the placement export), all in `tests/run_suite.py`.

```sh
# CAD numbers of the spec (vendor checkout path is configurable; its files are never committed)
python -m tooling.handheld.daimon.analysis cad --vendor-root $REALM_DAIMON_VENDOR_ROOT
# conventions, envelopes, start poses over a downloaded sample -> one JSON (~45 min for 3.8 M frames)
python -m tooling.handheld.daimon.analysis data --base <hf>/DM-DataClaw/datasets --out tmp/handheld/daimon/data_report.json
# CAD pads projected into recorded wrist frames, and the angle-map fit (PyAV is not a project dependency)
uv run --with av python -m tooling.handheld.daimon.overlay --session <session> --side left --measure 2 \
    --vendor-root $REALM_DAIMON_VENDOR_ROOT --out tmp/handheld/daimon/overlay
# one pair episode as a placement replay for tooling.handheld.replay (.npz + .json header)
python -m tooling.handheld.daimon.export_replay --session <pair_session> --episode 0 --out tmp/handheld/daimon/dm_ep0.npz
```

## The realm.handheld/1 spec in short

- **Links:** the CAD's pad links are merged into the fingers and its camera module into the base (fixed joints;
  mass properties combined exactly from the URDF inertials). REALM's `left_finger` is the CAD's Link5 (`夹爪右`,
  at `+y`), `right_finger` its Link4 (`夹爪左`, at `-y`): REALM's left finger is the one that opens towards TCP
  `+y`, and base_link's `+y` is the device's right. Collision and visual shapes are the vendor STL meshes under
  `${REALM_DAIMON_VENDOR_ROOT}`, each with `size` = 2 max |vertex| about its pose (symmetric, conservative).
  Visual colours are the recorded device's (dark shell, orange pads), not the CAD's grey.
- **TCP:** the pads' meeting point at contact, `(0, 0, 0.0889)` m in base_link, base_link axes; the dataset TCP is
  base_link (`tcp_offset (0, 0, -0.0889)`, identity rotation), poses xyzw.
- **Jaw map:** the pad separation **at the TCP plane** (`tcp_gap`: 70.6 mm open, 1.2 mm at contact), not the
  closest pad points (`min_gap`, 34.8 mm open: that is the pads' proximal end once the jaw opens, where no object
  sits) nor the distal edge (`tip_gap`, 87.1 mm open, 4.7 mm at contact). REALM's opening is the separation where a
  grasped object's centre sits, the TCP; all three columns are in `extras.cad.gap_table`.
- **World:** `world_anchor: hand_start`, `anchor.offset (0.0381, 0.040, -0.0644)` m in base_link (median over 8227
  episode starts, IQR 4-7 mm), heading base_link `+z` -> world `+y` (start yaw p5-p95 81-99 deg); inferred.
- **Units:** the 11 calibrated serials with their own K; the fallback lens is their mean (fx 830.8, c (961.7,
  552.5)), not the published placeholder (fx 1000, c (960, 540)), which no lens matches. `k` is missing (zero).
  Angle offsets per unit only where fitted on video (R00207E 0.35, R000153 0.41); the rest run the shared
  `0.38 + 0.8 a` (`status: uncertain`). `default_units`: left R00207E, right R00197E (the hands of most pairs;
  R00197E is uncalibrated, so it runs the fallback).
- **Missing:** `jaw.force_limit_n` (no grip force published), `wrist_camera.stream.latency_s`, `lens.k`.
- **Controller:** 1.2 m/s, 20 m/s^2, 6 rad/s, 40 rad/s^2 (above the p99.9 envelope below); gains 4 Hz, critical.
- **Embodiment:** assumed (the data have no torso or table): torso 0.35 m above a 0.80 m table (the vendor scene's
  height), TCPs 4 cm above it, 0.35 m forward, 0.24 m apart, pitched 23 deg down (the recorded median start).
- **Head camera: REALM's choice, not the device's.** The DM-DataClaw release has no head or ego pose or video
  (`head_*` state columns are all 9930; the guide's ego stereo recordings are not published), so the twins' planning
  camera is `head_camera: {source: realm_choice, mount: table}`: a 640x480 pinhole, 90 deg across, 0.35 m above the
  table under the torso, looking along the torso's +x and 45 deg down; both start TCPs sit 15 deg off its axis
  (`tests/test_handheld_daimon_spec.py` projects them into the frame).
- **Singularity margin** (the opening axis, base_link `+y`, from vertical) over 5.61 M hand-frames: min 0.07 deg,
  p0.1 5.0 deg, p1 19.9 deg; 0.10 % of frames below 5 deg and 0.23 % below 10 deg. The rare near-vertical frames
  are real (jaw opening up/down); the chain's singular-set handling has to carry them.

## Sources and sample

- Model: `github.com/tacclaw-infinity/TacClaw-Infinity` at `d064c8f` (2026-10-30). **No LICENSE file**: internal
  use only. Its meshes and URDF are read from `$REALM_DAIMON_VENDOR_ROOT`, never copied here; the spec holds
  only numbers derived from them, with citations.
- Data: `huggingface.co/datasets/daimonrobotics/Daimon-Infinity`, `DM-DataClaw/` (CC BY-NC-SA 4.0, research
  only). Public, not gated: 220 k files, 4.35 TB. The sample used (1.3 GB, outside the git tree): every
  session's `meta/info.json` and `episodes_metadata.json` (582 sessions), the data parquet of 24 sessions
  (all 12 `dual_ugripper` sessions plus one single-hand session per device calibration; 3.78 M frames,
  5911 episodes, 36 devices seen in the metadata) and three wrist-camera mp4 files (two devices on the
  right hand, one pair).
- **Not available publicly:** `pose_data/trajectory_quality_report.json` (the per-episode `coordinate_frame`)
  is not in the Hugging Face release at all (no file matches `trajectory_quality`, `pose_data` or `calib` among
  the 220 k), and `Daimon-Infinity-Lite` is on ModelScope only, where the API answers "no permission to access
  this dataset" without an account. Both were stopped there, as briefed; no credentials were used.
- The paper (arXiv 2610.20320) and the project site give no stroke, force, lens or FOV numbers.

### The guide, translated (robot_executability_checks/dm-sparky/README.md)

- "使用前提" (precondition): replay and reachability need the left/right TCP poses unified to the previously
  confirmed **calibration-board frame**: origin at the centre of the board width, 14.6 cm from its top edge and
  15.6 cm from its bottom edge (not an AprilTag centre, not the ego first frame); `+X` along the board width to
  the right, `+Y` down the long edge, `+Z` into the board. TCP: **both poses are the gripper URDF `base_link`**
  (Tianji `gripper_base_link_L/R`), **not** flange, camera or IMU; metres; quaternion `x, y, z, w`; with the
  handheld gripper held horizontally forward its axes are **`+X` up, `+Y` right, `+Z` forward**. The scene
  config must relate board, table and robot base; putting the origin on some board is not enough.
- `head_world_frame`, a separate `slam_world_frame`, other wall AprilGrids or any unregistered world **cannot**
  be replayed with the current scene configs; they need a known full rigid transform to the board frame. Do
  not guess axes, left/right compensation or height offsets. Even `apriltag_frame` or `calibrated` must be
  checked against the physical board.
- "已固定的位姿约定" (fixed conventions): older batches only. `calibration_status=calibrated` does not decide
  the world. New batches must read `coordinate_frame` in the source episode's
  `pose_data/trajectory_quality_report.json`: `apriltag_frame` needs the tag origin/orientation checked;
  `head_world_frame` is the episode's first-frame head world and needs a rigid registration to board/table;
  `slam_world_frame` does not guarantee the two hands share a global frame.
- Both UMI TCPs align directly to Tianji `gripper_base_link`, with no hidden left/right rotation and no IMU
  extrinsics. Default scene: white table 1.40 x 0.70 x 0.80 m; board panel 21.0 x 30.2 cm on a wedge of sides
  8.0 / 28.5 / 30.2 cm (19.81 deg from vertical); in `config/default_scene.json` the board origin sits 0.15 m
  above the table top.
- Point-cloud chain: `rectified depth camera -> raw RGB camera -> Ego IMU/head -> calibration-board world ->
  table -> robot base`; RGB-IMU from the raw `calibration.json`, rectification from `run_report.json`, colours
  re-projected with the **fisheye intrinsics and distortion in `meta/info.json`**.
- Model note: the merged Tianji URDF carried a finger pre-rotation inconsistent with the vendor CAD; the
  tools restore the vendor `q=0` reference (the `daimon_tj_fx` URDF still has `rpy=+-1.0472` on the fingers).

## Verification of the conventions (a)

| Claim | Result | Evidence |
|---|---|---|
| Index layout | Card numbers 1-based. 0-based: left pose 0-6, right 7-13, `gripper_left` 64, `gripper_right` 65, left IMU 102-107, right 108-113 | `names` in all 24 parquet sessions equal the card's 114 names in order |
| 9930 | Fills whole columns, never part of one: 0 partially valid columns, 0 non-finite, 0 near-9930 values | `check_layout` |
| Hands vs `robot_type` | `dual_ugripper` has both hands, `ugripper_left/right` only that hand, in all 24 | 331 right, 236 left, 12 dual (+3 dual-named) in the 582 info.json |
| Quaternion | xyzw, unit to 1e-6. **2923 sign flips inside episodes** (q to -q); `qw < 0` in 27-100% of frames: do not assume a continuous hemisphere | `check_layout` |
| `action` | equals the state's pose and gripper columns exactly (max diff 0): no future target, the policy target must be built from the next state | all sessions |
| Timing | dt 1/30 s, no frame gaps | all sessions |
| Pose = base_link, `+X` up, `+Z` forward | base_link `+x` . up has session medians 0.45-0.97, `+z` . up -0.76 to -0.02 (camera on top, jaw pointing a little down); CAD fingers along `+z`, opening along `y`, camera at `+x`; projected CAD lands on the recorded fingers | `fit_gravity`, overlay |
| World frame | **Gravity aligned, `+z` up** per episode: each episode's up from the IMU lies 0.3 deg (median) / 4.5 deg (max) from world `+z`. Origin = the tracking module at the episode start (frame-0 base_link 8.5 cm from the origin in every session, at about (0.04, 0.04, -0.06) in base_link); `+y` = the device's start heading (median start yaw 90 deg). Reset per episode. | `fit_gravity`, `first_frame_spread` (origin offset and start yaw on 3 sessions) |
| Both hands one frame? | **No.** In 6 of 8 large pair sessions the hands' frame-0 positions are 0.9-2.0 cm apart (median) while the hands are 14-66 cm apart during the episode: each hand has its own start-anchored world. Up agrees (0.03-1.25 deg), yaw and origin do not. | `dual_frame_check` |
| `coordinate_frame` per episode | **Not verifiable**: the trajectory report is not published. The frame above matches the guide's `slam_world_frame` / first-frame description, not the board frame its replay tools need | file listing |
| IMU | `left/right_Acc` m/s^2 (|a| about 9.8 at rest), `Gyro` rad/s. Mount in base_link from the gyro (Kabsch on pose-derived rates; residual median 2.3-5.8 deg): nearest permutation `base = [[0,0,1],[-1,0,0],[0,-1,0]] imu`, tilted 3-20 deg off it, **repeatably per device** (DAG911262R00207E 13.4-14.0 deg over 9 sessions, R00197E 9.1-9.8 deg over 8) | `gyro_mount` |
| Calibration | 11 of 36 devices publish real K; 25 only the placeholder fx=fy=1000, c=(960,540) with `calibration_status: uncalibrated`, date 2025-01-09. The right hand of most pair sessions (R00197E) is uncalibrated. No session has `distortion_coeffs` or `imu_to_rgb_camera` | `intrinsics_by_device` |

## Motion envelopes per hand (b)

Pooled over the 24 sessions; per-frame finite differences at 30 Hz, after a Savitzky-Golay filter (window 7,
order 2). p50 / p95 / p99 / p99.9 / max:

| | left | right |
|---|---|---|
| speed [m/s] | 0.05 / 0.28 / 0.48 / 0.78 / 17.6 | 0.08 / 0.34 / 0.53 / 0.79 / 3.4 |
| acceleration [m/s^2] | 0.39 / 1.87 / 4.2 / 15.4 / 484 | 0.38 / 2.04 / 4.1 / 12.3 / 106 |
| angular speed [rad/s] | 0.20 / 1.27 / 2.71 / 4.63 / 9.3 | 0.27 / 1.35 / 2.35 / 3.88 / 9.5 |
| angular acceleration [rad/s^2] | 1.8 / 9.5 / 17.4 / 32.1 / 154 | 2.0 / 9.8 / 17.0 / 29.0 / 107 |
| opening-angle rate [rad/s] | 0.00 / 0.28 / 0.67 / 1.36 / 3.8 | 0.01 / 0.37 / 0.80 / 1.52 / 3.9 |

Unfiltered p99.9 speed is 1.4 / 1.1 m/s and maxima 43 / 9.9 m/s: the maxima are tracking jumps, not motion.
A pose-target controller sized for p99.9 needs about **0.8 m/s, 15 m/s^2, 4.7 rad/s, 32 rad/s^2** and a jaw
that moves 1.5 rad/s of recorded angle; the recorded stream needs a jump filter (speed > ~2 m/s).

## Jaw map (c)

The PD04-EG is a **rotary** jaw: each finger turns about an axis parallel to base_link `x` at `y = +-8 mm`,
`z = 0`, gear-coupled (8-tooth 0.8-module gears in the CAD), `q = 0` CAD maximum open, `q = 0.385773` pad
contact (dm25 URDF). Measured on the pad meshes (`analysis cad`):

| q [rad] | 0 | 0.048 | 0.096 | 0.145 | 0.193 | 0.241 | 0.289 | 0.338 | 0.386 |
|---|---|---|---|---|---|---|---|---|---|
| closest pad gap [mm] | 34.8 | 32.8 | 29.3 | 24.9 | 20.6 | 16.2 | 11.8 | 7.4 | 1.2 |
| at the TCP plane [mm] (`jaw.map`) | 70.6 | 62.1 | 53.6 | 43.6 | 35.1 | 26.7 | 18.2 | 9.7 | 1.2 |
| distal tip gap [mm] | 87.1 | 77.2 | 67.1 | 56.8 | 46.5 | 36.1 | 25.6 | 15.2 | 4.7 |

The pads meet tip-first (closest points at `z = 88.9 mm` at contact, the grasp point in the spec). The
camera's optical axis is CAD camera-link `+x`, 8.0 deg below base_link `+z`; equidistant with zero distortion
and fx 830 gives 132 x 75 deg (152 diagonal).

**Angle map: uncertain (a retraction).** A first check on two frames of one device suggested
`q = 0.386 + a` (a = 0 at contact). The quantitative fit across episodes does not support one map:

| device (camera K) | samples | best scale, offset | rms | scale 1.0 | scale 0.5 |
|---|---|---|---|---|---|
| R00207E left (calibrated) | 40 | 0.80, 0.35 | 15 px | 0.39, 23 px | 0.31, 30 px |
| R000153 right (calibrated) | 178 | 0.80, 0.41 | 4.6 px | 0.47, 19 px | 0.32, 27 px |
| R001348 right (calibrated) | 75 | (range too narrow) | 15 px | 0.47, 37 px | 0.31, 19 px |
| R00197E right (placeholder K) | 93 | 0.55, 0.33 | 18 px | 0.38, 65 px | 0.32, 20 px |

and the recorded ranges (session p1 -0.51 to -0.33, p99 -0.05 to +0.19, extremes -0.60 / +0.23) exceed one
finger's 0.386 rad, with the closed end differing by ~0.2 rad between devices. The spec carries
`q = 0.38 + 0.8 a` (offset +-0.05, scale 0.5-1.0) marked `uncertain`: the zero is per device and the
recorded angle may be the included angle between fingers. Under that map the p1 opening is a 75 mm tip gap
(32 mm closest gap) and the most open recorded angle extrapolates to a 100 mm tip gap: the card's "100 mm
stroke" matches the distal tip gap, not a parallel-jaw width.

## Start poses and table heights (d)

The board and table frames are not published, so the table is approximated by the lowest fingertip point
(base_link + (0, 0, 0.11) m) reached in each episode, in the gravity-aligned world. Medians of the 27
per-hand session medians (range over sessions in brackets):

- base_link starts **7.6 cm** (3.0-43 cm) above the episode's lowest fingertip; the fingertip 3.7 cm above it;
- pitched **23 deg** down (`+z` below horizontal; -11 to 40), roll -3 deg (-36 to 19);
- each episode spans 17 cm (11-55 cm) vertically; the world origin is 8.5 cm from base_link at frame 0.

A REALM start therefore puts each hand's base_link about 8 cm above the table top, jaw open, pointing forward
and 20-25 deg down, hands about 15-30 cm apart (pair sessions' median distance between the two hands' own
tracks is 14-66 cm, which is an upper bound since the two worlds are not registered). Absolute table height
is not in the data; the vendor's default scene uses a 0.80 m table with the board origin 0.15 m above it.

## Staged GPU commands (e) and what the framework must provide

Not run (GPU off). Inside one held L40S allocation (`srun --jobid <id> --overlap`), through
`scripts/run_apptainer.sh` with `REALM_DAIMON_VENDOR_ROOT` pointing at a TacClaw-Infinity checkout inside the
container. The framework's tools (umi-frame) take the export of this lane:

```sh
# host: one pair episode (2026-03-22_23-55 pair session, 207 frames) as a placement replay + its header
python -m tooling.handheld.daimon.export_replay --session <hf>/.../dag911262r00207e_dag911262r00197e_pair_0409_171506 \
    --episode 0 --out /data/handheld/dm_ep0.npz
# 1. spawn smoke, both engines
python -m tooling.handheld.smoke --robot UMI_dm_dataclaw --sim_preset physx --viz none
python -m tooling.handheld.smoke --robot UMI_dm_dataclaw --sim_preset newton --viz none
# 2. replay: each hand's own world dropped on the table, jumps filtered, each hand's unit (the header's replay_units)
python -m tooling.handheld.replay --robot UMI_dm_dataclaw --placement /data/handheld/dm_ep0.npz --worlds per_hand \
    --units left=DAG911262R00207E,right=DAG911262R00197E --table-height 0.80 --out /logs/handheld/dm_ep0_physx \
    --sim_preset physx --viz none
# 3. host, after: the rendered wrist frames (render_<side>.npz, video_time) against the recorded video at the same
#    times: the pad columns of tooling.handheld.daimon.overlay.orange_pad_columns on both, and the gripper mask
```

The host half was run end to end: the exported episode loads with `load_placement` and becomes (207, 14)
canonical actions through `placement_actions(robot, replay, "per_hand")` on the real `UMI_dm_dataclaw` profile,
every frame kept by the jump filter, each hand's lowest TCP on the table and its frame 0 at its spec start.

## Missing or inconsistent

- **Licences:** TacClaw-Infinity has no LICENSE (meshes/URDF internal only, referenced by path); RealMan's model
  there has its own `LICENSE.realman`; the data are CC BY-NC-SA 4.0, research only.
- **Frames:** `trajectory_quality_report.json` is not published, so `coordinate_frame` per episode cannot be read;
  the data are in a per-hand, per-episode, start-anchored gravity world, not the board frame the vendor replay
  tools require. The two hands of a pair are not co-registered. `calibration_status` exists per device only.
- **Camera:** no `distortion_coeffs` and no `imu_to_rgb_camera` anywhere, although the vendor tools require both
  for the equidistant model; 25 of 36 devices (including most right hands of pairs) publish only the
  placeholder K. Some sessions declare codec `mpeg4` in `info.json` while `info.json.bak` says `h264`.
- **Angle map:** per-device zero and unknown scale (above); the card calls it an "opening angle" without units
  or zero. The recorded closed end exceeds CAD contact by up to 0.2 rad on some devices.
- **Stroke and force:** card says 100 mm (TacClaw) and a reseller 0-100 mm; the CAD gives 34.8 mm closest gap and
  87.1 mm tip gap at q=0. No force or torque number anywhere (URDF `effort="0"`).
- **CAD vs DataClaw:** the CAD is the electric PD04-EG (DM-TacClaw class: body parts include an Ethernet socket),
  not the handheld: no handle, no stereo/IMU tracking module, differently shaped (grey in the CAD) pads, masses of the
  electric gripper (0.432 kg without the Tianji adapter). The bare PD04 URDF gives both fingers axis `-x` with a
  `0..0` limit; the dm25 URDF corrects the second to `+x` with mimic. The `daimon_tj_fx` URDFs keep the
  `+-60 deg` finger pre-rotation the guide calls wrong, and their "simple" collision boxes (base 0.09 x 0.07 x 0.06)
  are much smaller than the mesh (0.177 x 0.080 x 0.079).
- **Metadata:** 7 device ids are written `DAG91126R...` (one digit short) next to `DAG911262R...` (e.g.
  `DAG91126R001348` and `DAG911262R001348`), all of them uncalibrated.
- **PD04-EG vs DataClaw verdict:** same mechanism, finger layout and camera mount within a few pixels at the image
  bottom (the projected CAD pads land on the recorded pads), so the CAD is a usable kinematic and visual model of
  the DataClaw jaw and wrist view; it is not a dimensional, mass or pad-geometry match, and the TCP stroke number
  must come from the angle map, which is per device.
