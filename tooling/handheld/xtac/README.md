# XTac-UMI-G1 (Xense Robotics): device lane

What the XTac-UMI-G1 handheld pair is in REALM: its model, the TacVerse conventions checked against
data, its calibration, and the real2sim analysis that runs without a GPU. The device spec is
[`realm/config/robots/handheld/xtac_umi_g1/spec.yaml`](../../../realm/config/robots/handheld/xtac_umi_g1/spec.yaml),
the `UMI_xtac_g1` profile in the framework's `realm.handheld/1` schema (`realm/robots/handheld/README.md`). Its
`extras.device` block (not read by the loader) keeps every value with its source, or a `missing` marker, and the
analysis results behind them; `python -m tooling.handheld.xtac.spec` checks that block's schema and that the
loader's blocks agree with it.

All tools run on the host (`uv run --locked python -m tooling.handheld.xtac.<tool> --help`). `XTAC_DATA` below
is any directory holding the downloads; no dataset bytes or meshes are in the repository.

| Tool | What it does |
|---|---|
| `analyze` | checks the TacVerse conventions on downloaded task directories; motion envelopes, start poses, metadata (JSON + markdown tables) |
| `cad` | measures the master URDF/meshes: frames, collision boxes, pad boxes, jaw gap vs finger angle, the recorded TCP on the body; `--check` diffs against the spec |
| `spec` | the spec's contract: sources on every number in `extras.device`, rotations, the frame identities (mirrored-v1, tracker x extrinsic = TCP, camera in TCP, REALM T, jaw curve), and the realm.handheld/1 blocks against them |
| `wrist_video` | the recorded wrist view: the fisheye image circle, per-opening mean images, a static-pixel occlusion estimate (needs `--with av`) |
| `silhouette` | projects the CAD gripper through the spec's camera mount and lens, and fits it to the recorded mean images (camera pose / lens / opening-map check without a GPU) |
| `export_replay` | one episode as a replay: body, TCP and REALM-TCP poses and the jaw per frame, plus wrist-video times (`.npz` + `.json`) |
| `compare_render` | a GPU replay's rendered wrist view against the recorded one: occlusion, outline shift, image circle |

Host tests: `tests/test_handheld_xtac.py` (fixtures only; in `make check`).

## Sources and licences

| Source | Revision | Licence | Used for |
|---|---|---|---|
| [XTac-UMI-Description](https://github.com/XenseRobotics-AI/XTac-UMI-Description) | `7ddf6d2` (tag v0.2.0) | MIT. The master meshes come from an Apache-2.0 Xense project and are relicensed MIT, with the Apache notice kept in `ros/taccap_master_description/LICENSES/` | URDF, meshes, frame docs, tracker datum |
| [TacCap-Gripper SDK](https://github.com/XenseRobotics-AI/TacCap-Gripper) | `56bcb1a` | Apache-2.0 | wrist lens model and reference intrinsics, encoder calibration semantics |
| TacVerse card ([ModelScope](https://www.modelscope.cn/datasets/XenseRobotics/TacVerse), same text on [HF](https://huggingface.co/datasets/TacVerse/TacVerse)) | read 2026-11-27 | CC BY-SA 4.0 | the conventions under test |
| [TacVerse Samples](https://www.modelscope.cn/datasets/XenseRobotics/TacVerse-Samples) | read 2026-11-27 | CC BY-SA 4.0 | the data: 13 head-view tasks, 131 episodes, 194 637 frames (meta + state parquet, 1.2 GB); wrist video of 3 tasks |

- **Licences.** The MIT licence would allow shipping the meshes with the notice. They are still referenced by path
  (`mesh.root_env` in the spec), as the framework schema asks, and stay out of git as binaries. If anything derived
  from TacVerse is distributed (for example per-frame poses), CC BY-SA 4.0 requires attribution and the same licence.
  The spec carries only summary statistics and the extrinsic constants.
- **Access.** The full TacVerse repositories on Hugging Face and ModelScope require a logged-in access application
  (HF `gated: auto`). They were not used, and no credentials were used. The Samples repository needs no application.
  The cluster copy (`.../ponimgeo/datasets/lbm_datasets/TacVerse`) is not readable from this account.
- **Subset.** The samples are all the head-view subset (`xtac-umi-g1`, 29-D). The base `taccap-g1` subset (20-D) was
  not available. Its layout is the first 20 values of the same vector, according to the card.

Reproduce the download (the `meta/`, `data/` and README files of every sample task, plus wrist videos of three tasks):

```sh
git clone https://github.com/XenseRobotics-AI/XTac-UMI-Description "$XTAC_DATA/XTac-UMI-Description"
# file list: https://modelscope.cn/api/v1/datasets/XenseRobotics/TacVerse-Samples/repo/tree?Revision=master&Root=/&Recursive=True&PageSize=500
# one file:  https://modelscope.cn/api/v1/datasets/XenseRobotics/TacVerse-Samples/repo?Revision=master&FilePath=<path>
```

## Device spec summary

- **Bodies.** One rigid body per hand, `<side>_base_link`. Its origin is at the centre of the shell's rear face.
  +Z is the tool axis, +Y points to the device's own left finger, and +X points to the finger-offset side (down in
  the standard grip). Two revolute fingers hinge about +X at (14.65, ∓19.95, 37) mm. The `<side>_right_joint`
  finger is driven over 0 to 0.5047 rad; the other finger mimics it with multiplier -1. The master URDF has
  visuals only: no collision and no inertial elements.
- **Collision.** Boxes measured from the mesh surfaces: the body, the PICO puck, each finger, and each finger's
  distal 15 mm pad. The finger boxes overlap by about 2 mm when closed, so finger-finger contact must be filtered.
  For contact fidelity, use hulls or a decomposition of the finger meshes.
- **Jaw.** `gripper.pos` = encoder angle / per-unit calibrated travel. The travel is 1.145 to 1.226 rad of encoder
  per unit, so the encoder is not on the finger hinge. The **opening to finger angle map is assumed linear**: only
  its endpoints are sourced. The CAD pad gap rises from 0 to **140.1 mm** at full open, almost linearly (0.278 m/rad).
- **TCP.** CAD (card definition): (36.575, 0, 189.42) mm, the closed fingertips' distal face. **As recorded**:
  T_body_tracker(URDF) x `tracker_to_ee` (dataset). That puts it at (44.15, +5.57, 184.98) mm on the right hand and
  (44.15, -4.44, 183.85) mm on the left, about 10 mm from the CAD point (see the inconsistencies below).
  The REALM TCP T used by the framework (midpoint of the pads) is (36.575, 0, 181.92) mm, with body axes.
- **Axes (mirrored-v1).** R_body_tcp = Ry(-90°) on the right (TCP +X = body +Z, +Y = body +Y, +Z = body -X) and
  Ry(-90°)·Rx(180°) on the left. The dataset's left `tracker_to_ee` is exactly the SDK's left extrinsic times Rx(180°).
- **Wrist camera.** Mounted at (-22.85, 0, 49.75) mm in the body, optical axis parallel to the tool axis, REP-103
  optical frame. That is 139.7 mm behind and 59.4 mm above the CAD TCP. 640x480, unrectified fisheye, OpenCV
  fisheye (Kannala-Brandt k1..k4) model. **Per-unit intrinsics are missing**: they live in each unit's firmware.
  The spec carries the SDK's 640x480 reference calibration (fx 213.03, fy 212.79, cx 321.40, cy 239.95, k =
  -0.0172, 0.0091, -0.0146, 0.0051), marked `reference`. Its field of view is 176° horizontal and 133° vertical.
- **Missing.** Force limit (the device is passive), masses and inertias, per-unit lens calibration, table height,
  camera latency.

## Results on the sample

Generated by `analyze` (full tables: `XTAC_DATA/analysis/xtac_analysis.md`):

```sh
uv run --locked python -m tooling.handheld.xtac.analyze --root "$XTAC_DATA/TacVerse-Samples" \
    --out "$XTAC_DATA/analysis/xtac_analysis.json" --markdown "$XTAC_DATA/analysis/xtac_analysis.md"
```

### (a) Conventions

| Claim (card) | Verdict on 13/13 tasks | Evidence |
|---|---|---|
| state 20 + 9 head values, the names in order | holds | `observation.state` / `action` names equal the card's layout (29-D everywhere) |
| 6D = first two **columns** of R, orthonormal, c3 = c1 x c2 | holds | max over all frames: \|\|c1\| - 1\|, \|\|c2\| - 1\|, \|c1·c2\| ≤ 7.7e-8; det(c1, c2, c1xc2) = 1. Column reading: the tool axis points away from the headset on 97-100 % of frames; row reading: 3-99 % (meaningless) |
| `action[t] == state[t+1]` | holds **exactly** | max \|diff\| = 0.0 within every episode |
| "at the last frame the action holds the final state" | **does not hold** | the last action differs from the last state by up to 3.9-12.1 mm per task, the size of a normal 30 Hz step: it is one more sample beyond the episode |
| `mirrored-v1` | holds | tag in every `info.json`. Right TCP +Z world-up component p50 0.72 to 0.99 (pooled 0.86, up on 99.5 % of frames); left p50 -0.73 to -0.99 (pooled -0.83, up on 0.0 % of frames). Right TCP +Y points left (p50 +0.48), left TCP +Y points right (p50 -0.70). Under the card's conversion (negate left r4..r6) both hands read Z-up (`same-axes-v0`) |
| gripper.pos in [0, 1], 0 closed | holds | min 0.0, max 1.0 on both hands; both ends reached (5.1k frames at 0, 7.8k at 1 over both hands, clamped by the SDK); p50 0.34 |
| 30 fps, timestamps from 0 | holds | \|dt - 1/30\| ≤ 7e-6 s, no frame gaps |
| world frame "set once per session" | **depends on the export** | The 3 v4 exports declare `world_frame: head_yaw_at_episode_start`: the head starts every episode at (0, 0, 0), heading std 0.5-0.9°. The 10 v3 exports: head start spread 1-22 cm, heading std 0.6-3.7°. No sample task has `sessions.json` |
| world axes X fwd / Y left / Z up, gravity-aligned | consistent | the left TCP is at larger world y than the right on 80 % of frames; hands start 0.2 m forward of the head and 0.47 m below it. Gravity alignment cannot be checked without an accelerometer stream |
| tracker confidence | always 1.0 | `observation.tracker_confidence` never drops on the sample, so no frames were excluded |

### (b) Motion envelopes (131 episodes, pooled; per hand)

Savitzky-Golay smoothed (9 frames, order 2), so that tracker noise does not dominate the accelerations.
Raw 30 Hz differences are given in the generated tables.

| | p50 | p95 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| linear speed L / R (m/s) | 0.036 / 0.040 | 0.146 / 0.151 | 0.243 / 0.217 | 0.429 / 0.319 | 0.593 / 0.501 |
| linear accel. L / R (m/s²) | 0.21 / 0.22 | 0.77 / 0.77 | 1.31 / 1.27 | 2.17 / 2.08 | 3.93 / 4.34 |
| angular speed L / R (rad/s) | 0.12 / 0.14 | 0.67 / 0.62 | 1.22 / 1.24 | 1.97 / 1.77 | 2.64 / 2.64 |
| angular accel. L / R (rad/s²) | 0.95 / 1.07 | 4.7 / 4.8 | 9.4 / 8.9 | 16.8 / 14.7 | 41.1 / 25.2 |
| opening rate L / R (1/s) | 0.009 / 0.008 | 0.38 / 0.41 | 0.69 / 0.83 | 1.14 / 1.46 | 1.81 / 2.48 |

Raw maxima: 0.75 m/s and 5.7 rad/s (L), 0.64 m/s and 3.8 rad/s (R). Raw accelerations are 3-5x the smoothed ones
at p99 (33 m/s² and 206 rad/s² max): that is noise, not motion. For the framework's controller limits, set them
above the smoothed p99.9 and maximum. Under the assumed linear map, the opening rate maximum of 2.48/s is about
0.35 m/s of pad gap.

### (c) Opening to jaw width

- **Sourced.** `gripper.pos` = encoder angle / that unit's travel (SDK `GripperPosition::to_position`). The
  per-unit travel is in `taccap_extrinsics.json#gripper_open_rad` (three gripper pairs: 1.1950/1.2264,
  1.1451/1.2092, 1.1743/1.1862 rad). The SDK documents 1.149-1.159 rad on its own units. Finger range 0 to
  0.5047 rad (URDF). CAD pad gap vs finger angle: an 11-point table in the spec (0 to 140.1 mm).
- **Not fittable from what is public.** The linkage from encoder shaft to finger hinge (2.3-2.4 rad of encoder
  per rad of finger) is not in the description repository, and the data records no jaw width. The spec therefore
  carries `finger = gripper.pos x 0.5047 rad` as **assumed**, with both endpoints sourced.
- **How it can be fitted.** The `silhouette` fit below is that measurement in image space. A growing shift across
  opening bins would mean the map is wrong; a constant shift is the camera. The linkage CAD, or wrist frames of a
  caliper at known widths, would settle it.

### (d) Start poses and table heights

| | left | right |
|---|---|---|
| start TCP, world (mean ± std, m) | (0.268, 0.216, -0.625) ± (0.08, 0.10, 0.15) | (0.283, -0.098, -0.636) ± (0.07, 0.10, 0.15) |
| start TCP minus head (m) | (0.192, 0.165, -0.469) | (0.206, -0.148, -0.480) |
| start tool-axis pitch below horizontal (p50) | 28° | 30° |
| start opening (p50) | 1.00 | 0.94 |
| lowest TCP per episode, world z p5 / p50 / p95 | -0.85 / -0.81 / -0.39 m | -0.85 / -0.80 / -0.39 m |
| lowest TCP per episode below the head start (p50) | 0.63 m | 0.62 m |

The v4 exports' collection gate (`initial_pose_bounds`, world at the head) is x 0.1-0.5, |y| 0.05-0.4 and z -0.7 to
-0.3 m per hand. The recorded TCP-minus-head workspace spans x -0.07 to 0.51 m, y -0.28 to 0.39 m and z -0.67 to
-0.18 m. Per task, the lowest TCP z (a table-top upper bound wherever the fingertips touch it) ranges from -0.47 m
(insert-rubber-stopper) to -0.85 m. **There is no floor reference**, so absolute table heights are missing. Only
the head-to-table drop (about 0.62 m) is in the data.

### Wrist view (host, from the recorded video)

```sh
uv run --locked --with av python -m tooling.handheld.xtac.wrist_video --side right \
    --task "$XTAC_DATA/TacVerse-Samples/xtac-umi-g1/xtac-umi-g1-insert-rubber-stopper" \
    --task "$XTAC_DATA/TacVerse-Samples/xtac-umi-g1/xtac-umi-g1-stack-three-blocks" \
    --task "$XTAC_DATA/TacVerse-Samples/xtac-umi-g1/xtac-umi-g1-clean-blackboard" \
    --stride 2 --out "$XTAC_DATA/analysis/wrist_right.json" --npz "$XTAC_DATA/analysis/wrist_right_means.npz"
uv run --locked python -m tooling.handheld.xtac.silhouette --side right \
    --description "$XTAC_DATA/XTac-UMI-Description" --means "$XTAC_DATA/analysis/wrist_right_means.npz" \
    --out "$XTAC_DATA/analysis/silhouette_right.json" --image-dir "$XTAC_DATA/analysis/wrist_png"
```

**Image circle** (fitted to the lit/dark edge in the gripper-free upper half; each hand pools the two units
used across the three tasks): right (318.6, 232.3) px, r 334.1 px; left (319.8, 210.3) px, r 323.6 px. With the reference lens, r = 334 px is a
half-angle of about 91°, so the circle field of view is about 182°. The left and right centres differ by 22 px
vertically: the per-unit principal points are not the shared reference.

**Occlusion, static-pixel estimate (`wrist_video`): unreliable.** Within one task a plain table is as static as
the jaws, and the lighting on the jaws varies. The finger and scene pixel stds overlap (12-22 vs 13-31 luma levels).
The per-bin and consensus fractions (1.6 % / 3.5 % of the circle) are therefore lower bounds only.

**CAD silhouette fit (`silhouette`)**: the two finger links, posed by the assumed opening map, are projected
through the spec's mount and the reference lens. They match the recorded jaws once shifted by a nearly constant
offset:

| hand | best shift (du, dv) median | spread over bins | outline-to-edge distance at 0 / after the shift | predicted jaw occlusion (of the circle) |
|---|---|---|---|---|
| right (9 bins, 0.1-1.0) | (-5, +19) px | 3 / 12 px | 9.4-12.5 / 2.5-6.7 px | 13.2 % (pos 0.15) to 11.6 % (pos 0.95) |
| left (10 bins, 0-1.0) | (+1.5, +22) px | 18 / 13 px | 8.6-15.9 / 3.2-9.6 px | 13.6 % (pos 0.05) to 11.6 % (pos 0.95) |

- **Reading.** The predicted jaws sit about 20 px higher in the image than recorded, on both hands, and the shift
  barely changes with the opening. The CAD camera mount, or the reference cy, is off by the equivalent of about
  5° of pitch towards the fingers (20 px / 213 px per rad), or cy is about 20 px larger on these units. Either fits
  the SDK's warning that principal points drift per unit.
- **Opening map.** The near-constant shift on the right does not contradict the assumed linear opening map at the
  ~10 px level. The left shift grows from +20 to +32 px at full open, which could be a weak sign of non-linearity.
- **Target for the rendered comparison.** The jaws occlude about 12-14 % of the image circle. The shell is not
  visible in the recordings: projected, its bezel lands across the whole frame, so it is left out (`--with-shell`
  shows it).

## (e) Staged GPU commands (not run: no GPU in this lane)

The framework's replay (`tooling.handheld.replay`, umi-frame) drives this lane's export. Run inside a held L40S
allocation, never an H200 training job:

```sh
# 0. host: the placement replay (t, <side>_T_in_world, <side>_finger_angle, <side>_opening [m], <side>_video_time,
#    plus body/TCP poses, gripper.pos and the head); read by tooling.handheld.trajectory.load_placement
uv run --locked python -m tooling.handheld.xtac.export_replay \
    --task "$XTAC_DATA/TacVerse-Samples/xtac-umi-g1/xtac-umi-g1-stack-three-blocks" --episode 0 \
    --out "$XTAC_DATA/analysis/replay_stack-three-blocks_ep0.npz"

# 1. GPU: replay the recorded TCP + opening in one shared world (the lowest TCP on the table top), both wrist
#    cameras rendered at the recorded times; writes render_<side>.npz (rgb, gripper_mask, opening [m], video_time)
srun --jobid "$ALLOC" --overlap env REALM_XTAC_DESCRIPTION="$XTAC_DATA/XTac-UMI-Description" \
    scripts/run_apptainer.sh python -m tooling.handheld.replay --robot UMI_xtac_g1 \
    --placement "$XTAC_DATA/analysis/replay_stack-three-blocks_ep0.npz" --worlds shared --table-height 0.75 \
    --out "$XTAC_DATA/analysis/render_stack-three-blocks_ep0" --sim_preset physx --viz none

# 2. host: rendered vs recorded wrist view (occlusion, camera pose / FOV via outline shift, image circle)
for s in left right; do
  uv run --locked python -m tooling.handheld.xtac.compare_render --side $s \
      --render "$XTAC_DATA/analysis/render_stack-three-blocks_ep0/render_$s.npz" \
      --means "$XTAC_DATA/analysis/wrist_${s}_means.npz" --out "$XTAC_DATA/analysis/compare_$s.json" \
      --image-dir "$XTAC_DATA/analysis/wrist_png"
done
```

The same with `--sim_preset newton`. The framework's spawn smoke (`python -m tooling.handheld.smoke --robot
UMI_xtac_g1`) comes first. The meshes must be visible inside the container at `REALM_XTAC_DESCRIPTION` (bind the
clone).

Owed acceptance:

1. **Replay.** The rendered TCP tracks `<side>_T_in_world` within the alignment bar (EE < 1 cm, < 1°) over the
   episode, with no controller clipping (the spec's controller limits are above the recorded envelopes in (b)).
2. **Wrist view.** The rendered gripper outline needs the same shift as the `silhouette` host fit, about (0, +20) px
   with the same lens and mount. Rendered occlusion is within ±2 % of the CAD projection per opening bin, and the
   rendered image circle is within ±5 px of the recorded one.

## The realm.handheld/1 spec

`spec.yaml` loads with `realm.robots.handheld.spec.load_spec("xtac_umi_g1")`, and `HandheldRobot` builds:

| Key | Value | Status |
|---|---|---|
| `sides.<side>` | each hand's own URDF; links `base_link`, `left_finger` (`<side>_left_link`, +Y), `right_finger` (`<side>_right_link`, -Y, driven); joints `left_finger_joint` / `right_finger_joint` about body +X | CAD |
| collision | body box, PICO puck mesh (hull), each finger's mesh (hull) and its 15 mm pad box; mesh `size` = 2 x max \|vertex\| per axis | derived |
| `tcp` | REALM T, the pad midpoint (0.036575, 0, 0.181924), body axes | derived |
| `jaw.map` | the 11-point CAD pad gap vs finger angle, `map_status: derived` | derived |
| `dataset` | `rotation: rot6d`, `head: true` (29-D), per-side `tcp_rotation`/`tcp_offset`, world = O | measured / derived |
| `dataset.opening_angle` | finger `right`, scale 0.50475, `status: assumed` | assumed |
| `wrist_camera` | mount (-0.02285, 0, 0.04975), Rz(-90°); `opencv_fisheye` with the SDK 640x480 reference; `circle_fov_deg` 182 | reference |
| `controller` | position 1.0 m/s, 10 m/s²; rotation 6 rad/s, 90 rad/s² (above the raw maxima and p99.9); 4 Hz, critical | REALM choice |
| `embodiment.head_camera` | REALM-chosen pinhole on the dataset head: 640x480, hfov 90°, 60° pitch down | REALM choice |
| `embodiment` | O = the headset at the episode start, torso 1.37 m over the floor (table 0.75 m + the recorded 0.62 m drop); start poses from the recorded mean, 29° pitch; start opening 0.136 m | REALM choice (`extras.realm_choices`) |
| mass, com, inertia, force limit, latency | `{missing: ...}`: the framework's `defaults.yaml` fills them (`status: proposed`) | missing |

Still open:

1. **The head camera is REALM's choice, not the device's.** The dataset's head frame is +X gaze, +Y left, +Z up:
   the hands' midpoint lies along head +X on 99 % of samples, so `dataset.head_rotation` is set. The only recorded
   head intrinsics are the PICO's: a fisheye (`equiDis62`) flagged `raw_coordinate_scale_unknown`, at 1280x960
   against the recorded 640x480. They are not a defensible calibrated pinhole. So `embodiment.head_camera` is
   `source: realm_choice`, `mount: dataset_head`: a 640x480 pinhole with a 90° horizontal FOV (73.7° vertical), at
   the head's start, gazing 60° below horizontal (the recorded gaze is about 70° down). Projected, the start TCPs land
   at (211, 280) / (416, 275) px. The table top from 0.15 to 0.65 m ahead and ±0.4 m wide is in frame; the test
   `test_the_realm_chosen_head_camera_sees_the_table_and_both_hands` checks this. It registers as `head_left`, so
   the twins can plan. A policy trained on the recorded PICO view will still see a different image.
2. **Singularity margin.** The opening axis' angle from vertical over all sample frames is min 1.44°, p0.1 4.15°,
   p1 31°. A few frames come within a few degrees of the chain singularity.
3. **Assumed values.** The opening map's linearity, the reference (not per-unit) lens, and the framework defaults
   for the missing values.

## Missing and inconsistent

Licences and access:

- The full TacVerse requires a login and an access application on both hubs; the samples do not.
- The cluster copy is unreadable.
- The base 20-D `taccap-g1` subset was not sampled.

Calibration gaps:

- **Wrist intrinsics.** Per-unit values are absent from the dataset `meta/`; only the wrist camera serials are
  recorded. The SDK reference is approximate: the SDK documents principal points up to 39 px off on single units,
  and the recorded image-circle centres differ between the two sample units (cy 232 vs 210 px).
- **Mass and inertia** of the master: absent.
- **Grip force**: absent (passive device; the tactile `force_resultant` is in SDK sensor units).
- **Encoder-to-finger linkage**: absent, so the opening map is assumed linear.
- **Camera latency**: absent. The devices file records camera-to-row alignment offsets of ±16 ms, which is not
  latency.

CAD vs data:

- **The recorded TCP is not the CAD TCP.** The dataset's `tracker_to_ee` differs from the SDK/description
  constant by (4.548, 0.800, 9.314) mm in the tracker frame, with the rotation identical. That places the
  recorded TCP 7.6 mm towards the finger-offset side (+X body), 5.6 / 4.4 mm sideways and 4.4 / 5.6 mm short of
  the CAD fingertip face. The same delta is applied to both hands, not mirrored, so the two recorded TCPs are not
  mirror images.
- One `tracker_to_ee` serves every sample episode and six different tracker serials (`version: 1`, `poses_are_ee: true`):
  a design constant, not a per-unit calibration.
- The dataset's `tracker_mount_revision: optical-v1` is not mentioned in the description repository.
- The 640x480 wrist stream is the SDK's VGA crop. The SDK's default is now 1920x1080, a different crop, so the
  intrinsics cannot be rescaled.
- The left and right master shells are not mirror images along x. The right shell reaches x = +38.4 mm (towards
  the fingers), the left only +23.6 mm, and the small `link4` part sits at different places on the two. The body
  collision boxes differ accordingly.

Card vs data:

- The last action is not the final state.
- The world frame is anchored per episode at the head on v4 exports, not per session.
- `sessions.json` is absent on every sample task.
- `hardware.json` has empty `epochs` on 10 tasks and is absent on 3.
- `xumi_collection_devices.json` marks 24 of the v3 sample episodes `legacy` with no camera or gripper serials.
