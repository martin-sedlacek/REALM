# Observations

This page lists what a policy receives each query: camera images, proprioception and the optional depth and
masks, and the sensor resolutions. Policy adapters then resize and rename these for their server
([Evaluating policies](Running-Evaluations.md#policy-adapters)).

```sh
python -u examples/02_evaluate.py ... --full-res          # native sensor sizes instead of the small defaults
python -u examples/02_evaluate.py ... --depth --segmentation
python -u examples/02_evaluate.py ... --multi-view        # DROID: add the second external camera
```

## DROID

`realm.environments.spec.Observation`, batched over the wave's environments:

| Field | Shape | Contents |
|---|---|---|
| `base_im` | [N, H, W, 3] uint8 | External camera `external_0` |
| `base_im_second` | [N, H, W, 3] uint8 or none | External camera `external_1`, with `--multi-view` |
| `wrist_im` | [N, H, W, 3] uint8 | Wrist camera (2.8 mm focal length, on the flange) |
| `joint_pos` | [N, 7] | Arm joint positions [rad] |
| `gripper` | [N] | Robotiq closure in `[0, 1]`, 0 = open |
| `ee_pos`, `ee_quat` | [N, 3], [N, 4] | End-effector position [m] and orientation (xyzw), base frame |
| `images_fresh` | bool | Whether the images were rendered on this step |
| `depth`, `masks`, `mask_labels` | per camera | With `--depth` / `--segmentation` (below) |

External camera poses come from the task's calibrated extrinsic keys; `V-VIEW` replaces them. Under `--multi-view`, `V-VIEW` may draw a different episode than the single-view plan of the same cell, because both views must show the task (a camera pair whose second camera does not is redrawn), so the two are not comparable frame for frame: 1 of the 10 twins at seed 1234 (`pick_spoon`), pinned by `tests/test_multi_view_plan.py`.

## Shared engine

| Robot | Cameras | Proprioception |
|---|---|---|
| G1D, G1 | `head_left` (and `head_right` with `BIMAN_HEAD_STEREO=1`, and for LBM), `left_wrist`, `right_wrist` | Arm joints and gripper opening per side; the waist on `G1D_waist` |
| G1_unitree | `head_left` on `d435_link` (no stereo), `left_wrist`, `right_wrist` | As G1 |
| YAM | `top` and one wrist camera per arm (D405 intrinsics) | Joints and gripper opening per arm |

The same `--depth` and `--segmentation` flags apply.

## Sensor resolutions

| Robot / camera | Default | `--full-res` |
|---|---|---|
| DROID external and wrist | 320 x 180 | 1280 x 720 |
| YAM top | 320 x 180 | 1280 x 720 |
| YAM wrists | 320 x 240 | 960 x 720 |
| G1D head and wrists | 320 x 240 | 640 x 480 |

Camera poses and fields of view are the same at both sizes; intrinsics are rescaled from the native calibration.
The resume identity records the resolution, so a run cannot resume at the other size. `REALM_FULL_RES=1` sets the
same for every entry point given no `full_res` (the CLI without `--full-res` / `--no-full-res`, `realm.eval.evaluate()`,
`eval_policy`). Whether a trained policy scores the same at
both sizes has not been measured.

## Depth and masks

| Flag | Output |
|---|---|
| `--depth` | float32 metres per pixel (`distance_to_image_plane`) |
| `--segmentation` | uint8 label indices with `mask_labels` (0 = background, then named objects and the robot) |

Both are observation-only: videos and trajectories store RGB, not depth or masks. The `smoke` preset's Warp
rasterizer leaves the robot out of the masks.

## No cameras

`--no_render` builds no cameras; image observations are zeros. It is for debugging physics and plumbing.
