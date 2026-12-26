# Known issues

This page lists the main limitations to keep in mind when interpreting REALM 1.5.0 results, and fixes
for common runtime failures. Container and cache issues are in
[Docker and Apptainer](Containers.md#troubleshooting).

## Limitations

| Area | Limitation |
| --- | --- |
| Comparability with 1.x | Simulator, assets, controllers, stages, and scoring differ from 1.x; do not pool results across versions ([Reproducibility](Reproducibility.md)) |
| Trained-policy baselines | This release was validated with scripted probes and references. `pi05_droid_jointpos` was only spot-checked at `Default` on 6 tasks (16 rollouts each, PhysX, seed 1234: `open_drawer` 1/16, `close_drawer` 14/16, `rotate_mug` 16/16, `rotate_marker` 2/16, `pick_spoon` 0/16, `pick_water_bottle` 14/16); full perturbation baselines for trained policies are not yet established |
| Newton backend (`--sim_preset newton`) | PhysX + Kit RTX gates this release; Newton + OVRTX is reported alongside it. Known Newton gaps: `put_banana_into_box` slips out of the 2F-85 grasp; `--deterministic` is unsupported for DROID (> 60 DoF); same-seed runs vary slightly in open gripper closure (`<= 7.6e-4`) and arm joints (`<= 6e-6 rad`); OVRTX frames are darker than Kit RTX and `V-LIGHT` scales lights/dome without Kit's ambient term |
| DROID robot model | Isaac Sim 6.2's `franka.usd` models links as point masses at joint origins with gravity disabled (`disable_gravity: true`), and keeps the Franka hand body (0.558 kg) under the Robotiq 2F-85. Joint control compensates the Coriolis term of the identified Panda model (`panda.xml`). Free gripper close speed is 166–170 mm/s (vs Robotiq's 20–150 mm/s spec) |
| `ee_absolute` after an unreachable target | Commanding a pose outside the arm's reach (~0.80–0.85 m straight ahead) saturates the arm against the joint-4 keep-out (0.3 rad from its limit). Subsequent Cartesian commands cannot recover until a joint-space move or episode reset. This matches the real DROID IK solver (`droid-dataset/droid`); joint mode is unaffected |
| Drawer tasks (`open_drawer`, `close_drawer`) | Neither engine applies the cabinet's unitless `physxJoint:jointFriction`, so drawers step with damping and velocity caps only. On `open_drawer`, slow pulls (0.02–0.028 m/s) reach `FULL` near steps 417–483 of the 500-step horizon, leaving little margin, and the end of the pull approaches joint 4's EE keep-out. Brushing the drawer can earn `CLOSE_JOINT_SMALL` (or `OPEN_JOINT_SMALL` on Newton), never success |
| Open gripper pressed into table (PhysX) | Driving open Robotiq fingers hard into a static surface can force `finger_joint` past its limits and trigger `PHYSICS_DIVERGED` (rollout is unscored and recorded under `sim_faults`) |
| Thin-floor receivers (PhysX) | Some thin perturbation receivers (notably `dishware_plastic_tray_a01` in `SB-VRB`) can still occasionally tunnel or fling dropped objects on PhysX; Newton is unaffected |
| Determinism & resume | On PhysX, scene reuse across waves is not bit-exact (pass `--fresh_scenes` for fresh builds per wave). Resuming regenerates the exact plan stream, while interrupted physics and policy state restart from the rollout start |
| Vectorized throughput | A wave runs until its last env finishes or hits `max_steps`; finished envs hold in place, reducing throughput when episode lengths vary widely |
| `smoke` preset | The Warp rasterizer draws the white desk dark grey and omits the robot from segmentation masks; use for plumbing checks only |

## Troubleshooting

| Symptom | Check / action |
| --- | --- |
| `NotImplementedError: ... parked and not implemented` | Task 8 or 9 (drawers) requested on a robot other than `DROID` |
| `UnsupportedCell` or refusal message | The (task, setting) cell is declared inapplicable; see [refused cells](Tasks-and-Perturbations.md#refused-cells) |
| Headless start fails | Pass `--viz none` |
| Kit start failures (`carb-RStringInternals`, hangs in `import carb`), slow first renders, Vulkan device lost | See [Docker and Apptainer](Containers.md#troubleshooting) |
| `[omni.rtx] GPU crash is detected` / `VkResult: ERROR_DEVICE_LOST` ~10 s after start on one GPU | Hardware fault on that specific GPU (`nvidia-smi --query-gpu=pci.bus_id`); move rendered jobs to another GPU |
| Recording run stops asking for `ffmpeg` | Install `ffmpeg` or `imageio_ffmpeg`, or pass `--no_record` |
| Job `COMPLETED` but output missing, or segfault / `Aborted (core dumped)` (exit 134) *after* verdict | Kit can exit 0 after an exception, or crash during teardown after writing artifacts. Always verify with `python -m realm check-run` |
| Policy connection timeout or `Errno 98: address already in use` | Verify server host/port and ensure concurrent jobs on one node use distinct ports |
| `Number of Newton contacts (N) exceeded MJWarp limit (M)` or `nefc overflow` | Contacts were dropped on that step; inspect `ncon_overflow_substeps` in the CSV ([Result columns](Result-Columns.md)) |
| Rollout stage is `PHYSICS_NAN`, `PHYSICS_DIVERGED`, or `BLANK_FRAMES` | A simulator fault ended the rollout; it is excluded from `binary_SR`/`task_progression` and counted under `sim_faults` in `summary.json` ([Result columns](Result-Columns.md#summary-and-simulator-faults)) |
| `--perf NAME was removed` or `REALM_RENDER_SCALE was removed` | Drop the retired flag; use `--res-2x` or `--full-res` for larger cameras ([CLI, engines, and presets](CLI-and-Engines.md)) |
| Asset download HTTP 429 | Export a Hugging Face token as `HF_TOKEN` and rerun the fetch |
| Old image or data paths | Rebuild the 1.5 image from `.docker/realm.def` / `.docker/realm.Dockerfile` and ensure `$REALM_DATA_PATH` contains `realm_assets/`; 1.x assets do not work |
| Short-run throughput looks poor | Scene build dominates short runs; benchmark across multiple waves per process |
