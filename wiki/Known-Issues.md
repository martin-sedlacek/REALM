# Known issues

This page lists the main limitations, cache/first-run behaviour, and fixes for common runtime and
container failures.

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

## Caches and first-run compile times

- **Render shader cache (Kit / OVRTX):** The first render of a scene compiles shaders and materials;
  later runs reuse `/isaac-sim/kit/cache` (OVRTX keeps its datastore at
  `/isaac-sim/kit/cache/ovrtx_datastore`, overridable via `OVRTX_DATASTORE_CACHE_PATH`). A cold `V-BG`
  room compiles for **13–15 minutes on CPU** before its first frame (e.g. Hospital: ~880 s cold vs ~177 s
  warm). Under Apptainer on Slurm, each job uses a node-local copy of the cache by default; run `V-BG`
  cells once with `REALM_KIT_CACHE=shared` on a single allocation to warm the shared cache.
- **Newton CoACD collider cache:** Newton caches convex decompositions in `~/.cache/realm/colliders`
  (`REALM_COLLIDER_CACHE` overrides it). Cold decomposition across all task objects takes **4–7 minutes**
  on 8–16 CPUs (`REALM_COLLIDER_COACD_WORKERS`), vs ~28 s cached. Under Apptainer, host `$HOME` is bound
  so the cache is shared automatically.
- **Apptainer / Slurm temporary space:** Give every cluster job a real-disk `REALM_TMP_DIR` — Apptainer's
  default `tmpfs` overlay can be as small as 64 MiB, which fills during Kit/OVRTX startup.

## Troubleshooting

| Symptom | Check / action |
| --- | --- |
| `isaaclab` not found | Launch via `./scripts/run_docker.sh` or `./scripts/run_apptainer.sh` with plain `python` or `bash -c`, never `bash -lc` |
| Apptainer temporary-space error, or a `V-BG` cell stalls 30+ min logging `Failed to load OVTex ... rebuilding` | Set a real-disk per-job `REALM_TMP_DIR` and ensure `REALM_OVERLAY_DIR` / `OVRTX_DATASTORE_CACHE_PATH` are not on a tiny `tmpfs` or full disk |
| `V-BG` cell is silent for 15–40 min after `CUDA graph took` (CPU busy, GPU idle) | Cold shader/material compile; wait for it to finish or warm the shared cache with `REALM_KIT_CACHE=shared` |
| Kit dies at start with `Failed to create shared memory named carb-RStringInternals-<pid>` | Stale `/dev/shm` file from a reused PID; rerun |
| Every run on a node hangs in `import carb` | Delete stale `/dev/shm/sem.carbonite-sharedmemory` left by a killed Kit process |
| `NotImplementedError: ... parked and not implemented` | Task 8 or 9 (drawers) requested on a robot other than `DROID` |
| `UnsupportedCell` or refusal message | The (task, setting) cell is declared inapplicable; see [refused cells](Perturbations.md#refused-cells) |
| Headless start fails | Pass `--viz none` |
| `[omni.rtx] GPU crash is detected` / `VkResult: ERROR_DEVICE_LOST` ~10 s after start on one GPU | Hardware fault on that specific GPU (`nvidia-smi --query-gpu=pci.bus_id`); move rendered jobs to another GPU |
| Recording run stops asking for `ffmpeg` | Install `ffmpeg` or `imageio_ffmpeg`, or pass `--no_record` |
| Job `COMPLETED` but output missing, or segfault / `Aborted (core dumped)` (exit 134) *after* verdict | Kit can exit 0 after an exception, or crash during teardown after writing artifacts. Always verify with `python -m realm check-run` |
| Policy connection timeout or `Errno 98: address already in use` | Verify server host/port and ensure concurrent jobs on one node use distinct ports |
| `Number of Newton contacts (N) exceeded MJWarp limit (M)` or `nefc overflow` | Contacts were dropped on that step; inspect `ncon_overflow_substeps` in the CSV ([CSV report columns](Evaluating-Policies.md#csv-report-columns)) |
| Rollout stage is `PHYSICS_NAN`, `PHYSICS_DIVERGED`, or `BLANK_FRAMES` | A simulator fault ended the rollout; it is excluded from `binary_SR`/`task_progression` and counted under `sim_faults` in `summary.json` ([Summary and simulator faults](Evaluating-Policies.md#summary-and-simulator-faults)) |
| `--perf NAME was removed` or `REALM_RENDER_SCALE was removed` | Drop the retired flag; use `--full-res` for native camera sizes ([CLI, presets, and flags](Evaluating-Policies.md#cli-presets-and-flags)) |
| Asset download HTTP 429 | Export a Hugging Face token as `HF_TOKEN` and rerun the fetch |
| Old image or data paths | Rebuild the 1.5 image from `.docker/realm.def` / `.docker/realm.Dockerfile` and ensure `$REALM_DATA_PATH` contains `realm_assets/`; 1.x assets do not work |
| Short-run throughput looks poor | Scene build dominates short runs; benchmark across multiple waves per process |
