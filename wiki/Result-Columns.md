# Result columns

This page lists the columns of `reports/<task>_<setting>.csv`, one row per rollout, in file order. Both engines
write them through `realm.results.metrics.result_row` (`RESULT_COLUMNS`); unmeasurable values are blank.

<!-- BEGIN GENERATED: report-columns -->
| Column | Meaning |
| --- | --- |
| `run_id` | rollout identifier within the cell |
| `task` | task name |
| `perturbation` | setting name (`Default`, `V-AUG`, ...) |
| `instruction` | the instruction the policy received, after semantic settings |
| `model` | `--model_type` |
| `robot` | robot profile |
| `real2sim` | always `Simulated` |
| `env` | always `REALM` |
| `binary_SR` | 1.0 when every stage of the ladder held, else 0.0; blank when the simulator ended the rollout (`stage` `PHYSICS_NAN`, `PHYSICS_DIVERGED` or `BLANK_FRAMES`): such a rollout is not scored |
| `task_progression` | fraction of the ladder's stages reached; blank when the simulator ended the rollout |
| `task_progression_timestamps` | control step at which each stage was first reached |
| `stage` | first stage not reached, `SUCCESS`, or a simulator-fault verdict |
| `steps` | control steps recorded |
| `joint_vel_var` | joint velocity variance (forward differences; duration-dependent) |
| `joint_acc_var` | joint acceleration variance (forward differences; duration-dependent) |
| `joint_jerk` | mean joint jerk-vector norm (forward differences) |
| `joint_path_length` | summed joint displacement norms |
| `joint_isj` | integrated squared joint jerk (central differences, not normalised by duration) |
| `joint_sparc_mean` | per-joint SPARC smoothness, averaged |
| `joint_rmse_mean` | per-joint RMS error of command t against state t+1, averaged (blank for DROID Cartesian control) |
| `cart_path_length` | end-effector path length |
| `cart_jerk` | mean end-effector jerk norm (forward differences) |
| `ee_isj` | integrated squared end-effector jerk |
| `ee_sparc` | SPARC of the end-effector speed profile |
| `ee_speed_max` | maximum end-effector speed |
| `ee_speed_mean` | mean end-effector speed |
| `collisions_self` | robot self-contact onsets while the episode is active |
| `collisions_env` | robot contact onsets with the table, ground and props (main and target excluded) |
| `env_contact_force_peak` | largest robot contact force [N] with the table, ground and props (the force `collisions_env` thresholds; largest over robot links, sampled at control steps); empty without collision sensors |
| `env_contact_impulse` | that force summed over the episode's control steps times the control period [N s] |
| `object_drops` | grasp losses while the object is not placed; a loss counts after the grasp reads false for 3 control steps in a row |
| `main_out_of_scene` | main object ends more than 5 cm below the support top (or below its start, if that is lower) |
| `main_tipped` | main object's up axis ends tilted more than 60 deg |
| `distractors_moved` | distractors displaced more than 2 cm in the table plane |
| `ncon_peak` | largest MuJoCo-Warp contact count, all worlds of the wave |
| `ncon_overflow_substeps` | substeps of the wave with more contacts than nconmax |
<!-- END GENERATED: report-columns -->

## Summary and simulator faults

Each cell also writes `reports/<task>_<setting>.summary.json` with the cell's success rate, credible
interval, `rollouts` (count of scored rollouts), and `sim_faults`.

If the simulator terminates a rollout due to `PHYSICS_NAN`, `PHYSICS_DIVERGED` (runaway joint speeds),
or `BLANK_FRAMES` (renderer produced black/empty frames), `stage` records that fault, `binary_SR` and
`task_progression` are left blank, and the rollout is excluded from the cell's score statistics (unless
the task had already succeeded before the fault).

**`not_applicable` cells.** Besides `ready` and `refused`, a (task, setting) cell of the DROID matrix
and of the release table can be `not_applicable`: a declared cell whose plan reproduces
Default's, so the setting changes nothing in that scene (for example `close_drawer` under `V-VIEW`, whose one camera
pair is the pinned default pair). It runs no rollout of its own, is never a pass, and is counted separately from
passes, failures and refusals.
