# Simulator faults and metrics

This page explains what a report row measures besides success: motion metrics, collision and failure counts, the
verdicts that mark a rollout the simulator broke, and the cell summary. Every column is listed in
[Result columns](Result-Columns.md). Both engines write rows through `realm.metrics.result_row`; a value that
cannot be measured is blank, never zero.

## Success

| Column | Meaning |
|---|---|
| `binary_SR` | 1.0 when every stage of the ladder held |
| `task_progression` | Fraction of the ladder's stages reached |
| `task_progression_timestamps` | Control step at which each stage was reached |
| `stage` | First stage not reached, `SUCCESS`, or a fault verdict (below) |

## Simulator faults

Three `stage` verdicts end one environment early because the simulator, not the policy, broke it. The rest of the
wave continues.

| Verdict | Trigger |
|---|---|
| `PHYSICS_NAN` | The world went non-finite, or a pose read was unusable |
| `PHYSICS_DIVERGED` | The state is finite but impossible (`realm/sim/divergence.py`): a robot link or movable task object farther than 25 m from its env origin (`sim_fault_reason` = `distance`), or an arm joint faster than 5x its velocity limit (`joint_speed`; gripper and hand joints are not judged) |
| `BLANK_FRAMES` | An environment's views stayed blank (all views, or one while the others render) for 2.0 s of sim time and at least 2 captures in a row (`BLANK_FRAMES_S` in `realm/environments/ladder.py`) |

An environment that ends `PHYSICS_NAN` or `PHYSICS_DIVERGED` is parked until the next reset: its movable objects
return to their last valid poses at rest and the robot to its episode-start joints, so it cannot disturb the other
environments' renders. When every environment's views are blank in one capture, the renderer itself failed and the
run stops with `BlankFrameError`.

A fault row counts as a rollout that did not succeed in every statistic (decided 2026-11-22). The cell summary also tallies faults under
`sim_faults` (`{"PHYSICS_NAN": n, ...}`; the key appears only when there are such rows).

The thresholds come from every recording on disk: clean bodies stayed within 1.77 m and clean arm joints within
2.46x their limit, while every blown-up environment went beyond both bounds ([Status](Status.md#simulator-faults-p1f-2026-11-18)).
The 5x bound is measured on DROID only.

## Motion metrics

| Columns | Definition |
|---|---|
| `joint_vel_var`, `joint_acc_var`, `joint_jerk`, `joint_path_length`, `cart_path_length`, `cart_jerk` | The REALM 1.x measures: forward differences divided by the control period; jerk is the mean jerk-vector norm, path length sums displacement norms, variance averages per-joint variance x sample count. They depend on episode length |
| `joint_isj`, `ee_isj` | Integrated squared jerk from central differences, not normalised by duration |
| `joint_sparc_mean`, `ee_sparc` | SPARC smoothness of the speed spectrum (10 Hz cutoff, 0.05 amplitude threshold); NaN for a stationary profile |
| `joint_rmse_mean` | Per-joint RMS error between command t and state t+1, averaged; blank for DROID Cartesian control |
| `ee_speed_max`, `ee_speed_mean` | End-effector speeds |

Joint metrics exclude the grippers. DROID uses its 15 Hz control period; shared robots use their own rate. DROID
Cartesian metrics use the end-effector position; the shared engine concatenates one finger-link position per hand,
so its Cartesian values do not compare across robots.

## Contacts and failures

| Columns | Definition |
|---|---|
| `collisions_self`, `collisions_env` | Contact onsets (rising edges) while the episode is active. Main object and target are excluded from environment collisions; room scenery and resting support contacts do not count |
| `env_contact_force_peak`, `env_contact_impulse` | The force behind `collisions_env`, so a press reads as hard as it is: the largest robot-link contact force [N] with anything but the robot and the task objects (DROID: net link force not explained by main, target or self contact, root link excluded; shared robots: the larger of the filtered obstacle columns and, on Newton, the unexplained net force), its episode peak and its sum over active control steps times the control period [N s]. Sampled at control steps (the sensor's last substep), so a short spike between samples is missed. Empty without collision sensors. Same sensors on PhysX and Newton |
| `object_drops` | Grasp lost while the object is not placed |
| `main_out_of_scene` | Main object ends more than 5 cm below the support top (or below its start height, if that is lower) |
| `main_tipped` | Main object's up axis ends more than 60 deg from its start |
| `distractors_moved` | Distractors displaced more than 2 cm in the table plane |

Failure flags compare the terminal with the initial state; each slot's terminal snapshot freezes when it finishes.

## Cell summary

`reports/<task>_<setting>.summary.json` holds the rollout count, successes and success rate, the equal-tailed 95%
Beta(k+1, n−k+1) credible interval, mean progression, mean progression of failed rollouts (`score_fail`), means of
the finite numeric columns, and `sim_faults` when present. An empty cell has no rate or interval.
