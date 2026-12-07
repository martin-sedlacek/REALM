# Swappable grippers: history (2026)

Moved verbatim from [Grippers](../Grippers.md) on 2026-11-15: the Newton gripper work (parked since
2026-11-14) and the AIRoA-0 run log. The live page keeps the current PhysX setup, the Newton code paths
that remain, and how to run AIRoA-0.

## Newton

**Parked (maintainer, 2026-11-14): grippers run on PhysX + Kit only.** Newton gripper runs are unstable;
both env constructors refuse a gripper robot on Newton (`availability.require_gripper_engine`,
`NotImplementedError`). The notes below record the Newton work so far for when it is reopened.

PhysX + Kit RTX is the engine the grippers are validated and tuned on first; Newton is the second
engine (`--sim_preset newton`). A robot carrying a gripper runs MuJoCo-Warp at its gripper's
`newton_substeps` (8, 960 Hz on the 120 Hz rigs; every other robot keeps the engine's 4): at 4, held
objects lost pad contact while the arm accelerated and slid out of the jaws (below); at 8 the
`GRASP_BENCH` cubes 30 / 45 / 55 mm, cylinder 40 mm, soda can and sphere 40 mm are lifted, held and
shaken 6/6 with each gripper (at most 25 deg and 28 mm in the hand), and a 200 g cube slides 5 mm.
The history:

| Newton-only path | What it does | State |
|---|---|---|
| DC-motor jaws (`Gripper.motor`, Isaac Lab `DCMotorCfg`) | per jaw half the servo: kp, kv + back-EMF below saturation; torque-speed line from the stall torque (STS3215 2.94, XM430-W350 4.1 N m at 12 V) to zero at the no-load speed, capped at the firmware current limit (1.96 / 2.67 N m) | free stroke 0.22 / 0.24 s to 95 %, peak 4.67 / 4.78 rad/s against 4.72 / 4.82 no-load, no overshoot (YUBI `omakase_v5`: 0.14 s, 8.2 rad/s); `REALM_GRIPPER_MOTOR=implicit` restores the implicit drive |
| Jaw mimic as a joint equality (`Gripper.configure`) | the PhysX mimic authored on Newton too; main's `newton_eq_solref` stiffens it | jaws mirrored to 0 rad (without it 0.02-0.1 rad apart under load); `REALM_GRIPPER_MIMIC=0` drops it |
| Pad contact hook (`backend.newton_pad_contact`) | per-gripper `pad_solref`, `REALM_GRIPPER_PAD_SOLREF` / `REALM_GRIPPER_PAD_FRICTION` overrides on the condim-4 pad geoms | probe knobs; no gripper sets a value |

**Open problem: held objects slide out of the jaws during arm motion.** `tooling/bimanual/grippers/demo.py
--trace` on `GRASP_BENCH/pick_cube_45mm` (YAM, single arm): while held still each pad presses about
its nominal force (Specialist 11 N, YUBI 15 N, along the opening axis, no wedge component), but while
the arm accelerates the pad contacts drop out for several control steps (Specialist 0-1 N for 7 steps,
YUBI alternating 0 / 13 / 26 N) and the cube slides along the fingers: 2-4 mm at 41 g, 14-22 mm at
200 g, which then leaves the hand in a 5 cm shake. Ruled out, each by an A/B on the same objects:
the jaw equality, the grasp depth (12 / 22 mm from the tips), main's elliptic friction cones (pyramidal
impratio 1 as bad), the motor model (DC vs implicit), the pad contact time constant (0.004 vs 0.01 s).
Higher pad friction helps only a little (`REALM_GRIPPER_PAD_FRICTION`, 200 g cube, slide during the lift at
1.0 / 1.5 / 2.0 / 3.0: Specialist 19.7 / 16.3 / 16.3 / 14.9 mm, YUBI 13.9 / 13.7 / 12.9 / 12.6 mm; every
run drops the cube in the shake). A pad contact margin of 1 or 2 mm (`REALM_GRIPPER_PAD_MARGIN`) changed nothing. Eight substeps
fixed it (slide 5 mm, held through the shake), so that is the gripper profiles' setting.

## AIRoA-0 on YUBI (work in progress)

`--policy airoa0` (`realm/inference/bimanual/airoa0_client.py`) runs AIRoA-0's post-trained checkpoints
on `YAM_bimanual_yubi` through AIRoA's own policy server (openarm-pipeline `policy/airoa0_inference`,
HTTP `POST /infer`; served from the AIRoA-0 checkout, about 100 ms per query and 8.5 GiB on an L40S
beside the simulator). The client sends both wrist frames and the right tip's pose in the left tip's
frame with the two finger openings, puts each 20 Hz row of relative tip targets on the measured tips,
solves the arm joints by IK and resamples to 30 Hz. The tip is AIRoA's (0.088 m along `hand_root` x;
`hand_root` is D's z, y, -x, from the wrist camera's pose in both frames). Before the first query it
moves both arms to AIRoA's ready pose (their `READY_POSE` through their URDF: tips 0.1075 m above the
table, 0.117 m to either side, 32.7 deg down, 30 deg in), which reproduces their starting state to
0.1 mm. `tooling/bimanual/airoa0/tasks/orange_pyramid.yaml` scores the four-orange pyramid (a whole SimReady orange,
`orange/wholec01`). Four Newton runs, 0/8. Arm by arm with `REALM_A0_TRACE=1` (one line per query: the
motion asked of each tip, the tip pose, the IK residual): IK reaches every target to 0.5 mm, so the motion
is the policy's. From the ready pose it moves about 2 mm per query (5 mm/s), both tips backing off from
the oranges (x 0.20 to 0.12 m) and sinking to about 5 cm above the table, the fingers open throughout;
in an earlier run without the ready pose the right arm reached an orange, once with it between the jaws,
and the left arm's base drifted away. The server's stage-0 PA never advances. On PhysX, seven variants
(ready pose, tub and row scenes) gave 0/16, with the state within 0.07 standard deviations of the
checkpoint's translation statistics.

Post-training on simulated demonstrations is paused (2026-11-13) until AIRoA releases its datasets. Built
so far: `tooling/bimanual/airoa0/expert.py`, a scripted orange-pyramid expert planned in AIRoA's tip frame,
keeping an episode only if, after a 1 s settle with the arms away, the top orange still rests a layer up
over the base ones (judged from the poses: REALM's rubric latches once its stage has held, so a pyramid
that stood for its hold and then fell would count there). `tooling/bimanual/airoa0/dataset.py` converts its recordings to
LeRobot v3.0 at 20 Hz. AIRoA-0's post-training loader also needs an `anchor_key` adapter, not committed
yet: the loader stacks per-frame actions as they are, while the policy predicts each row relative to the
tip at the observation.

Public YUBI data (checked 2026-11-13):
- OmakaseAI/yubi_d1_v5_bimanual_20260622 is stock YUBI on a 7-joint D1 arm. It holds 187 episodes at
  30 Hz in joint space, with wrist views only and the video 4 frames behind the state. It serves the camera
  comparison above. OmakaseAI's YUBI end-effector pi05 checkpoints are public, but their datasets are not.
- LuteCorp/soft-yubi-100h (arXiv 2611.03779) is a handheld YUBI with 1.5x longer soft TPU fingertips that
  open to 90 deg, matched to their own R1 Lite / R1 Pro gripper. Its geometry and appearance are not YUBI's,
  and its tip lies 9.6 mm from AIRoA's (0.0784 m along `hand_root`, z along the approach). Not used.
- `tooling/bimanual/airoa0/openloop.py` feeds a LeRobot dataset of end-effector poses through the server and
  scores each chunk against the recorded motion.
