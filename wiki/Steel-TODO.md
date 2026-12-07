# Steel TODO — parked (2026-11-22)

**Parked until Newton and PhysX are done on main.** Steel (`--sim_preset steel`, Skild AI's Steel 0.2 solver in the
Newton path, container `realm-steel.sif`) is merged to main as an experimental, selectable engine. How it is set up
and its current options are on [Engines](Engines.md#steel). This page lists what is known to be short of Newton and
what to do when it is unparked.

## Where Steel stands (local main 1e6c723 / b9fae06)

- **Slices pass:** Default twin slice 18/18, V-SC + B-HOBJ 12/12, 0 objects off their support, nothing sunk,
  no non-finite bodies (runs `tmp/steel_port/runs/I_steel_*`, `J_steel_*`, `K_steel_default`). These are mostly
  hold-only cells: they show the scene is stable, **not** that a grasped object stays put in the hand.
- **Preset:** 24 PGS iterations; no velocity-limit rows on the gripper/passive joints (chosen from the robot
  config, arm limits kept); friction/restitution combine `max`; box-converted pad colliders with
  `pad_torsion_radius` 0.02.
- **Throughput** (64 DROID worlds): blind 430 env-steps/s vs Newton 914; render 254 vs 323. One-knob tuning found
  nothing that is ≥5 % faster without hurting the grip (table on [Engines](Engines.md#steel)).

## In-hand behaviour vs Newton (DROID hand probe, 4 envs)

| Case | Steel | Newton |
|---|---|---|
| Block centred, 50 g cube (99ebfc8) | 0.31–1.43° rotation in grip, 4/4 held, 64 N | 0.71–0.79°, 63.5 N |
| Bottle 2 cm off-centre (99ebfc8) | 0.67–1.10°, 4/4 held, 63–67 N | 0.16–0.36° |
| Block centred, 18.9 g cube (1e6c723, mass rule) | 1.94–3.20°, **1 of 4 dropped** | 0.21–1.08°, 4/4 held, 58–59 N |
| Object rise on lift | 0.132–0.133 m | 0.145–0.146 m |

- **Rotation:** roughly 1–3° more than Newton in the grip.
- **Sliding:** never measured directly. The object rises about 1.2 cm less than on Newton for the same arm motion:
  it either slips down during the lift or is grasped lower. Not separated yet.
- **Light-object drop:** found: the preset's gripper velocity-limit exemption also disabled the DROID gripper
  slew, so the Robotiq snapped shut and knocked the 18.9 g cube out (29/32 held on 1e6c723). Fix on branch
  `steel-fix` (6256c49, not merged); see "Light-object drop" below.
- **Off-centre rotation (earlier claim RETRACTED):** the 0.67–1.10° bottle figure in the table came from the
  snapping gripper. With a correctly slewing gripper (`steel-fix`) the 2 cm off-centre bottle turns 9.4° median /
  11.1° max in the grip (Newton 0.2–0.4°). This is real Steel behaviour; pad torsion shows no effect under friction
  patches (spin radius 0 / 0.02 / 0.05 m); open question to Skild.

## To do when unparked

1. **Slip measurement:** add the object's pose relative to the pads through the squeeze, lift and hold to
   `tooling/physics/hand_probe.py`; report slip (mm) and rotation per phase on Steel and Newton, same plans.
2. **Gripper slew fix, then off-centre rotation:** review and merge `steel-fix` (6256c49: Steel steps with its
   own copy of the velocity limits, so the gripper slew keeps its configured closing speed). The real remaining
   problem is then the ~9–11° off-centre rotation with a correctly closing gripper (torsion under friction
   patches; ask Skild). General fixes only, no per-object values.
3. **Grasp in the slices:** the acceptance slice should include cells that grasp and carry, not only holds.
4. **Rerun on the then-current main:** the material defaults (robot links / pads / ground mu 1.0, `max`) landed
   after the probe numbers above.
5. **Throughput:** substeps 2–3 nearly double speed but let the off-centre bottle turn 3.5–5°; revisit once the
   grip is right. Ask Skild about torsion under friction patches and their tuning order.

Lane log: `tmp/code-quality/lanes/steel-port.md`. Branch history: `steel-port` on origin.

## Light-object drop (diagnosis stopped when Steel was parked, 2026-11-22)

DROID hand probe, `put_green_block_into_bowl`, block centred, 16 envs per run (`tooling/physics/hand_probe.py
--num_envs 16`, `--object_mass` for the control), `realm-steel.sif`; runs `tmp/steel_port/runs/hand16/<tag>`.

| Tree / setting | Cube held | Rotation held, max (median) | Squeeze pad force, lowest L / R |
|---|---|---|---|
| 1e6c723 main, Steel as is (18.9 g) | 15/16 + 14/16 = **29/32** (9 % lost) | 2.5-3.1 deg (1.8-2.1) | 13.9 / 2.9 N; 14.6 / 0.0 N |
| same, cube forced to 50 g | 16/16 | 1.54 (1.29) | 30.1 / 29.6 N |
| Newton on 1e6c723 (18.9 g) | 16/16 | 1.17 (0.94) | 28.7 / 28.7 N |
| exemption on passive joints only | 16/16 | 3.52 (3.22) | 12.0 / 12.8 N (force halves again) |
| b9fae06 main (material defaults), Steel as is | 16/16 + 16/16 = 32/32 | 3.1-3.3 (1.9) | 27.9 / 29.2 N |
| branch `steel-fix` (fix below + b9fae06) | 16/16 + 16/16 = 32/32 | 2.0-2.7 (1.6-1.8) | 27.7 / 28.7 N |

- **Mechanism (found):** the preset wrote 1e6 into the model's `joint_velocity_limit` for the gripper DOFs. Isaac
  Lab's articulation data reads that array, and `DroidFranka`'s gripper slew takes its closing rate from
  `joint_vel_limits x dt`, so the slew was effectively off: the Robotiq snapped shut in under 5 control steps
  (finger_joint 0.786 rad at squeeze step 5 in a dropping env vs 0.565 in a holding one), struck the light cube and
  pushed it about 2 cm sideways. At 50 g, or with the material-default pads on b9fae06, the cube survives the strike
  (0 drops in 32), but the gripper still snaps shut on main.
- **Fix (not merged):** branch `steel-fix` commit `6256c49` steps Steel with a copy of the velocity limits (gripper
  DOFs exempt) swapped in for `solver.step` only; the model's array keeps the configured limits, so the slew works.
  Merged with b9fae06 as `38d531e`; `make check` passed on `03ceda1`.
- **Consequence for the bottle:** with the slew restored, the 2 cm off-centre bottle turns **9.4 deg median /
  11.1 max** in the grip again (16/16 held, ~60 N). Without the fix (snapping gripper) on b9fae06 it is 0.84 / 1.25.
  The 0.67-1.10 deg in the table above came from the snapping gripper, so the earlier "History" bullet was wrong (corrected above):
  the off-centre rotation is real Steel behaviour with a correctly closing gripper, and pad torsion shows no effect
  under friction patches (spin radius 0 / 0.02 / 0.05 m made no difference).
