# R3.7 controller model vs simulated arm (host half)

Gate R3.7 of the [release plan](../REALM-1.5-Release-Plan.md), ledger row in [REALM-1.5-Release](../REALM-1.5-Release.md). Generated; do not edit by hand:

```sh
uv run --locked --with usd-core==26.11 python -m tooling.robots.inertial_compare report --engine-dump <dumps> --out wiki/r15/controller-model.md
```

Asset: `$REALM_ASSET_ROOT/nucleus/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd` (sha256 `30b61a10c470d063...`, the hash `realm/robots/occupancy/franka__Robotiq_2F_85.json` was measured on), variant Gripper=Robotiq_2F_85. DROID's robot definition (`realm/robots/definitions/droid.yaml`) loads `${ISAAC_NUCLEUS_DIR}/Robots/FrankaRobotics/FrankaPanda/franka.usd`; the container sets `REALM_NUCLEUS_DIR=$REALM_ASSET_ROOT/nucleus/Isaac` (`.docker/realm-entrypoint.sh`), the mirror `realm.assets.nucleus` fetches from the Isaac 6.2 asset release. Controller model: `realm/robots/robot_ik/franka/panda.xml` through `droid_control.panda_chain()`. franka_ros: frankarobotics/franka_ros develop@ddd2fffd9d, franka_description/robots/common/inertial.yaml (Apache-2.0). Method and tests: `tooling/robots/inertial_compare.py`, `tests/test_inertial_compare.py`, with pxr and the asset `tests/test_inertial_compare_usd.py`.

## Verdict

- **link5 CoM x in the simulated arm: 0 m** (authored CoM (+0.0000, +0.0000, +0.0000)). The USD authors the centre of mass of every Franka link at the link origin, so the simulated arm has *neither* sign: panda.xml says +1.1953e-02, franka_ros -1.1953e-02. Both engines report the same (read-back below).
- **The simulated Franka links are point masses on the joint axes.** Every link's authored inertia is under 3e-06 kg m^2 (the identified model's principal moments are 1e-3 to 0.7 kg m^2), and the masses are not Gaz et al.'s (table). Neither panda.xml nor franka_ros describes the robot the engine steps.
- **Coriolis along the real episodes:** panda.xml vs the USD arm up to 0.171 N m (j3), franka_ros vs the USD arm up to 0.196 N m (j3), panda.xml vs franka_ros (the sign alone) up to 0.0272 N m (j4); the term itself reaches 1.15 N m. The sign is the smaller question; whichever sign is chosen, the compensated term does not describe the simulated arm. The term is applied in joint control only (`realm/robots/droid_franka.py`: `compensate=not ee_control`); ee_absolute and ee_delta do not use the model at all.
- **Kinematics agree.** The USD's rest-pose link frames equal panda_chain's to 4.4e-16 (rotation entries) / 1.2e-04 mm; every arm joint turns about its link's +z (deviation 2.2e-16). Every torque difference below is the inertials'.
- **Gravity is off for the robot in simulation** (`disable_gravity: true` in droid.yaml), so the gravity table is what a gravity-on run or the real robot's model would need, not a simulated error.

## Links: mass and centre of mass (link frame, m)

Each body alone in its own frame, then the welded panda_link7 the Coriolis term uses: panda.xml's and franka_ros's link7 + the Franka hand (0.73 kg); the USD's link7 + panda_hand + the nine Robotiq bodies (fingers open, REALM's 18.2 mm mount), in the link7 frame.

| Link | mass panda.xml | mass franka_ros | mass USD | CoM panda.xml | CoM franka_ros | CoM USD |
|---|---|---|---|---|---|---|
| panda_link1 | 4.9707 | 4.9707 | 2.3600 | (+0.0039, +0.0021, -0.0476) | (+0.0039, +0.0021, -0.0476) | (+0.0000, +0.0000, +0.0000) |
| panda_link2 | 0.6469 | 0.6469 | 2.3795 | (-0.0031, -0.0287, +0.0035) | (-0.0031, -0.0287, +0.0035) | (+0.0000, +0.0000, +0.0000) |
| panda_link3 | 3.2286 | 3.2286 | 2.6499 | (+0.0275, +0.0393, -0.0665) | (+0.0275, +0.0393, -0.0665) | (+0.0000, +0.0000, +0.0000) |
| panda_link4 | 3.5879 | 3.5879 | 2.6948 | (-0.0532, +0.1044, +0.0275) | (-0.0532, +0.1044, +0.0275) | (+0.0000, +0.0000, +0.0000) |
| panda_link5 | 1.2259 | 1.2259 | 2.9813 | (+0.0120, +0.0411, -0.0384) | (-0.0120, +0.0411, -0.0384) | (+0.0000, +0.0000, +0.0000) |
| panda_link6 | 1.6666 | 1.6666 | 1.1286 | (+0.0601, -0.0141, -0.0105) | (+0.0601, -0.0141, -0.0105) | (+0.0000, +0.0000, +0.0000) |
| panda_link7 | 0.7355 | 0.7355 | 0.4053 | (+0.0105, -0.0043, +0.0616) | (+0.0105, -0.0043, +0.0616) | (+0.0000, +0.0000, +0.0000) |
| panda_hand | 0.7300 | 0.7300 | 0.5583 | (-0.0100, +0.0000, +0.0300) | (-0.0100, +0.0000, +0.0300) | (+0.0000, +0.0000, +0.0000) |
| panda_link7 welded (Coriolis model) | 1.4655 | 1.4655 | 1.8105 | (+0.0018, +0.0014, +0.0992) | (+0.0018, +0.0014, +0.0992) | (-0.0000, +0.0000, +0.1136) |

## Links: inertia (kg m^2)

Principal moments, ascending, of the tensor about the CoM (frame-independent). The USD columns are its authored `diagonalInertia` and `principalAxes` (wxyz; unauthored = identity). panda.xml writes a full tensor (`fullinertia`; the hand `diaginertia`), franka_ros the six tensor entries.

| Link | panda.xml | franka_ros | USD | USD diagonalInertia | USD principalAxes |
|---|---|---|---|---|---|
| panda_link1 | (0.00852, 0.703, 0.707) | (0.00852, 0.703, 0.707) | (9.07e-07, 1.44e-06, 1.87e-06) | (1.87e-06, 1.44e-06, 9.07e-07) | identity |
| panda_link2 | (0.00273, 0.0283, 0.031) | (0.00273, 0.0283, 0.031) | (9.14e-07, 1.47e-06, 1.9e-06) | (1.9e-06, 9.14e-07, 1.47e-06) | identity |
| panda_link3 | (0.00125, 0.0415, 0.0415) | (0.00125, 0.0415, 0.0415) | (1.29e-06, 1.43e-06, 1.5e-06) | (1.29e-06, 1.5e-06, 1.43e-06) | identity |
| panda_link4 | (0.0106, 0.0281, 0.035) | (0.0106, 0.0281, 0.035) | (1.34e-06, 1.45e-06, 1.55e-06) | (1.34e-06, 1.45e-06, 1.55e-06) | identity |
| panda_link5 | (0.00803, 0.0289, 0.0368) | (0.00803, 0.0289, 0.0368) | (1.15e-06, 2.71e-06, 3.26e-06) | (3.26e-06, 2.71e-06, 1.15e-06) | identity |
| panda_link6 | (0.0016, 0.00431, 0.00584) | (0.0016, 0.00431, 0.00584) | (2.61e-07, 3.99e-07, 4.7e-07) | (2.61e-07, 3.99e-07, 4.7e-07) | identity |
| panda_link7 | (0.00452, 0.0101, 0.0127) | (0.00452, 0.0101, 0.0127) | (6.32e-08, 6.32e-08, 1.06e-07) | (6.32e-08, 6.32e-08, 1.06e-07) | identity |
| panda_hand | (0.001, 0.0017, 0.0025) | (0.001, 0.0017, 0.0025) | (5.78e-08, 2.13e-07, 2.34e-07) | (2.34e-07, 5.78e-08, 2.13e-07) | identity |
| panda_link7 welded (Coriolis model) | (0.00648, 0.014, 0.0165) | (0.00648, 0.014, 0.0165) | (0.00118, 0.00919, 0.0101) | - | - |

## Engine read-back (delivery census dumps)

What each engine steps with, from `tooling/physics/delivery_census.py` dumps (newton push_switch Default seed 0 on `2d57d10` (built); physx push_switch Default seed 0 on `2d57d10` (built): an earlier image, not release evidence; R2.1 re-takes it). Mass, CoM (body frame) and principal moments of every robot body against the USD's; `=` marks equal (1e-6 relative mass, 1e-6 m CoM, 1e-4 relative moments). base_link and the two outer knuckles have no authored mass, so the USD side of those rows is the PhysX read-back itself.

| Body | preset | mass | CoM | principal moments |
|---|---|---|---|---|
| base_link | newton | = | = | = |
| base_link | physx | = | = | = |
| left_outer_knuckle | newton | = | = | = |
| left_outer_knuckle | physx | = | = | = |
| left_outer_finger | newton | = | = | = |
| left_outer_finger | physx | = | = | = |
| left_inner_finger | newton | = | = | = |
| left_inner_finger | physx | = | = | = |
| left_inner_knuckle | newton | = | = | = |
| left_inner_knuckle | physx | = | = | = |
| right_outer_knuckle | newton | = | = | = |
| right_outer_knuckle | physx | = | = | = |
| right_outer_finger | newton | = | = | = |
| right_outer_finger | physx | = | = | = |
| right_inner_finger | newton | = | = | = |
| right_inner_finger | physx | = | = | = |
| right_inner_knuckle | newton | = | = | = |
| right_inner_knuckle | physx | = | = | = |
| panda_link0 | newton | = | = | = |
| panda_link0 | physx | = | = | = |
| panda_link1 | newton | = | = | = |
| panda_link1 | physx | = | = | = |
| panda_link2 | newton | = | = | = |
| panda_link2 | physx | = | = | = |
| panda_link3 | newton | = | = | = |
| panda_link3 | physx | = | = | = |
| panda_link4 | newton | = | = | = |
| panda_link4 | physx | = | = | = |
| panda_link5 | newton | = | = | = |
| panda_link5 | physx | = | = | = |
| panda_link6 | newton | = | = | = |
| panda_link6 | physx | = | = | = |
| panda_link7 | newton | = | = | = |
| panda_link7 | physx | = | = | = |
| panda_hand | newton | = | = | = |
| panda_hand | physx | = | = | = |

## Torque differences along real DROID episodes

DROID 1.0.1 episodes 0, 1, 3, 7, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950 (6341 frames, `observation.state.joint_position`, qd by central differences at 15 Hz). Rule until R3.2 freezes its list: the four episodes replayed so far (0, 1, 3, 7) plus every 50th index of chunk 000 (50..950). Joint speeds over these frames, max / mean [rad/s]: 1.25/0.07, 1.00/0.13, 1.18/0.07, 0.88/0.11, 1.35/0.09, 1.34/0.12, 1.21/0.12.

**Coriolis C(q, qd) qd (what the impedance law compensates)**, |a - b| per joint, max / mean [N m]:

| Pair | j1 | j2 | j3 | j4 | j5 | j6 | j7 |
|---|---|---|---|---|---|---|---|
| panda.xml (controller) - franka.usd (simulated) | 0.158 / 0.00401 | 0.132 / 0.00378 | 0.171 / 0.00408 | 0.0693 / 0.00469 | 0.059 / 0.00142 | 0.0403 / 0.00119 | 0.00605 / 0.000189 |
| franka_ros - franka.usd (simulated) | 0.169 / 0.00416 | 0.127 / 0.00383 | 0.196 / 0.00425 | 0.0793 / 0.00461 | 0.0695 / 0.00154 | 0.0403 / 0.00119 | 0.00605 / 0.000189 |
| panda.xml (controller) - franka_ros | 0.0212 / 0.000428 | 0.0252 / 0.0005 | 0.0248 / 0.000431 | 0.0272 / 0.000574 | 0.0109 / 0.000265 | 2.97e-15 / 5.97e-17 | 1.65e-15 / 6.62e-17 |
| magnitude max, panda.xml (controller) / franka_ros / franka.usd (simulated) | 0.661 / 0.681 / 0.589 | 1.14 / 1.15 / 1.14 | 1.05 / 1.07 / 0.874 | 0.876 / 0.893 / 0.871 | 0.0696 / 0.0803 / 0.0743 | 0.147 / 0.147 / 0.12 | 0.00717 / 0.00717 / 0.00115 |

**Gravity**, |a - b| per joint, max / mean [N m]:

| Pair | j1 | j2 | j3 | j4 | j5 | j6 | j7 |
|---|---|---|---|---|---|---|---|
| panda.xml (controller) - franka.usd (simulated) | 0 / 0 | 3.89 / 1.06 | 1.35 / 0.363 | 2.78 / 1.15 | 0.782 / 0.399 | 0.798 / 0.616 | 0.0315 / 0.00696 |
| franka_ros - franka.usd (simulated) | 0 / 0 | 3.84 / 0.989 | 1.47 / 0.355 | 2.83 / 1.07 | 0.957 / 0.416 | 0.798 / 0.616 | 0.0315 / 0.00696 |
| panda.xml (controller) - franka_ros | 0 / 0 | 0.288 / 0.158 | 0.181 / 0.0305 | 0.287 / 0.157 | 0.277 / 0.0635 | 3.24e-14 / 1.91e-14 | 3.16e-14 / 7.36e-15 |
| magnitude max, panda.xml (controller) / franka_ros / franka.usd (simulated) | 0 / 0 / 0 | 55.7 / 55.7 / 59.5 | 26.7 / 26.9 / 27.5 | 23.1 / 23.2 / 25.3 | 1.9 / 1.66 / 1.76 | 2.82 / 2.82 / 2.55 | 0.0314 / 0.0314 / 0.000106 |

**Joint-space inertia diagonal M_ii (no armature)**, |a - b| per joint, max / mean [kg m^2]:

| Pair | j1 | j2 | j3 | j4 | j5 | j6 | j7 |
|---|---|---|---|---|---|---|---|
| panda.xml (controller) - franka.usd (simulated) | 0.276 / 0.067 | 0.296 / 0.0879 | 0.194 / 0.0762 | 0.228 / 0.131 | 0.0253 / 0.0187 | 0.00685 / 0.00569 | 0.0055 / 0.0055 |
| franka_ros - franka.usd (simulated) | 0.268 / 0.0657 | 0.288 / 0.0709 | 0.186 / 0.0721 | 0.223 / 0.127 | 0.0253 / 0.0187 | 0.00685 / 0.00569 | 0.0055 / 0.0055 |
| panda.xml (controller) - franka_ros | 0.0282 / 0.0138 | 0.025 / 0.0181 | 0.0167 / 0.0111 | 0.00532 / 0.00457 | 9.58e-16 / 2.33e-16 | 1.16e-15 / 3.35e-16 | 5.2e-18 / 1.1e-18 |
| magnitude max, panda.xml (controller) / franka_ros / franka.usd (simulated) | 3.57 / 3.57 / 3.84 | 3.63 / 3.64 / 3.92 | 1.49 / 1.49 / 1.64 | 1.03 / 1.03 / 1.16 | 0.0578 / 0.0578 / 0.0446 | 0.0543 / 0.0543 / 0.0475 | 0.00668 / 0.00668 / 0.00118 |

The simulated joints add armature 0.25, 0.5, 0.25, 0.5, 0.25, 0.15, 0.03 kg m^2 (droid.yaml) to M_ii, which dominates the USD arm's link inertia on every joint; armature adds no Coriolis term.

## The Coriolis differences as joint and flange offsets

What a torque error does at the DROID joint impedance law's equilibrium (shipped gains, `droid_control`: Kq = (40, 30, 50, 35, 35, 25, 10) N m/rad, Kx = (400, 400, 400, 15, 15, 15) N/m and N m/rad), at every frame of the episodes above. *alone*: dtau / Kq per joint, that joint's own spring only; *coupled*: (Kq + Jᵀ Kx J)⁻¹ dtau, the law's full stiffness (it adds the task-space spring through the flange Jacobian J); *flange*: |J_v dq_coupled|. Equilibrium offsets: the law also damps, so a passing transient moves less.

| Pair | alone, max per joint [deg] | coupled, max per joint [deg] | flange max / mean [mm] |
|---|---|---|---|
| panda.xml (controller) - franka.usd (simulated) | 0.226, 0.253, 0.196, 0.113, 0.097, 0.092, 0.035 | 0.0486, 0.0719, 0.0492, 0.0380, 0.0662, 0.1131, 0.0626 | 0.716 / 0.0269 |
| franka_ros - franka.usd (simulated) | 0.242, 0.243, 0.224, 0.130, 0.114, 0.092, 0.035 | 0.0488, 0.0688, 0.0509, 0.0343, 0.0794, 0.1096, 0.0735 | 0.774 / 0.0273 |
| panda.xml (controller) - franka_ros | 0.030, 0.048, 0.028, 0.045, 0.018, 0.000, 0.000 | 0.0057, 0.0122, 0.0062, 0.0083, 0.0137, 0.0135, 0.0112 | 0.114 / 0.0032 |

Against the alignment bar (joint < 1 deg, EE < 10 mm): the largest offsets of any pair are 0.25 deg (one joint alone), 0.11 deg (coupled) and 0.77 mm at the flange; the sign alone 0.048 deg / 0.014 deg / 0.11 mm. Every row is inside the bar.

## Flange mass with and without franka.usd's panda_hand

Translational mass the flange presents (principal values of (J_v M⁻¹ J_vᵀ)⁻¹, the engines' armature included), median over the episode frames [kg], and the ratio with / without the 0.558 kg panda_hand body the sim keeps under the Robotiq (real DROID has none):

| Model | lightest axis | middle | heaviest |
|---|---|---|---|
| panda.xml (controller's model) | 4.457 | 4.951 | 17.519 |
| franka.usd as simulated | 4.536 | 5.154 | 18.381 |
| franka.usd without panda_hand | 3.977 | 4.596 | 17.823 |
| ratio simulated / without hand: median (min..max) | 1.140 (1.115..1.157) | 1.121 (1.096..1.143) | 1.031 (1.006..1.059) |

## Which shipped DROID paths the controller model touches

The Coriolis term is compensated in **joint control only** (`realm/robots/droid_franka.py`:
`DroidController(..., compensate=not self.ee_control)`); `ee_absolute` / `ee_delta` run the same impedance law without
it. The command space is not chosen by the policy adapter: it is the robot settings file's `control`
(`realm/config/robots/<robot>.yaml`, read by `realm/environments/planner.py` `build_robot_spec`, default `joint`) unless
`--control` overrides it (`realm/evaluation_cli.py`).

| Path | Adapter (`realm/inference/client.py`) | Control | Controller model used |
|---|---|---|---|
| `--robot DROID` (the release default) | any | `joint` (`realm/config/robots/DROID.yaml`) | yes |
| openpi `pi05_droid_jointpos` (`scripts/clara/interactive/sbatch_eval_twins_pi05.sh`, `pi05_server.sh`) | `openpi`: sends joint position + gripper | `joint` (`examples/04_vector_evaluate.py` without `--robot` / `--control`) | yes |
| DreamZero-DROID (`scripts/clara/run_dreamzero_eval.sh`, through `scripts/clara/lib/eval.sh`) | `dreamzero`: sends joint and cartesian position plus images | `joint` (lib/eval.sh forwards `--robot` / `--control` only when given) | yes |
| debug | `debug`: holds the observed pose (joint, or the EE pose in an EE mode) | whatever the run selects | in joint mode |
| `--robot DROID_ee_control` / `--control ee_absolute` | any | `ee_absolute` | no |
| `--robot DROID_ee_delta_control` / `--control ee_delta` | any | `ee_delta` | no |

So every shipped policy path (openpi pi0.5 DROID joint-position, DreamZero) runs the compensated joint law: a change of
panda.xml's inertials moves them; the EE modes are untouched.

## Robotiq 2F-85: USD against the sheet

Sheet: Robotiq 2F-85 & 2F-140 TM Instruction Manual 2021-06-23, Table 5-1, 5.2.3, Fig. 5-13. No per-finger mass is published; the sheet gives the whole gripper.

| Quantity | USD (fingers open) | Sheet |
|---|---|---|
| gripper mass | 0.847 kg (base_link 0.610 + 8 linkage bodies 0.237) | 0.921 kg with coupling (0.925 kg with coupling and fingertips) |
| one finger chain (outer knuckle + outer finger + inner finger + inner knuckle) | 0.1185 kg | not published |
| CoM along the tool from the gripper base | 47.2 mm (+ 18.2 mm mount = 65.4 mm from the flange) | 60.0 mm from the coupling's robot face |
| principal moments about the CoM | 1.009, 1.183, 1.887 x 1e-3 kg m^2 | 1.25, 4.18, 5.08 x 1e-3 kg m^2 |
| Franka hand body kept under the Robotiq (panda_hand) | 0.558 kg at the flange | the real DROID has no Franka hand |

Per body (USD, body frame; base_link and the outer knuckles author no mass: the engine computes it from their colliders, values from the engine read-back):

| Body | mass [kg] | CoM [m] | principal moments [kg m^2] | source |
|---|---|---|---|---|
| base_link | 0.6099 | (+0.0000, -0.0000, +0.0323) | (0.000363, 0.000475, 0.000541) | engine read-back |
| left_outer_knuckle | 0.0127 | (-0.0000, -0.0427, +0.0540) | (3.19e-07, 2.06e-06, 2.13e-06) | engine read-back |
| left_outer_finger | 0.0392 | (+0.0000, -0.0660, +0.0690) | (4.29e-06, 1.09e-05, 1.32e-05) | authored |
| left_inner_finger | 0.0393 | (+0.0000, -0.0542, +0.1139) | (3.98e-06, 8.96e-06, 1.16e-05) | authored |
| left_inner_knuckle | 0.0273 | (-0.0000, -0.0322, +0.0834) | (4.49e-06, 8e-06, 1.18e-05) | authored |
| right_outer_knuckle | 0.0127 | (+0.0000, +0.0427, +0.0540) | (3.19e-07, 2.06e-06, 2.13e-06) | engine read-back |
| right_outer_finger | 0.0392 | (-0.0000, +0.0660, +0.0690) | (4.29e-06, 1.09e-05, 1.32e-05) | authored |
| right_inner_finger | 0.0393 | (-0.0000, +0.0542, +0.1139) | (3.98e-06, 8.96e-06, 1.16e-05) | authored |
| right_inner_knuckle | 0.0273 | (+0.0000, +0.0322, +0.0834) | (4.49e-06, 8e-06, 1.18e-05) | authored |

## R2.2: the Robotiq mass rows, explained

For the R2.2 value census (the eight-twin GPU queue owns that ledger row): the USD's Robotiq 2F-85 weighs **0.847 kg** against the
sheet's **0.921 kg** (with coupling; the sim has no coupling mass: REALM's 18 mm `flange_coupler` is a massless
collider on panda_hand). Of the 0.847 kg, only the six finger / inner-knuckle bodies (0.211 kg) are authored
in the USD. **base_link's 0.610 kg is computed by the engine from its colliders** (no `MassAPI`; PhysX and Newton
report the same), and **the two outer knuckles carry no authored mass** (the engine computes 0.0127 kg each from
their colliders). The sheet publishes no per-finger mass. The 0.558 kg Franka `panda_hand` body under the Robotiq is
counted with the arm (section above), not with the gripper.

## GPU part (prepared; run when a holder is allowed)

Two steps, one L40S holder, the release image; nothing here changes a default.

1. **Engine read-back (R2.1's census), both presets, one cell** (the robot is the same in every cell):

   ```sh
   for preset in physx newton; do
     ./scripts/run_apptainer.sh python -u tooling/physics/delivery_census.py --robot DROID \
         --task put_green_block_into_bowl --kind Default --seed 1234 --sim_preset $preset --num_envs 2 \
         --out /logs/r37/dumps
   done
   uv run --locked --with usd-core==26.11 python -m tooling.robots.inertial_compare report \
       --engine-dump ${REALM_LOG_DIR:-logs}/r37/dumps --out wiki/r15/controller-model.md
   ```

   Rule: every Franka and Robotiq body's engine mass, CoM and principal moments equal the USD's (`=` in the engine
   table; 1e-6 relative mass, 1e-6 m CoM, 1e-4 relative moments). 2 cells, about 3 min each with boot: **~6 min**.

2. **R3.2 joint tracking error with each controller model** (probe override, `run --chain`), through the
   replay driver `tooling/robots/arm_replay/droid_replay.py` (episodes: `tooling/robots/arm_replay/droid_episodes.yaml`).
   Joint control only (the EE modes run without the Coriolis term, so the model cannot move them), both presets,
   chains `current` (today's), `franka_ros` (link5 sign flipped) and `usd` (the simulated arm's own inertials):

   ```sh
   uv run --locked python -m tooling.robots.arm_replay.droid_replay export --out ${REALM_LOG_DIR:-logs}/r37/episodes   # host
   for chain in current franka_ros usd; do for preset in physx newton; do
     for ep in $(uv run --locked python -c "from tooling.robots.arm_replay.droid_replay import episode_list as e; print(*e())"); do
       ./scripts/run_apptainer.sh python -u -m tooling.robots.inertial_compare run --chain $chain --            -m tooling.robots.arm_replay.droid_replay replay --episodes-dir /logs/r37/episodes --episode $ep            --control joint --sim_preset $preset --viz none --out /logs/r37/runs/$chain
     done
   done; done
   uv run --locked python -m tooling.robots.arm_replay.droid_replay compare        ${REALM_LOG_DIR:-logs}/r37/runs/current ${REALM_LOG_DIR:-logs}/r37/runs/franka_ros ${REALM_LOG_DIR:-logs}/r37/runs/usd
   ```

   `compare` prints the mean absolute joint error per joint for each run, with and without the best fixed lag,
   and each chain minus `current` (same episode, preset, mode). The driver's replay half is VERIFY-IN-CONTAINER
   (written against the current `droid_env` API, host-tested on a dummy episode only); it hosts the replay in the
   `put_green_block_into_bowl` twin's Default scene (`--task`). Cells: 3 chains x 2 presets x 23 episodes = 138
   runs at about 1.3 min each (2026-11-05 replays): **~180 min** on one L40S, ~90 min on two. Representative
   subset (enough to close the check): PhysX, episodes 0 1 3 7, 3 chains = 12 runs, **~16 min**.
