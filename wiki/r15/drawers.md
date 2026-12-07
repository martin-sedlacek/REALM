# R1.1 Drawers, host: reset geometry, layout rules and stage audit

Gate R1.1 of the [release plan](../REALM-1.5-Release-Plan.md), ledger row in [REALM-1.5-Release](../REALM-1.5-Release.md).
Host only: plans through the planner itself (the execution gate in `realm/environments/availability.py` stays in
place; it is not on the planning path), no simulator.

```sh
uv run python -m tooling.physics.drawer_audit --out tmp/r15/drawer_audit --seeds 1234 2026 --repeats 25
```

Method (`tooling/physics/drawer_audit.py`, tests in `tests/test_drawer_audit.py` and, with pxr, `tests/test_drawer_audit_usd.py`): both drawer twins under every
ready setting, rollouts 0..24 of one generator per seed, 1400 plans. The driven drawer is measured from the cabinet
USD (`custom_assets/impact_drawer/usd/cabinet.usd`, pxr on the host, read only): its body box and the joint's travel
(0.3 m along the file's +Z, the cabinet front). Boxes are upper bounds of the colliders, so a clearance is a lower
bound. The robot is its occupancy surface cubes at the plan's start pose.

## Verdict

- **Reset geometry: 0 pairs over 1 mm** on all 28 ready (task, setting) pairs x 2 seeds x 25 rollouts; 0 excepted.
- **Layout rules: every plan is their fixed point** (re-applying `legalize` authored + perturbed moves nothing).
- **Robot start pose clear** of the cabinet (>= 0.205 m), of the drawer at its planned openness (>= 0.086 m: the
  `close_drawer` drawer, 0.3 m out, to the right inner finger) and of the cut table (0.328 m).
- **No stage true at the end of the warm-up**, in any rollout. Smallest margins: touch 0.193 m (open) / 0.086 m
  (close); joint stages 0.125 / 0.65 / 0.95 of the range on both tasks.
- **`close_drawer` start**: the drawer planned fully out (openness 1.0, 300 mm, at the joint's upper limit) in every
  rollout and setting. That start is CLOSE-credit-free: CLOSE_JOINT_SMALL needs openness < 0.875 (a 37.5 mm push),
  TOUCH_AND_MOVE_JOINT contact and a close of more than 0.025 (7.5 mm), measured from the planned openness.

## Findings for the GPU lanes and the maintainer

1. `open_drawer`'s TOUCH_AND_MOVE_JOINT is met by touch alone (`init - openness < 0.025`: no motion needed). It is the
   1.x rule (1.x `realm/environments/env_base.py:285-290`, pinned by `tests/test_predicates.py:354`), not changed
   here. With REACH by touch for the drawers, the first two `open_drawer` stages are both "touching the cabinet";
   the cabinet-wobble case of R1.6 is decided by OPEN_JOINT_SMALL, not by this stage.
2. A fully opened drawer comes close to the robot's base: the top drawer's travel box ends 29 mm from `panda_link1`
   on `open_drawer` Default (15 mm from `panda_link0` for SB-NOUN's middle drawer); 86 mm on `close_drawer`. Not a
   reset violation (the drawer starts closed), but R1.4's arm pull has to finish with the hand between the drawer
   front and the base; VB-POSE moves the cabinet away (143 mm).
3. The openness at the end of the warm-up is the planned one on the host (stiffness 0, damping 1000, nothing
   drives the joint). That it stays there through the settle on both engines is owed to R1.3 (no creep).
4. V-SC distractors cannot block the top or the middle drawer: the nearest is 0.29 m from the travel box (they
   rest on the cut table below the cabinet).

28 ready (task, setting) pairs, 1400 rollouts (seeds [1234, 2026]); 0 pairs over 1 mm, 0 excepted; stages credited at reset in 0 pairs.

## Reset geometry and the robot's start pose

Clearance (m, smallest over the rollouts) of the robot's start pose to each box, and the nearest link; `distractor - travel`: the smallest gap of a V-SC distractor to the drawer's swept travel box.

`layout rules`: what re-applying the layout rules (both stages) to the plan would still move (none: the plan is their fixed point).

| task | setting | rollouts | pairs > 1 mm | layout rules | cabinet | drawer at reset | drawer travel | cut table | distractor - travel |
|---|---|---|---|---|---|---|---|---|---|
| open_drawer | Default | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | V-AUG | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | V-VIEW | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | V-SC | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) | 0.291 |
| open_drawer | V-LIGHT | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | S-PROP | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | S-LANG | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | S-MO | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | S-AFF | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | S-INT | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | B-HOBJ | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| open_drawer | SB-NOUN | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.015 (panda_link0) | 0.328 (base_column) |  |
| open_drawer | SB-VRB | refused: declared SB-VRB/open_drawer incompatibility | | | | | | | |
| open_drawer | VB-POSE | 50 | 0 | none | 0.274 (left_inner_finger) | 0.296 (left_inner_finger) | 0.143 (right_inner_finger) | 0.328 (base_column) |  |
| open_drawer | VB-MOBJ | refused: declared VB-MOBJ/open_drawer incompatibility | | | | | | | |
| open_drawer | VSB-NOBJ | refused: declared VSB-NOBJ/open_drawer incompatibility | | | | | | | |
| open_drawer | V-BG | 50 | 0 | none | 0.205 (left_inner_finger) | 0.229 (left_inner_finger) | 0.029 (panda_link1) | 0.328 (base_column) |  |
| close_drawer | Default | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | V-AUG | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | V-VIEW | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | V-SC | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) | 0.304 |
| close_drawer | V-LIGHT | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | S-PROP | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | S-LANG | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | S-MO | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | S-AFF | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | S-INT | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | B-HOBJ | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | SB-NOUN | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | SB-VRB | refused: declared SB-VRB/close_drawer incompatibility | | | | | | | |
| close_drawer | VB-POSE | 50 | 0 | none | 0.281 (left_inner_finger) | 0.101 (right_inner_finger) | 0.100 (right_inner_finger) | 0.328 (base_column) |  |
| close_drawer | VB-MOBJ | refused: declared VB-MOBJ/close_drawer incompatibility | | | | | | | |
| close_drawer | VSB-NOBJ | refused: declared VSB-NOBJ/close_drawer incompatibility | | | | | | | |
| close_drawer | V-BG | 50 | 0 | none | 0.294 (left_inner_finger) | 0.086 (right_inner_finger) | 0.086 (right_inner_finger) | 0.328 (base_column) |  |

## Stages at the end of the warm-up

Smallest margin over every rollout and ready setting (> 0: not satisfied; metres for the touch terms, openness fractions for the joint terms), and in how many rollouts the stage held.

#### open_drawer

Planned openness at reset: [0.0] (drawer out by at most 0 mm); rollouts: 700.

| stage | threshold | decided | min margin | binding | setting | held at reset |
|---|---|---|---|---|---|---|
| REACH | contact | plan-conservative | 0.193 | touch | Default | 0 |
| TOUCH_AND_MOVE_JOINT | contact, closed by < 0.025 | plan-conservative | 0.193 | touch | Default | 0 |
| OPEN_JOINT_SMALL | openness > 0.125 | settle | 0.125 | openness | Default | 0 |
| OPEN_JOINT_LARGE | openness > 0.65 | settle | 0.650 | openness | Default | 0 |
| OPEN_JOINT_FULL | openness > 0.95 | settle | 0.950 | openness | Default | 0 |

#### close_drawer

Planned openness at reset: [1.0] (drawer out by at most 300 mm); rollouts: 700.

| stage | threshold | decided | min margin | binding | setting | held at reset |
|---|---|---|---|---|---|---|
| REACH | contact | plan-conservative | 0.086 | touch | Default | 0 |
| TOUCH_AND_MOVE_JOINT | contact, closed by > 0.025 | construction | 0.086 | touch | Default | 0 |
| CLOSE_JOINT_SMALL | openness < 0.875 | settle | 0.125 | openness | Default | 0 |
| CLOSE_JOINT_LARGE | openness < 0.35 | settle | 0.650 | openness | Default | 0 |
| CLOSE_JOINT_FULL | openness < 0.05 | settle | 0.950 | openness | Default | 0 |

