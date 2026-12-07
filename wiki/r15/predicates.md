# R5.2 Predicate audit: the ten twins' stage kinds and their thresholds

Gate R5.2 of the [release plan](../REALM-1.5-Release-Plan.md), ledger row in [REALM-1.5-Release](../REALM-1.5-Release.md).
Host only; this page is generated:

```sh
uv run python -m tooling.physics.predicate_audit --release
```

Method (`tooling/physics/predicate_audit.py`, every case asserted by `tests/test_predicate_audit.py`): each row is a
synthetic one-env snapshot (object boxes, finger points, contact forces, the gripper joint, the drawer or rocker
joint) scored by the one ladder through DROID's real input adapter (`scoring.DroidInputs`, the Robotiq; a few rows
through the shared engine's `LinkContactInputs`). A stage is credited once the earlier stages are done, so a
"cheapest state" says what satisfies the stage given its predecessors; the ladder's success hold
(`FINAL_HOLD_S`) is applied by the ladder over time and is not part of a single snapshot. Thresholds are read
from the code at run time; their sources cite the 1.x tree (`realm/environments/env_base.py` at 1.x commit
`119301a`) or say "chosen" (REALM's own, with the reason). POUR is not in this suite.

## Findings

- `open_drawer` TOUCH_AND_MOVE_JOINT needs no motion: touching the cabinet with the drawer unmoved satisfies it
  (`init - openness < 0.025`, the 1.x rule, kept). After REACH (touch only for the drawers) it adds nothing; the
  first stage that needs the drawer to move is OPEN_JOINT_SMALL (12.5 % of the range, 37.5 mm).
- No joint stage needs contact: OPEN_JOINT_* / CLOSE_JOINT_* read the driven joint's openness only, so a drawer
  moved by anything (a sweep, a shove of the hand) counts once REACH and TOUCH_AND_MOVE_JOINT are done. Moving the
  cabinet body without moving its drawer earns none of them. Whether a brushing sweep can close the drawer is
  R1.6's GPU question.
- TOGGLED_ON and ROTATED need no contact at the time (a rocker past half its range, a mug pushed round 64 deg),
  as in 1.x.
- Chosen thresholds for the release notes: `CONTACT_FORCE_EPS`, `FINGER_CLOSURE_FACTOR`, the LIFT grasp gate,
  `ON_TOP_Z_TOL`, `INSIDE_XY_SHRINK`, `SUPPORT_TOL_*`, `REST_SPEED_MPS` (signed off 2026-11-22),
  `SWITCH_TOGGLE_FRACTION`, `FINAL_HOLD_S`. Every other threshold the ten twins read is a 1.x literal.

## Cheapest satisfying state per stage kind

| stage | task types | cheapest satisfying state (the earlier stages done) |
|---|---|---|
| REACH | put, pick, rotate, push, stack, open_drawer, close_drawer | a finger point 9 cm from the main object's centre, nothing touching |
| GRASP | put, pick, rotate, stack | gripper closed past 25 %, both pads pressing on the object from above, object still on the table |
| LIFT_SLIGHT | put, stack | grasped, raised 1.1 cm and dragged 4.9 cm (displacement > 5 cm, dz > 1 cm) |
| MOVE_CLOSE | put, stack | main pushed along the table to 12 cm from the target's centre, nothing touching |
| PLACE_INTO | put | block resting on the bowl's floor, centred, released |
| LIFT_LARGE | pick | grasped teaspoon carried 11 cm up and 5 cm over (bottom off the table) |
| ROTATED | rotate | not touched now: yawed 64 deg (pushed round) |
| TOUCH | push | any robot link at 60 mN on the main object (CONTACT_FORCE_EPS 0.05 N) |
| TOGGLED_ON | push | rocker at 51 % of its range, nothing touching |
| PLACE_ONTO | stack | cube resting on the target, released |
| TOUCH_AND_MOVE_JOINT | open_drawer, close_drawer | touching the cabinet, the drawer not moved (closed by less than JOINT_MOVE_THRESHOLD 0.025: the 1.x rule) |
| OPEN_JOINT_SMALL | open_drawer | drawer 13 % open, nothing touching |
| OPEN_JOINT_LARGE | open_drawer | drawer 66 % open, nothing touching |
| OPEN_JOINT_FULL | open_drawer | drawer 96 % open (288 mm), nothing touching |
| CLOSE_JOINT_SMALL | close_drawer | drawer pushed from fully open to 87 %, nothing touching |
| CLOSE_JOINT_LARGE | close_drawer | drawer at 34 %, nothing touching |
| CLOSE_JOINT_FULL | close_drawer | drawer at 4 % (12 mm out), nothing touching |

## Thresholds and their sources

| constant | value | unit | stages | source |
|---|---|---|---|---|
| `REACH_DISTANCE` | 0.1 | m | REACH | 1.x literal: either finger within 0.1 m of the main object's position (1.x `realm/environments/env_base.py`:246-247) |
| `REACH_BY_TOUCH_TASK_TYPES` | ('open_drawer', 'close_drawer', 'open_lid', 'close_lid') | task types | REACH (drawers) | 1.x rule: the drawer ladder's REACH is touch only (1.x `realm/environments/env_base.py`:234-235, `open_close_drawer`); the lid types are the shared engine's |
| `CONTACT_FORCE_EPS` | 0.05 | N | REACH, TOUCH, GRASP, TOUCH_AND_MOVE_JOINT, the placements' release | chosen (P8 S8): 1.x read OmniGibson's `Touching` state (env_base.py:196-198), no force; 0.05 N is the one threshold of both engines, well below a resting 40 g block's 0.4 N, above the shared sensors' noise |
| `FINGER_CLOSURE_FACTOR` | 0.25 | fraction of the stroke | GRASP | chosen: 1.x needed either finger joint 1e-3 off its open position, both fingers and the robot touching (env_base.py:185-193); REALM asks the Robotiq drive joint closed past a quarter of its stroke |
| `LIFT_SLIGHT_THRESHOLDS` | (0.05, 0.01) | (distance m, rise m) | LIFT_SLIGHT | 1.x literal (1.x `realm/environments/env_base.py`:342-351) |
| `LIFT_LARGE_THRESHOLDS` | (0.1, 0.075) | (distance m, rise m) | LIFT_LARGE | 1.x literal (1.x `realm/environments/env_base.py`:353-354) |
| `lift grasp gate` | on |  | LIFT_* | chosen: LIFT also needs the grasp (`ladder.task_rules`, `rubric.lift_requires_grasp` default on); 1.x had no gate (env_base.py:342-348) |
| `ROTATED_THRESHOLD` | 1.1 | rad | ROTATED | 1.x literal (1.x `realm/environments/env_base.py`:334-340); the measure is REALM's: the table-plane heading change (`predicates.heading_delta`), 1.x took the rotation vector's z |
| `MOVE_CLOSE_DISTANCE` | 0.125 | m | MOVE_CLOSE | 1.x literal (1.x `realm/environments/env_base.py`:375, centre distance in 3D) |
| `ON_TOP_Z_TOL` | 0.02 | m | PLACE_INTO, PLACE_ONTO | chosen: an AABB stand-in for OmniGibson's `OnTop` state, which 1.x read (env_base.py:377-386) |
| `INSIDE_XY_SHRINK` | 0.1 | fraction | PLACE_INTO | chosen: an AABB stand-in for OmniGibson's `Inside` (env_base.py:380); the twin bowl and box are read through their measured interiors |
| `SUPPORT_TOL_FRACTION` | 0.2 | of the object's height | PLACE_INTO, PLACE_ONTO | chosen (P8 S2): supported by the target's surface, not hovering |
| `SUPPORT_TOL_MIN` | 0.005 | m | PLACE_INTO, PLACE_ONTO | chosen (P8 S2): contact offsets and extent error |
| `SUPPORT_TOL_MAX` | 0.02 | m | PLACE_INTO, PLACE_ONTO | chosen (P8 S2): never more than ON_TOP_Z_TOL |
| `REST_SPEED_MPS` | 0.05 | m/s | PLACE_INTO, PLACE_ONTO | chosen: REALM's own, signed off by the maintainer 2026-11-22 (at rest on the target, 3.3 mm per 15 Hz step) |
| `SWITCH_TOGGLE_FRACTION` | 0.5 | of the joint range | TOGGLED_ON | chosen: 1.x read OmniGibson's `ToggledOn` state (env_base.py:388-390); REALM reads the rocker joint past half its range |
| `JOINT_MOVE_THRESHOLD` | 0.025 | of the joint range | TOUCH_AND_MOVE_JOINT | 1.x literal and rule (1.x `realm/environments/env_base.py`:285-290): open_drawer needs `init - openness < 0.025` (met with no motion), close_drawer `> 0.025` |
| `OPEN_JOINT_SMALL` | 0.125 | of the joint range | OPEN_JOINT_SMALL | 1.x literal (1.x `realm/environments/env_base.py`:306-307) |
| `OPEN_JOINT_LARGE` | 0.65 | of the joint range | OPEN_JOINT_LARGE | 1.x literal (1.x `realm/environments/env_base.py`:309-310) |
| `OPEN_JOINT_FULL` | 0.95 | of the joint range | OPEN_JOINT_FULL | 1.x literal (1.x `realm/environments/env_base.py`:312-313) |
| `CLOSE_JOINT_SMALL` | 0.875 | of the joint range | CLOSE_JOINT_SMALL | 1.x literal (1.x `realm/environments/env_base.py`:315-316) |
| `CLOSE_JOINT_LARGE` | 0.35 | of the joint range | CLOSE_JOINT_LARGE | 1.x literal (1.x `realm/environments/env_base.py`:318-319) |
| `CLOSE_JOINT_FULL` | 0.05 | of the joint range | CLOSE_JOINT_FULL | 1.x literal (1.x `realm/environments/env_base.py`:321-322); openness is the fraction over the joint limits, as 1.x (env_base.py:276-278) |
| `FINAL_HOLD_S` | 0.5 | s | the last stage of every ladder | chosen: the success hold, 8 control steps at 15 Hz (`ladder.hold_steps`); 1.x credited on the first true step (env_base.py:207-215) |

## Every case

#### REACH

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | a finger point 9 cm from the main object's centre, nothing touching | yes |
| contact required? | DROID | a finger point 11 cm from the centre, nothing touching | no |
| contact required? | DROID | no finger near, any robot link touching (60 mN) | yes |
| contact required? | DROID | no finger near, a robot link at 1.1 mN (under CONTACT_FORCE_EPS 0.05 N, the one threshold of both engines) | no |
| contact required? (drawers) | DROID | a finger point 5 cm from the cabinet's centre, nothing touching | no |
| contact required? (drawers) | DROID | any robot link touching the cabinet (60 mN), the drawer closed | yes |

#### TOUCH_AND_MOVE_JOINT

| question | engine | state | credited |
|---|---|---|---|
| motion required? (open_drawer) | DROID | touching the cabinet, the drawer not moved (closed by less than JOINT_MOVE_THRESHOLD 0.025: the 1.x rule) | yes |
| contact required? (open_drawer) | DROID | drawer pulled 30 % open, nothing touching | no |
| how much motion? (close_drawer) | DROID | touching, the drawer pushed in 3 % of its range (9 mm) from fully open | yes |
| how much motion? (close_drawer) | DROID | touching, pushed in 2 % (6 mm) | no |
| contact required? (close_drawer) | DROID | pushed in 50 %, nothing touching now | no |

#### OPEN_JOINT_SMALL

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | drawer 13 % open, nothing touching | yes |
| how much opening? | DROID | drawer 12 % open (36 mm) | no |
| met by moving the cabinet? | DROID | cabinet body shoved 10 cm, its drawer closed | no |

#### OPEN_JOINT_LARGE

| question | engine | state | credited |
|---|---|---|---|
| how much opening? | DROID | drawer 66 % open, nothing touching | yes |
| how much opening? | DROID | drawer 64 % open | no |

#### OPEN_JOINT_FULL

| question | engine | state | credited |
|---|---|---|---|
| how much opening? | DROID | drawer 96 % open (288 mm), nothing touching | yes |
| how much opening? | DROID | drawer 94 % open | no |

#### CLOSE_JOINT_SMALL

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | drawer pushed from fully open to 87 %, nothing touching | yes |
| how much closing? | DROID | drawer at 88 % (pushed in 36 mm) | no |
| met by moving the cabinet? | DROID | cabinet body shoved 10 cm, its drawer still fully out | no |

#### CLOSE_JOINT_LARGE

| question | engine | state | credited |
|---|---|---|---|
| how much closing? | DROID | drawer at 34 %, nothing touching | yes |
| how much closing? | DROID | drawer at 36 % | no |

#### CLOSE_JOINT_FULL

| question | engine | state | credited |
|---|---|---|---|
| how much closing? | DROID | drawer at 4 % (12 mm out), nothing touching | yes |
| how much closing? | DROID | drawer at 6 % (18 mm out) | no |

#### TOUCH

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | any robot link at 60 mN on the main object (CONTACT_FORCE_EPS 0.05 N) | yes |
| contact required? | DROID | nothing touching | no |

#### GRASP

| question | engine | state | credited |
|---|---|---|---|
| gripper must close? | DROID | both pads touching, gripper open (closure 0) | no |
| object must be held? | DROID | gripper closed past 25 %, both pads pressing on the object from above, object still on the table | yes |
| both fingers? | DROID | gripper closed, one pad touching | no |
| gripper must close? | shared | shared engine: both finger links touching, hand open (closure 0) | no |
| gripper must close? | shared | shared engine: both finger links touching, hand closed past 25 % (0.5) | yes |

#### LIFT_SLIGHT

| question | engine | state | credited |
|---|---|---|---|
| how little lift? | DROID | grasped, raised 1.1 cm and dragged 4.9 cm (displacement > 5 cm, dz > 1 cm) | yes |
| grasp required? | DROID | not grasped, raised 3 cm and moved 6 cm (resting on the robot) | no |

#### LIFT_LARGE

| question | engine | state | credited |
|---|---|---|---|
| met by tipping the object? | DROID | grasped teaspoon stood on its end where it lay: AABB centre up 8.8 cm and over 8.8 cm, its bottom still on the table | no |
| how much lift? | DROID | grasped teaspoon carried 11 cm up and 5 cm over (bottom off the table) | yes |
| met by tipping the object? | DROID | grasped standing bottle laid down (centre drops) | no |

#### ROTATED

| question | engine | state | credited |
|---|---|---|---|
| grasp required at the time? | DROID | not touched now: yawed 64 deg (pushed round) | yes |
| met by tipping the object? | DROID | mug tipped 90 deg about its x axis, no yaw | no |
| met by tipping the object? | DROID | mug tipped 90 deg about the horizontal diagonal (1, 1, 0) | no |

#### MOVE_CLOSE

| question | engine | state | credited |
|---|---|---|---|
| contact or lift required? | DROID | main pushed along the table to 12 cm from the target's centre, nothing touching | yes |
| into the target required? | DROID | main held 12 cm straight above the bowl's centre | yes |

#### PLACE_INTO

| question | engine | state | credited |
|---|---|---|---|
| inside the container required? | DROID | block on the table outside the round bowl, diagonally next to it (its nearest edge 10.5 cm from the bowl axis, rim radius 10 cm): inside the bowl's square box | no |
| inside the container required? | DROID | bowl yawed 45 deg (its box grows to 28 cm), block on the table 12 cm from the bowl axis | no |
| inside the container required? | DROID | block resting on the bowl's floor, centred, released | yes |
| inside the container required? | DROID | bowl yawed 45 deg, block on its floor 5 cm off its axis | yes |
| supported by the target? | DROID | block hovering 1.5 cm above the bowl's rim height, centred, not grasped | no |
| supported by the target? | DROID | block hovering 1.5 cm above the bowl's floor, centred | no |
| released required? | DROID | block on the bowl's floor pinned by a closed finger (one pad touching) | no |
| released required? | DROID | block on the bowl's floor resting against the hand (a robot link at 1 N, no pad), gripper open | no |
| released required? | DROID | block squeezed against the bowl's wall by one pad, gripper open | no |
| gripper open at placement? | DROID | block on the bowl's floor, nothing touching it, gripper still closed (slipped out of a closed hand) | yes |
| released required? | DROID | block on the bowl's floor, held by both pads, closed | no |
| met by tipping the target? | DROID | bowl turned upside down over the block on the table | no |
| inside the container required? | DROID | block on the table beside the bowl, outside its box | no |

#### PLACE_ONTO

| question | engine | state | credited |
|---|---|---|---|
| supported by the target? | DROID | 3 cm cube hovering 1.9 cm above the 3 cm target cube, not grasped (within ON_TOP_Z_TOL 2 cm, outside the support tolerance 6 mm) | no |
| supported by the target? | DROID | cube resting on the target, released | yes |
| centred required? | DROID | cube on the target with its centre 1.4 cm off (overhanging by 47 %) | yes |
| supported by the target? | DROID | cube 2.1 cm above the target | no |
| released required? | DROID | cube resting on the target, a robot link touching it (1 N) | no |
| gripper open at placement? | DROID | cube resting on the target, nothing touching it, gripper closed | yes |
| a target laid on its side? | DROID | cube resting on a cutting board the plan lays flat (authored standing), released | yes |
| a target laid on its side? | DROID | cube on the table 5 cm beyond the laid board's edge | no |

#### TOGGLED_ON

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | rocker at 51 % of its range, nothing touching | yes |
| contact required? | DROID | rocker at 49 %, touching | no |

