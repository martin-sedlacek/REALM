# Task catalogue

A task succeeds (`binary_SR` = 1) when the last stage of its ladder holds; `task_progression` is the fraction
of stages reached (How an episode runs).

## Stage ladders

| Task type | Ladder |
| --- | --- |
| `put` | REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_INTO |
| `pick` | REACH → GRASP → LIFT_LARGE |
| `rotate` | REACH → GRASP → ROTATED |
| `push` | REACH → TOUCH → TOGGLED_ON |
| `stack` | REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_ONTO |
| `open_drawer` | REACH → TOUCH_AND_MOVE_JOINT → OPEN_JOINT_SMALL → OPEN_JOINT_LARGE → OPEN_JOINT_FULL |
| `close_drawer` | REACH → TOUCH_AND_MOVE_JOINT → CLOSE_JOINT_SMALL → CLOSE_JOINT_LARGE → CLOSE_JOINT_FULL |
| `pour_proxy` | REACH → GRASP → LIFT_POUR → MOVE_CLOSE_XY → POURED_PROXY |
| `put_all` | REACH → GRASP → PLACE_INTO → PLACE_ALL |
| `stack_pyramid` | REACH → GRASP → LIFT_SLIGHT → PYRAMID |
| `upright` | REACH → GRASP → UPRIGHT |
| `push_to` | REACH → TOUCH → ON_TARGET |
| `place_on_mark` | REACH → GRASP → LIFT_SLIGHT → ON_TARGET |
| `hang` | REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → HUNG |
| `open_lid` | REACH → OPEN_JOINT_SMALL → OPEN_JOINT_LARGE |
| `close_lid` | REACH → CLOSE_JOINT_SMALL → CLOSE_JOINT_LARGE → CLOSE_JOINT_FULL |
| `put_into_open` | REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_INTO |
| `pick_from_open` | REACH → GRASP → LIFT_LARGE |
| `carry_two_hands` | REACH → GRASP_BOTH → LIFT_LARGE → MOVE_CLOSE → PLACE_INTO |
| `handover_put_all` | REACH → GRASP → PLACE_INTO → PLACE_ALL |
| `conveyor_sort` | REACH → GRASP → LIFT_SLIGHT → PLACE_ALL |
| `cap_pen` | REACH → GRASP → LIFT_SLIGHT → CAPPED |

| Stage | Reached when |
| --- | --- |
| `REACH` | a finger comes within reach of the main object |
| `GRASP` | both fingers touch it and the gripper has closed on it |
| `GRASP_BOTH` | both hands hold it |
| `LIFT_SLIGHT` | lifted a few centimetres |
| `LIFT_LARGE` | lifted clear of the table |
| `LIFT_POUR` | lifted to pouring height |
| `MOVE_CLOSE` | carried next to the target |
| `MOVE_CLOSE_XY` | over the target |
| `PLACE_INTO` | released on or inside the target (held for the task's hold steps) |
| `PLACE_ONTO` | released on top of the target (on its surface when the target is laid on its side or measured) |
| `PLACE_ALL` | every listed object placed |
| `POURED_PROXY` | at least one foam ball lands in the target |
| `ROTATED` | rotated past the threshold |
| `TOUCH` | touched |
| `TOGGLED_ON` | the switch or lamp is on |
| `ON_TARGET` | pushed into the goal area |
| `HUNG` | hangs on the peg |
| `UPRIGHT` | stands upright |
| `PYRAMID` | rests on both lower cups |
| `CAPPED` | the cap sits on the pen |
| `TOUCH_AND_MOVE_JOINT` | touched (1.x rule: touch alone earns it; the joint need not move) |
| `OPEN_JOINT_SMALL` | opened a little |
| `OPEN_JOINT_LARGE` | opened most of the way |
| `OPEN_JOINT_FULL` | fully open |
| `CLOSE_JOINT_SMALL` | closed a little |
| `CLOSE_JOINT_LARGE` | closed most of the way |
| `CLOSE_JOINT_FULL` | fully closed |

## DROID tasks

The REALM10 twins (`realm/config/tasks/REALM_DROID10_TWIN/<task>/default.yaml`), each on its own rebuilt 1.x stage
(REALM10 twins); robot `DROID`, 15 Hz control. IDs are the `--task_id` values. Tasks 8 and
9 (the drawers) run on DROID only; other robots refuse them. Refusals come from
`UNSUPPORTED_BY_PERTURBATION` (keyed by task type).

| ID | Task | Skill | Success when | Refused settings |
| ---: | --- | --- | --- | --- |
| 0 | [`put_green_block_into_bowl`](#0-put_green_block_into_bowl) | `put` | released on or inside the target (held for the task's hold steps) | none |
| 1 | [`put_banana_into_box`](#1-put_banana_into_box) | `put` | released on or inside the target (held for the task's hold steps) | none |
| 2 | [`rotate_marker`](#2-rotate_marker) | `rotate` | rotated past the threshold | none |
| 3 | [`rotate_mug`](#3-rotate_mug) | `rotate` | rotated past the threshold | none |
| 4 | [`pick_spoon`](#4-pick_spoon) | `pick` | lifted clear of the table | none |
| 5 | [`pick_water_bottle`](#5-pick_water_bottle) | `pick` | lifted clear of the table | none |
| 6 | [`stack_cubes`](#6-stack_cubes) | `stack` | released on top of the target | none |
| 7 | [`push_switch`](#7-push_switch) | `push` | the switch or lamp is on | `SB-NOUN`, `SB-VRB`, `VSB-NOBJ` |
| 8 | [`open_drawer`](#8-open_drawer) | `open_drawer` | fully open | `SB-VRB`, `VB-MOBJ`, `VSB-NOBJ` |
| 9 | [`close_drawer`](#9-close_drawer) | `close_drawer` | fully closed | `SB-VRB`, `VB-MOBJ`, `VSB-NOBJ` |

### 0. `put_green_block_into_bowl`

- **Prompt:** "put the green block in the bowl"
- **Ladder:** `put`: REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_INTO
- **Objects:** cube → bowl; distractors: corkscrew, table_knife, wineglass, water_glass, bottle_of_wine
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml`

### 1. `put_banana_into_box`

- **Prompt:** "put the banana in the box"
- **Ladder:** `put`: REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_INTO
- **Objects:** banana → box; distractors: orange, lemon, toy_dice1, toy_dice2
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/put_banana_into_box/default.yaml`

### 2. `rotate_marker`

- **Prompt:** "rotate the marker"
- **Ladder:** `rotate`: REACH → GRASP → ROTATED
- **Objects:** marker; distractors: ticket, bowl, jar_of_puree, teaspoon; immutable: plate
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/rotate_marker/default.yaml`

### 3. `rotate_mug`

- **Prompt:** "rotate the mug"
- **Ladder:** `rotate`: REACH → GRASP → ROTATED
- **Objects:** mug; distractors: chocolate_bar, tea_bag, bag_of_cookies
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/rotate_mug/default.yaml`

### 4. `pick_spoon`

- **Prompt:** "pick up the spoon"
- **Ladder:** `pick`: REACH → GRASP → LIFT_LARGE
- **Objects:** teaspoon; distractors: can_of_soda, half_apple, beaker; immutable: plate, tray
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/pick_spoon/default.yaml`

### 5. `pick_water_bottle`

- **Prompt:** "pick up the water bottle"
- **Ladder:** `pick`: REACH → GRASP → LIFT_LARGE
- **Objects:** bottle_of_water; distractors: lid, orange, bowl; immutable: frying_pan
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/pick_water_bottle/default.yaml`

### 6. `stack_cubes`

- **Prompt:** "stack the green block on the yellow block"
- **Ladder:** `stack`: REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_ONTO
- **Objects:** cube → cube2; distractors: toy_dice2, cube4; immutable: toy_dice1, cube3
- **Refused settings:** none
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/stack_cubes/default.yaml`

### 7. `push_switch`

- **Prompt:** "push the light switch"
- **Ladder:** `push`: REACH → TOUCH → TOGGLED_ON
- **Objects:** light_switch
- **Refused settings:** `SB-NOUN`, `SB-VRB`, `VSB-NOBJ`
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/push_switch/default.yaml`

### 8. `open_drawer`

- **Prompt:** "open the top drawer"
- **Ladder:** `open_drawer`: REACH → TOUCH_AND_MOVE_JOINT → OPEN_JOINT_SMALL → OPEN_JOINT_LARGE → OPEN_JOINT_FULL
- **Objects:** drawer
- **Refused settings:** `SB-VRB`, `VB-MOBJ`, `VSB-NOBJ`
- **No-skill credit:** touching the cabinet earns REACH and TOUCH_AND_MOVE_JOINT (the stage needs no joint motion: the 1.x rule); a push across the front earns nothing beyond. A sweep across the front earns nothing beyond on PhysX (the hand is stopped at the carcass, so this is path-dependent) and OPEN_JOINT_SMALL in 16/16 on Newton (R1.6, measured; a stated property like close_drawer's sweep: the fingers hook behind the handle posts and drag the drawer 40-45 mm; [Known issues](Known-Issues.md)). Stated limitations (R1.4, PhysX at 200 N s/m): the end of the pull brings j4 to the EE controller's 0.3 rad joint-limit keep-out, and a slow pull (0.02-0.028 m/s) reaches FULL only at steps 417-483 of 500.
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/open_drawer/default.yaml`

### 9. `close_drawer`

- **Prompt:** "close the top drawer"
- **Ladder:** `close_drawer`: REACH → TOUCH_AND_MOVE_JOINT → CLOSE_JOINT_SMALL → CLOSE_JOINT_LARGE → CLOSE_JOINT_FULL
- **Objects:** drawer
- **Refused settings:** `SB-VRB`, `VB-MOBJ`, `VSB-NOBJ`
- **No-skill credit:** a hand brushing the open drawer can push it in by tens of mm and earn up to CLOSE_JOINT_SMALL (openness < 0.875); never a later stage or success.
- **Config:** `realm/config/tasks/REALM_DROID10_TWIN/close_drawer/default.yaml`
