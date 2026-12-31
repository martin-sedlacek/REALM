# Task catalogue

![The ten DROID tasks under Default (in ID order 0–9)](../images/readme_tasks.jpg)

A task succeeds (`binary_SR` = 1) when the last stage of its ladder holds; `task_progression` is the fraction
of stages reached (exact thresholds in [Scoring predicates](Evaluating-Policies.md#scoring-predicates)).

## Primitive skills

Each DROID10 task is **atomic** — it evaluates a single primitive manipulation skill rather than a multi-step
long-horizon chain. The ten tasks span **7 primitive skills**:

| Skill | What the policy must do |
| --- | --- |
| `put` | Grasp the main object, lift it, carry it to a receiver container (bowl or box), and release it inside |
| `pick` | Grasp the main object and lift it cleanly off the support surface (≥ 3 cm) |
| `rotate` | Grasp the main object, turn it past the target angle, and release it upright/standing |
| `push` | Reach and press an articulated toggle (wall light switch) until it flips on |
| `stack` | Grasp the main block, carry it over the target block, and release it resting on top |
| `open` | Make contact with a closed articulated drawer and pull it open past 95 % of its travel |
| `close` | Make contact with an open articulated drawer and push it closed past 95 % of its travel |

## Stage ladders

| Task type | Ladder |
| --- | --- |
| `put` | REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_INTO |
| `pick` | REACH → GRASP → LIFT_LARGE |
| `rotate` | REACH → GRASP → ROTATED |
| `push` | REACH → TOUCH → TOGGLED_ON |
| `stack` | REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_ONTO |
| `open` | REACH → TOUCH_AND_MOVE_JOINT → OPEN_JOINT_SMALL → OPEN_JOINT_LARGE → OPEN_JOINT_FULL |
| `close` | REACH → TOUCH_AND_MOVE_JOINT → CLOSE_JOINT_SMALL → CLOSE_JOINT_LARGE → CLOSE_JOINT_FULL |

| Stage | Reached when |
| --- | --- |
| `REACH` | a finger comes within reach of the main object |
| `GRASP` | both fingers touch it and the gripper has closed on it |
| `LIFT_SLIGHT` | lifted a few centimetres |
| `LIFT_LARGE` | grasped and held off the table (3 cm) |
| `MOVE_CLOSE` | carried next to the target (for `put`: within 0.125 m of the target's box) |
| `PLACE_INTO` | released on or inside the target (held for the task's hold steps) |
| `PLACE_ONTO` | released on top of the target |
| `ROTATED` | turned past the threshold, left standing and released |
| `TOUCH` | touched |
| `TOGGLED_ON` | the switch or lamp is on |
| `TOUCH_AND_MOVE_JOINT` | touched while the joint moves the task's way by more than 2.5 % of its range |
| `OPEN_JOINT_*` / `CLOSE_JOINT_*` | drawer opened / closed past the `SMALL` (12.5 %), `LARGE` (65 %), or `FULL` (95 %) threshold |

## DROID tasks

The ten REALM10 twin tasks (`realm/config/tasks/REALM_DROID10_TWIN/<task>/default.yaml`), each on its own
rebuilt 1.x stage (`realm/config/stages/twin_<task>.yaml`); robot `DROID`, 15 Hz control. IDs are the
`--task_id` values. Refusals come from `UNSUPPORTED_BY_PERTURBATION` (keyed by task type).

| ID | Task | Skill | Default prompt | Support (top z) & target | Distractors *(immutables)* | Refused settings |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `put_green_block_into_bowl` | `put` | "put the green block in the bowl" | breakfast table (0.797 m): cube → bowl | corkscrew, table_knife, wineglass, water_glass, bottle_of_wine | none |
| 1 | `put_banana_into_box` | `put` | "put the banana in the box" | coffee table (0.780 m): banana → cardboard box | orange, lemon, toy_dice1, toy_dice2 | none |
| 2 | `rotate_marker` | `rotate` | "rotate the marker" | kitchen counter (0.899 m): marker laid flat | ticket, bowl, jar_of_puree, teaspoon *(plate)* | none |
| 3 | `rotate_mug` | `rotate` | "rotate the mug" | office countertop (0.745 m): mug | chocolate_bar, tea_bag, bag_of_cookies | none |
| 4 | `pick_spoon` | `pick` | "pick up the spoon" | breakfast table (0.799 m): teaspoon | can_of_soda, half_apple, beaker *(plate, tray)* | none |
| 5 | `pick_water_bottle` | `pick` | "pick up the water bottle" | dining table (0.736 m): bottle in frying pan | lid, orange, bowl *(frying_pan)* | none |
| 6 | `stack_cubes` | `stack` | "stack the green block on the yellow block" | breakfast table (0.756 m): cube → cube2 | toy_dice2, cube4 *(toy_dice1, cube3)* | none |
| 7 | `push_switch` | `push` | "push the light switch" | cabinet top (1.200 m): wall rocker switch | none | `SB-NOUN`, `SB-VRB`, `VSB-NOBJ` |
| 8 | `open_drawer` | `open` | "open the top drawer" | breakfast table (0.566 m): cabinet, top closed | none | `SB-VRB`, `VB-MOBJ`, `VSB-NOBJ` |
| 9 | `close_drawer` | `close` | "close the top drawer" | breakfast table (0.566 m): cabinet, top open | none | `SB-VRB`, `VB-MOBJ`, `VSB-NOBJ` |

- **Drawer notes:** Slow pulls (< 0.03 m/s) on `open_drawer` approach the 500-step horizon, and brushing an open drawer on `close_drawer` can earn `CLOSE_JOINT_SMALL` (never success); see [Known issues](Known-Issues.md).

## Adding a custom task

See [Tools — Task and scene authoring](Tools.md#task-and-scene-authoring) for the full workflow, or follow the
short version:

1. Copy an existing task YAML under `realm/config/tasks/REALM_DROID10_TWIN/<your_task>/default.yaml` and
   reference a stage YAML under `realm/config/stages/`.
2. Set `task_type` to one of the supported ladder types above (or add a ladder in
   `realm/config/tasks/task_progressions.yaml`).
3. Run it directly with `--task REALM_DROID10_TWIN/<your_task>/default.yaml` (no code edit needed), or
   append it to `SUPPORTED_TASKS` in `realm/run/eval.py` to assign a `--task_id`.
