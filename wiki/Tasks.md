# Tasks and Skills

**Skills** are designed to evaluate a single general aspect of manipulation, regardless of the scene and object. **Skills** are combined with specific **objects** to form **tasks**. Tasks that evaluate one skill on one object are called **atomic**, while tasks with multiple skills or objects are called **composite**.

## Skills

The table below lists all 7 manipulation skills currently evaluated, together with the final goal and the sequential rubric of predicates that must be achieved. A task succeeds (`binary_SR` = 1) when the last stage of its rubric holds, with `task_progression` representing the fraction reached.

| Skill | Goal | Rubric |
| --- | --- | --- |
| `put` | Grasp the main object, lift it, carry it to a receiver container (bowl or box), and release it inside | `REACH` → `GRASP` → `LIFT_SLIGHT` → `MOVE_CLOSE` → `PLACE_INTO` |
| `pick` | Grasp the main object and lift it cleanly off the support surface (≥ 3 cm) | `REACH` → `GRASP` → `LIFT_LARGE` |
| `rotate` | Grasp the main object, turn it past the target angle, and release it upright/standing | `REACH` → `GRASP` → `ROTATED` |
| `push` | Reach and press an articulated toggle (wall light switch) until it flips on | `REACH` → `TOUCH` → `TOGGLED_ON` |
| `stack` | Grasp the main block, carry it over the target block, and release it resting on top | `REACH` → `GRASP` → `LIFT_SLIGHT` → `MOVE_CLOSE` → `PLACE_ONTO` |
| `open` | Make contact with a closed articulated drawer and pull it open past 95 % of its travel | `REACH` → `TOUCH_AND_MOVE_JOINT` → `OPEN_JOINT_SMALL` → `OPEN_JOINT_LARGE` → `OPEN_JOINT_FULL` |
| `close` | Make contact with an open articulated drawer and push it closed past 95 % of its travel | `REACH` → `TOUCH_AND_MOVE_JOINT` → `CLOSE_JOINT_SMALL` → `CLOSE_JOINT_LARGE` → `CLOSE_JOINT_FULL` |


### Predicates

| Predicate | Success check |
| --- | --- |
| `REACH` | A finger comes within `0.10 m` of the main object, or touches it (touch-only for drawers and lids) |
| `TOUCH` / `GRASP` | Both fingers touch the main object; `GRASP` also requires gripper closure `≥ 0.25` |
| `LIFT_SLIGHT` / `LIFT_LARGE` | Grasped and lifted off the surface (`SLIGHT`: `1 cm` rise / `5 cm` move; `LARGE`: `3 cm` rise / `10 cm` move) |
| `MOVE_CLOSE` | Carried within `0.125 m` of the target (for `put`: of the target's bounding box) |
| `PLACE_INTO` / `PLACE_ONTO` | Released inside / on top of the target (held for the task's hold steps) |
| `ROTATED` | Turned past `1.1 rad` in the table plane, tilted `≤ 20°` from reset, and released |
| `TOGGLED_ON` | Switch or lamp flipped past its on threshold |
| `TOUCH_AND_MOVE_JOINT` | Touched while the joint moves the task's way by `> 2.5 %` of its range |
| `OPEN_JOINT_*` / `CLOSE_JOINT_*` | Drawer opened / closed past `12.5 %` (`SMALL`), `65 %` (`LARGE`), or `95 %` (`FULL`) |

## Task sets

### 1. DROID10

![The ten DROID10 tasks under Default (in ID order 0–9)](../images/readme_tasks.jpg)

A set of 10 common tasks from the DROID dataset. The scenes in the default setting (including camera poses) are modelled after existing DROID for 8/10 tasks, see table below for details.

| ID | Task | Instruction | Skill | Type | Distractors | DROID episode |
| ---: | --- | --- | --- | --- | :---: | --- |
| 0 | `put_green_block_into_bowl` | "put the green block in the bowl" | `put` | atomic | 5 | `ep_001042` |
| 1 | `put_banana_into_box` | "put the banana in the box" | `put` | atomic | 4 | `ep_024104` |
| 2 | `rotate_marker` | "rotate the marker" | `rotate` | atomic | 4 | `ep_032740` |
| 3 | `rotate_mug` | "rotate the mug" | `rotate` | atomic | 3 | `ep_070045` |
| 4 | `pick_spoon` | "pick up the spoon" | `pick` | atomic | 3 | `ep_000697` |
| 5 | `pick_water_bottle` | "pick up the water bottle" | `pick` | atomic | 3 | `ep_002603` |
| 6 | `stack_cubes` | "stack the green block on the yellow block" | `stack` | atomic | 2 | `ep_002212` |
| 7 | `push_switch` | "push the light switch" | `push` | atomic | 0 | `ep_001505` |
| 8 | `open_drawer` | "open the top drawer" | `open` | atomic | 0 | *custom* |
| 9 | `close_drawer` | "close the top drawer" | `close` | atomic | 0 | *custom* |

## Adding a custom task

Tasks are defined by YAML files in `realm/config/tasks/` and contain information about the objects, scenes, skills used, and the text instruction. See [Tools — Task and scene authoring](Tools.md#task-and-scene-authoring) for the full workflow description of creating new tasks.
