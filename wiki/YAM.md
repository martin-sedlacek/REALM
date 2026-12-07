# YAM

YAM arms, single and bimanual, on the [shared engine](Shared-Robots.md): PhysX + Kit RTX by default, Newton + OVRTX with
`--sim_preset newton`. Assets, calibration, gain sets and policy contracts come from the `add-yam` revision `afd736a`;
the robot assets ship in `realm/robots/yam/`.

```sh
python -u examples/02_evaluate.py --viz none \
  --robot YAM_crank_bimanual_aligned_pd_control --task DROID10/put_banana_into_box --background room:office \
  --model_type debug --model_name debug --port 0 --experiment_name yam_smoke \
  --repeats 1 --max_steps 3 --no_record
```

Run inside the container on a GPU node ([Installation](Installation.md)).

## Profiles

| `--robot` | Arms | Arm gains |
|---|---:|---|
| `YAM` | 1 | `high_pd` |
| `YAM_base_pd_control` | 1 | `base` |
| `YAM_crank_bimanual_aligned_pd_control` | 2 | `abc_aligned` (160/20) |
| `YAM_default_bimanual_aligned_pd_control` | 2 | `abc_aligned` (160/20) |

`YAM_specialist`, `YAM_yubi` (single arm, `high_pd`) and `YAM_crank_bimanual_specialist`, `YAM_crank_bimanual_yubi`
(`YAM_crank_bimanual_aligned_pd_control` with its gripper swapped: ABC's crank arm, `abc_aligned`, in ABC's cell: its mount, table edge and cameras)
replace the stock gripper with a [swappable gripper](Grippers.md) and start from ABC's home pose. The two bimanual
profiles are one rig that differs only in its fingers: `YAM_crank_bimanual_aligned_pd_control` carries ABC's crank fingers, `YAM_default_bimanual_aligned_pd_control`
YAM's default fingers (`yam_default_bimanual.usda`: YAMLab's `yam_bimanual.usd` with the bases at the crank's 0.31 m).
Both stand in ABC's cell (mount clamped to the table, 5 cm short of its edge, ABC's 640 x 480 cameras) at ABC's home
with `abc_aligned` gains. The stock YAMLab bimanual profile `YAM_bimanual` was removed; the single-arm profiles keep
YAMLab's arm.
Profiles and gains are defined in `realm/config/robots/yam/profiles.yaml`.

## Actions and observations

- **Actions.** Per arm, six joint targets in radians plus a continuous gripper opening (1 = open); bimanual actions
  put the left arm first. Mapping is by joint name, not PhysX DOF order. Control / physics: 30 / 120 Hz.
- **Fingers.** YAMLab fingers open at [−0.0475, −0.0475] m, crank fingers at [+0.0475, −0.0475] m.
- **Cameras.** Wrist cameras calibrated at 960 x 720 with D405 intrinsics, the top camera at 1280 x 720 with scaled
  intrinsics; the crank's near plane is 2 cm. Observations render at 320 x 240 (wrists) and 320 x 180 (top) unless
  `--full-res` is passed ([Observations](Observations.md)). The gate frame is visual geometry only.
- **Crank cell (ABC).** A variant's own keys override the shared ones (`YamRobot.setting`). The crank variant is ABC's arm and cell: its bases sit 6 mm above REALM's shared table top (`mount_position` z 0.7653 against `table_height` 0.759; versor-tech/versor-abc-sim fits 0.7544 / 0.7581 over a 0.75 m top to the real episodes, abc_sim 1 cm), where the other variants keep the shared 10.5 cm. It also stands 5 cm short of the table's front edge (`table_front_in_torso`; abc_sim: bases at x 0.2525, table from 0.3025), not the shared 12 cm: ABC lays bottles up to its edge, and on the shared offset ABC-DiT pushed the one there off the table onto the rig (bottles DiT: PhysX 6/20 -> 10/20, Newton 2/20 -> 6/20; the table itself is unchanged). The top camera hangs off `base_link`, so it moves with the rig (0.944 m over the bases, as in ABC). Its fingers carry the pad material of versor's real-episode twins, friction 2.0 combined `max` (`pad_friction`, `friction_combine`; abc_sim 4.0; nothing is measured on hardware). `REALM_GRIPPER_PAD_FRICTION` and `REALM_GRIPPER_FRICTION_COMBINE` override it as they do for the [swappable grippers](Grippers.md). Its cameras are ABC's: fovy 58° at 640 × 480 (focal 433 px; versor's real-episode fits 57.85°), the top camera centred over the bases (the shared calibration's 390–392 px render 63°: ABC-DiT then missed the bottle farthest out, 8 cm wide of it). REALM's top view of an ABC layout overlays abc_sim's object for object.

## Policies

- **`openpi_yam`** uses the `yam_pi05` contract: 14-value normalized state, 16:9 crops and 224 x 224 letterboxed images.
- **`yamlab`** uses the original LeRobot keys and finger positions in metres.
- Both need a bimanual profile and a matching trained server. G1 UnifoLM / LBM adapters are not YAM controllers.

## ABC-DiT and ABC-VLA

`--policy abc` (`tooling/bimanual/eval_policy.py`, `realm/inference/abc_client.py`) runs ABC's released
policies (amazon-far/abc d0832d1) through ABC's own server on `YAM_crank_bimanual_aligned_pd_control`:

```sh
# on the node, from the ABC checkout
uv run --no-sync deploy/serve_policy.py --policy.checkpoint-path=cache/abc_dit_xl_200k_model.pt --port 8765
# in the container
python -u -m tooling.bimanual.eval_policy --robot YAM_crank_bimanual_aligned_pd_control --policy abc \
  --port 8765 --task ABC/put_plastic_bottles_in_bin --episodes 2 --num_envs 1 --horizon 15 --max_steps 3540
```

State and actions pass through (ABC's 14 values are REALM's layout: six joints and an opening per arm,
1 = open, absolute targets); the three views go back to ABC's 640 × 480. Chunking is ABC's sim evaluation:
15 of 30 actions executed, each query 4 steps early on those 4 actions (RTC). Each episode first ramps
the arms to ABC's `init_q` (2.5 s, no query).

The tasks carry the prompts the multi-task 200k checkpoint trained under (abc_sim/README.md). ABC's
single-task sim finetunes trained under their own, so a finetune runs with `REALM_ABC_PROMPT` set to it,
which every query then carries instead of the episode's (plans and reports keep the task's prompt):
`finetuned_sim/sim_put_the_plastic_bottles_in_the_bin` takes `sim put the plastic bottles in the bin`,
`finetuned_sim/sim_load_the_plates_into_the_dish_rack` `sim load the plates into the dish rack` (the
checkpoint's directory name, as ABC's README tabulates them).

The `ABC` suite holds ABC's four sim tasks, written by `scripts/build_abc_scene.py` from abc_sim's compiled
model for its first randomizer draw (seed 0): the objects as USD in `custom_assets/abc/` (ABC's meshes,
convex colliders and frictions; Apache-2.0, redistributed in versor-tech/versor-abc-sim), the layout
relative to ABC's arm bases, the prompt the ABC-DiT multi-task checkpoint trained the scene under. They run
in REALM's shared scene and score with ABC's own evaluators (`abc_sim/task_eval`, the task spec's `evaluator_name`),
as the task's `rubric.success` ([Adding a task](Adding-a-Task.md#3-give-it-a-ladder)): `build_abc_scene.py` measures
each layout's geometry with the evaluator itself (ABC randomizes scale per seed) and writes it in REALM's object
frames. Success is ABC's `ever_success`: every object passes at one control step, no release or hold, and the
episode ends there, as ABC's rollout does. `placed_fraction` is ABC's reward (the fraction of objects passing);
REALM's ladders (`put_all`, `upright`, `hang`) still give `task_progression` up to the last stage.

| Task | ABC evaluator | Each object passes when |
|---|---|---|
| `put_plastic_bottles_in_bin` | `put_bottles_in_bin` | its mass centre is in the bin's cone (from its collision hull, local y up), up to rim + the bottle's reach |
| `load_plates_into_dish_rack` | `dishrack_plates_in_rack` | its joint origin is in the rack's box (+ 0.05 m, z −0.06 to 0.45 m), its normal within \|z\| ≤ 0.55, it touches the rack and no finger touches it |
| `turn_mug_right_side_up` | `mug_flip_upright` | its z axis has world z ≥ 0.95 and it is at most 0.03 m above its height at reset |
| `hang_mug_on_mug_rack` | `mug_on_rack` | its origin is within 0.115 m of the tree's trunk axis, in the tree's height band |

ABC's evaluators read each free joint's body; REALM's object is the body under it that carries the geoms, so every
point and axis is moved into that frame. Checked on the host (`tests/test_task_success.py`): ABC-DiT's own 10 bottles
rollouts score step for step as abc_sim scored them (19,553 steps, 8 successes at the same step). The plates' contacts
are REALM's: the rack contact from each plate's own sensor (0.05 N), the finger contact from the finger links'
sensors; abc_sim counts any MuJoCo contact. Replaying the plates rollouts with contacts recomputed by
`mj_forward` from the recorded state, REALM agrees with abc_sim's evaluator on every step (39,701). The ABC
layouts' plans carry the success in their task spec: their draws are unchanged.
ABC evaluates up to 3540 control steps (bottles) and 6000 (plates).

Appearance. abc_sim's rgba and textures are display (sRGB) values; `build_abc_scene.py` writes their linear values
into the USD colours and reads the textures as sRGB (versor-abc-sim stores abc_sim's colours the same way: the bin's
rgba 0.1 0.1 0.25 as 0.0100 0.0100 0.0509). The tasks' table is the real cell's tabletop, versor-abc-sim's
reconstruction (`scene.table_rgba`, `REAL_TABLE` in the script), not abc_sim's white. To measure what appearance
alone does to a policy, `BIMAN_LOOK=abc_sim` (a diagnostic, never a default) draws REALM's scene as abc_sim renders
its cell: a white table, no floor and an unseen dome (a black backdrop), abc_sim's lights (an even ambient dome and one
directional light straight down, hard shadows) and the robot's OmniPBR materials in abc_sim's arm grey.
`REALM_ABC_DUMP=<dir>` saves env 0's first ABC-DiT query, each view as rendered and as sent, as PNG.
The container reads the staged registry: an asset missing there spawns as a placeholder box (merge entries
with `realm.assets.registry_text.merge_entries`).

### ABC on Newton: what decides success (2026-11-21)

Newton 1.6.1 + OVRTX, `YAM_crank_bimanual_aligned_pd_control` (REALM's gains, pads and physics), ABC-DiT through
`--policy abc`, abc_sim's own success tests (`rubric.success`); bottles and plates the finetuned checkpoints over
seeds 0-9, mug upright the pretrained 200k over 10 episodes. Every zero traced to appearance, none to physics:

- **Camera bug (fixed):** the crank rig took ABC's 640 x 480 intrinsics but the shared 1280 x 720 /
  960 x 720 sensors; at `--full-res` the top focal lengths were scaled 2 x 1.5 and Omniverse renders their average
  (non-square pixels), a wrong field of view. It now renders ABC's 640 x 480. Bottles rose one or two successes
  on every setting.
- **Plates need abc_sim's look:** `BIMAN_LOOK=abc_sim` alone takes them from 0/10 to 3/10 (placed 0.08 -> 0.58), at
  full and at default resolution. abc_sim's drives (a diagnostic profile, since removed: 0/10), pad friction 4.0
  with abc_sim's own colliders and masses (`REALM_COLLIDER_RULES=off`, 0/10), or both with the look (3/10) add nothing.
- **Mug upright needs the default observation size:** 4/10 at 320 x 240 (the client upscales to 640 x 480) against
  0/10 at 640 x 480. The views differ only in sharpness (Laplacian variance 10x lower), not in framing or exposure;
  abc_sim's ray tracer draws less fine detail than RTX.
- **Bottles** prefer full resolution: 4/10 (REALM look) and 5/10 (abc_sim look) against 2/10 and 3/10 at the default
  size; PhysX 5/10 at full resolution (placed 0.91 against Newton's 0.71-0.74).
- **versor-abc-sim scenes (removed 2026-11-22, maintainer):** taken whole from their real-episode twins on their own
  rig, they never beat the crank: bottles 3/10, plates 0-1/10, mug upright 0/10 (Newton). ABC runs on
  `YAM_crank_bimanual_aligned_pd_control` only.

No setting wins every task: bottles at full resolution, plates with the abc_sim look, mug upright at the default size,
each 30-50 %. Videos: `videos_newton/abc_ours`, `videos_newton/abc_versor` (one folder per setting, `results.txt`).

## Verification boundary

Host checks cover joint and gripper mapping, calibration and plan contracts; CPU USD checks cover source hashes,
limits, planning geometry and collision filtering. `tooling/robots/inspect_yam.py` regenerates the measured reset-hand
snapshot from the USD joint frames.

The `yam` gate ([Verification](Verification-Protocol.md)) exercises every action column, gripper travel and camera
size on all five stock profiles. Rendered mounts, contacts and a trained policy's closed loop still need inspection;
results from the old runtime, binary-gripper scores and the historical PD fit do not validate this runtime.
