# G1D policy parity with Chiral (2026-11-13)

Investigation of a reported G1D policy score gap between REALM and Chiral. Status: investigated, cause not
reproduced; the controlled policy experiment at the end is still owed. No controller, asset or collider was
changed by it.

Current REALM G1D uses Chiral's identified joint parameters. Missing sys-ID is **not supported
as the explanation for the reported score gap on current main**: both host values and PhysX
readbacks match. The simulators are nevertheless not behaviorally identical. The largest
measured control discrepancy is the gripper speed limit, not arm tracking.

Maintainer-reported scores: `collect_eggs` 68% → 39%; `find_green_blocks` 16% → 23%.
The second task improves. These are reported scores, not independently reproduced here.
The exact policy checkpoint, inference settings, episode counts, launch commands and evaluation
artifacts were not supplied, so the 29-point eggs loss cannot yet be attributed causally.

## Transferred tasks found

- `realm/config/tasks/G1/collect_eggs.yaml`
- `realm/config/tasks/G1/find_green_blocks.yaml`

Both parsed YAML documents match Chiral `554fb5e` exactly; only an import comment differs.
Their prompts, object identities, positions, dimensions and rubric options agree. All four
referenced registry entries also match: `egg/qopwgx`, `egg/brkitw`, `tray/glwebh`,
`storage_box/bwbpvg`. Across the current shared task catalogue, 71 specs have matching paths
and identical parsed content in Chiral; three current specs have no same-path upstream file.
Chiral itself imported these tasks from the original REALM task set.

## Direct runtime comparison

Four independent PhysX + Kit probes: Chiral versus REALM for both tasks, `G1D`, seed 0,
one environment, studio, quality rendering, four native 640 × 480 policy cameras. REALM's
`--full-res` (`REALM_FULL_RES=1`) restores native resolution for this comparison. Identical 90-step commands
close/open the grippers and perturb both elbows by 0.15 rad. No policy or expert was used.

REALM runtime: frozen `bfc077b` (2.5.7); Chiral: fresh checkout `554fb5e` (remote main unchanged
at fetch). Both use the same installed assets and SDK/container. Only Chiral's data lookup
paths were redirected to the installed mirror; source asset files were not edited. Asset fetches
were restricted to existing files. Jobs `283073`–`283076`, H200-01.

| Component | Comparison |
|---|---|
| Arm KP/KD, armature, static/dynamic Coulomb and viscous friction | Same host values and same native readback on all 14 arm joints |
| Payload configuration | Same 0.5022 kg addition and COM coordinates per hand; native final masses and COM positions agree within 4 nm |
| Payload inertia | Small readback differences remain (maximum matrix component ~3.5e-5 kg m²); Chiral modifies tensors after initialization, REALM authors full inertia/principal axes before cloning. Do not compare COM orientation quaternions as if their eigenframes were identical |
| Arm motion in the probe | Maximum joint-position difference **0.000624 rad**, ~0.036°; this is free-space tracking, not a loaded grasp test |
| Gripper velocity limit | REALM **0.14 m/s**, Chiral **0.1875 m/s** per driven finger; all other tested drive properties agree |
| Gripper response | Close below 10% / reopen above 90%: **0.200 s versus 0.167 s**, one 30 Hz policy step; peak normalized opening difference **0.218** under the same commands |
| Initial object geometry | Egg/cube positions identical; target box/tray AABB differences below **0.055 mm**; all eight camera-view pairs visually reviewed with matching scene framing |
| Egg/cube mass and colliders | Same native masses and collider types |
| Receivers | Generic REALM collider processing replaces 7/63 tray hulls and 35/124 box hulls with bounding cubes. Tray mass 0.12446 vs 0.11683 kg; box 0.33894 vs 0.32897 kg |
| Default waist | REALM uses the unified articulated asset with a servo-held waist; Chiral's default G1D uses the fixed-waist asset. This distinction is absent on matching waist-controlled profiles |

The gripper difference is a plausible contributor to grasp failures: the same learned lift action
can arrive while the slower fingers are still closing. This is an inference, **not a reproduced
explanation of 68% versus 39%**. A controlled policy run changing only that limit is still needed.
No gain, speed, asset or collider changes were made during this audit.

## Scoring and observation differences to control

REACH, GRASP, lift/move distances, contact threshold and the 15-step final hold agree for these tasks.
The green-block task's explicit `place_check: inside`, including its zero rim margin, uses the
same mathematical test. The eggs task's `place_check: on` is tighter in REALM: it also bounds the
object's bottom above the tray's top by 2 cm, whereas Chiral only supplies a lower bound and
requires contact. This can change recorded success without changing actions; its contribution
requires rescoring the same trajectories, not guessing from task names.

Current REALM defaults to 320 × 240 G1D sensors, while Chiral defaults to 640 × 480. The audit
controls this with full resolution. Prior image-quality review did not establish policy SR parity.
A matching evaluation must also match the robot profile (`G1D` versus `G1D_g1dsort`), policy
checkpoint, prompt, inference seed, horizon, steps, renderer, frame-delivery cadence and any
`BIMAN_*` overrides. The sorting profile changes table height, initial pose, gripper normalization
and cameras; it is not an interchangeable label for the default G1D rig.

Published `origin/georgy/lbm-evals` (`112b424`) contains nominal fallback dynamics and predates
the G1D import (`8057fb2`); that branch was inspected read-only and kept separate. It does **not**
establish which private checkout produced the reported scores. Current main's provenance names
`chiral@554fb5e…:G1D_SYSID`. Missing `sysid_*.json` alone is not evidence of missing identification,
because Chiral's identified values are embedded constants.

## Evidence and next controlled experiment

`tmp/chiral_g1d_audit_20261113/` contains `host_comparison.json`, `task_inventory.json`,
`comparison.json`, four raw runtime JSON/logs, 16 lossless camera PNGs, two comparison sheets,
and reproducible probe/analysis scripts. Runtime joint properties and trajectories are retained.

The next causal check is the same checkpoint, matched episode/inference seeds and recorded
settings on both implementations, then change only gripper speed, followed by separate collider,
waist and scorer comparisons. Keep general engine fixes separate from asset compatibility;
no object-name or scene-specific physics exceptions are appropriate.
