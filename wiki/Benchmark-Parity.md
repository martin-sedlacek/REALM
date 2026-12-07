# Original REALM capacity audit

The Isaac Lab port can construct and evaluate a generalization matrix, but original REALM parity
is **not established**. The [original repository](https://github.com/martin-sedlacek/REALM) and
[paper](https://arxiv.org/abs/2512.19562) describe two task sets, over 3,500 objects and
real-to-sim validation. Replacing assets, physics and scenes changes the measurement.
Use the paper release to reproduce published numbers; see [Reproducibility](Reproducibility.md).

## Reproduce this audit

```sh
uv run python -m realm audit --out tmp/verification/benchmark-audit.json
uv run python -m realm validate --matrix --out tmp/verification/matrix.json
```

The audit is simulator-free. Its `original_parity_verified: false` is an explicit scope statement,
not a physical test verdict. It reports 10 DROID tasks (the REALM10 twins; the two drawer tasks are
execution-gated), 76 shared task specs, 227 SimReady entries, 100 archived DROID100 defaults and the
DROID policy adapters. The matrix compiles 161 ready DROID cells with 9 declared gates and 23,788 ready shared
cells with 2,834 refusals over 20 robot profiles (`python -m realm validate --matrix`, `c586641`, 2026-11-27). Matrix readiness means dependencies and scoring
paths compile; it does not prove the task is physically solvable or its instruction grounded.

## Open benchmark gaps

| Gap | Evidence and required closure |
|---|---|
| Language grounding | The ten twins have 150 reviewed S-* prompts grounded in gallery/reset images (2026-11-12), including corrected box/fruit/primitive identities. The lexical audit now lists 16 S-MO review candidates, two on the twins (cabinet references for drawers, false positives). The separate shared-task cache still needs visual review. Lexical hints may include false positives and miss other errors. |
| Semantic difficulty | 24 shared specs use generated language instead of cached variants. Those templates retain the explicit object noun, weakening the original indirect-reference tests. Curate task-grounded, unambiguous alternatives and retain intended draw counts. |
| Object distribution | NVIDIA's 2,677-package shipped-category inventory now has a reviewed crosswalk from the original 1.x DROID in-domain category list, including explicit neighbours (2026-11-12). Embedding assignments are removed. Executable OOD pools are 15 measured DROID packages and seven registry models; unknown/broad identities are excluded. The inventory is broader than the 227 measured spawn assets. The split approximates historical familiarity; it does not prove training exposure or reproduce the 1.x object distribution. |
| Second task set | `realm/config/tasks/_legacy_1x/REALM_DROID100/` is an archive. It needs measured assets, executable specs, rubrics and a reviewed perturbation matrix before use. |
| Policy coverage | Active DROID adapters are debug, openpi and DreamZero. GR00T/GR00T_N16/molmoact remain unported; their unregistered prototypes and unused ZMQ transport are preserved in checkpoint `71657c7`. Restore a version-pinned wire/action contract and test real checkpoints. |
| Physical validity | G1 profiles are fixed-base (and parked); only G1D carries an identified arm fit, validated in simulation, not on hardware. DROID reference-law host tests do not establish Isaac response equivalence. Run control, contact, scene, trained-policy and hardware validation. |
| PhysX press into the support (2026-11-19) | DROID, PhysX push probe, 16 envs: with the gripper pressed into the support, 10 and 6 of 16 envs diverge (PHYSICS_DIVERGED) in the two press cells (put_banana_into_box, put_green_block_into_bowl) at today's effective solver iterations 16/1; 0 at 32/1, at about 0.75x physics throughput. Not adopted: 32/1 re-baselines PhysX + Kit, the maintainer's call is pending; 64/1 is closed. See [Status](Status.md#open). |
| Success rule (2026-11-18) | **One success rule for every robot** (P6s2b, 2026-11-18). From P6s2b (iii)-(iv) on, the DROID twins are scored with the same stage holds and LIFT grasp gate as every other robot: the last stage must hold for 0.5 s (8 control steps at DROID's 15 Hz; 15 at 30 Hz, 50 at 100 Hz), HUNG for 3 s, and a task's `rubric:` may override either; a LIFT_* stage passes only while the main object is grasped (`rubric.lift_requires_grasp: false` opts out). Holds are seconds in one table (`realm/environments/ladder.py`, `task_rules`), steps = ceil(seconds x control rate). Since P6s2b (ii) the DROID warm-up is not scored: the ladder, its hold counters and PUSH's lift memory start at the first state the policy observes. Since P6s2b (i) DROID progress is completed stages / K and `task_progression_timestamps` is `{stage: first step}` on both engines. DROID numbers from before these commits are not comparable on success for tasks that end in a placement or a lift. |
| Read point (d3, 2026-11-19) | Since d3 DROID reads contacts and grasps, so `collisions_self` / `collisions_env` and `object_drops`, after the step, as the shared engine always did (and the EE motion columns `cart_*`, `ee_isj`, `ee_sparc`, `ee_speed_*` over the states s_1..s_L, not s_0..s_{L-1}). A contact of the reset / warm-up state is no longer charged to the policy and the last step's state is read. These DROID columns are not comparable with earlier DROID runs at the boundary sample (first and last step); success, stages, timestamps, `qpos` and actions are unchanged. |
| Scoring deviation (deliberate) | ROTATED measures the change of the object's table-plane heading (`predicates.heading_delta`, maintainer decision 2026-11-09). 1.x scored the rotation vector's z component, which reads 0 for a 90° turn combined with half a roll about the long axis. rotate scores are not directly comparable with 1.x. The shared G1/YAM engine scores the same predicates (`realm/environments/predicates.py`), so its rotate and default placement stages follow DROID; its remaining differences (no GRASP closure gate, `place_check` variants, root-pose inputs, stage holds) are listed in [Tasks and perturbations](Tasks-and-Perturbations.md#one-set-of-predicates-for-both-engines). DROID keeps 1.x's TOUCH_AND_MOVE_JOINT for open_drawer, which needs touch but no opening motion. |

Language/asset/distribution corrections change benchmark semantics and require explicit review
and a VERSION bump. Behavior-preserving refactors must retain plans and RNG draw order.
Checkpoint identity and server configuration must also
be recorded by the operator; a local run manifest cannot authenticate remote policy weights.

### What the one success rule changed on the DROID twins (P6s2b shadow ladder, 2026-11-18)

Measured on 609cf1c by scoring every step twice, with today's rule and with the unified one, on the same
inputs. Setup: the 8 twins x {hold, sweep, eesweep, push} probe policies x 16 envs, seed 1234, early end off,
512 rows per preset, 0 PHYSICS_NAN. Scripts and per-row flips are in `tmp/code-quality/p6s2b/`. Probe policies
only; no trained policy was run (P7 is parked).

| Preset | Successes before / after | From the final hold | From the warm-up reset | From the LIFT gate |
|---|---|---|---|---|
| Newton | 15 / 10 | 5 | 0 | 0 |
| PhysX | 6 / 5 | 1 | 0 | 0 |

- Every flip is a final stage that was true for 1-3 consecutive steps (rotate_marker under push, push_switch
  under sweep) and then false again. The shared robots already do not count such a pass.
- 2 of the 5 Newton flips are cut off by the episode end: they first pass at steps 357 / 358 of 360 and are
  still holding at the last step.
- The LIFT grasp gate was exercised by 2 rows per preset only (one Newton row stops at LIFT under it, without a
  success flip) and by no real policy. It is host-tested, not GPU-proven.

**The horizon.** The episode is not extended for a hold in progress: the final hold must complete within
`max_steps`. A success whose hold would complete after the horizon is no success. The rule is the same on both
engines, which share one wave loop (`realm.wave.run_wave`). DROID reads success from the last stage's timestamp,
the shared engine from `run.done`. Pinned both ways on both scorers in `tests/test_one_ladder.py`
(`test_a_hold_must_complete_within_the_horizon_on_both_engines`).

## Throughput without changing the task

The implementation uses persistent vector environments, worker pools, packed state snapshots,
bounded video streaming, batched camera captures and optional true policy batching. These follow
the buffer/worker principles in [PufferLib](https://puffer.ai/docs.html), the native concurrency
model in [MuJoCo](https://mujoco.readthedocs.io/en/3.12.0/python.html), and the pinned Isaac Lab
3.0.0 batch sensor API. Faster ray rendering or a different physics engine requires a separate
benchmark condition; it cannot establish RTX image or controller equivalence.

See [Performance](Performance.md) for A/B commands and remaining costs, and [Status](Status.md)
for measured GPU throughput.
