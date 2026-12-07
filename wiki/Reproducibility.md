# Reproducibility

| Target | Checkout |
| --- | --- |
| Published paper tables | `v0.1.1`, OmniGibson 1.1.1-era release |
| Last OmniGibson 3.9.1 line | `v1.0.0` |
| Current Isaac Lab experiments | Same 2.5 source/configuration, assets, seed and execution settings |

These are different measurements. The port changes physics, renderer, objects, stage and robot.
Do not pool paper, 1.x or different 2.x releases. Original scope remains incomplete;
see Benchmark parity.

## Paper results

Use a separate checkout of `v0.1.1` for the published experiment. Its budget was
10 tasks × 16 settings × 25 repeats = **4,000 rollouts per model**, with 800 steps per rollout.
Each setting row averages over the 10 tasks. GR00T N1.5 used a custom fine-tuned checkpoint,
not the public base model.

| Perturbation | **$\pi_0$** | **$\pi_0$-FAST** | **GR00T N1.5** |
| :--- | :---: | :---: | :---: |
| **Default** | 0.44 | 0.61 | 0.19 |
| **V-AUG** | 0.42 (-0.02 $\downarrow$) | 0.64 (+0.03 $\uparrow$) | 0.19 (-0.00 -) |
| **V-VIEW** | 0.52 (+0.08 $\uparrow$) | 0.70 (+0.09 $\uparrow$) | 0.19 (-0.00 -) |
| **V-SC** | 0.43 (-0.01 $\downarrow$) | 0.60 (-0.02 $\downarrow$) | 0.21 (+0.02 $\uparrow$) |
| **V-LIGHT** | 0.37 (-0.07 $\downarrow$) | 0.54 (-0.07 $\downarrow$) | 0.16 (-0.03 $\downarrow$) |
| **S-PROP** | 0.29 (-0.15 $\downarrow$) | 0.53 (-0.08 $\downarrow$) | 0.21 (+0.02 $\uparrow$) |
| **S-LANG** | 0.36 (-0.08 $\downarrow$) | 0.61 (-0.01 $\downarrow$) | 0.21 (+0.02 $\uparrow$) |
| **S-MO** | 0.35 (-0.09 $\downarrow$) | 0.55 (-0.06 $\downarrow$) | 0.20 (+0.01 $\uparrow$) |
| **S-AFF** | 0.30 (-0.14 $\downarrow$) | 0.55 (-0.06 $\downarrow$) | 0.21 (+0.01 $\uparrow$) |
| **S-INT** | 0.29 (-0.15 $\downarrow$) | 0.54 (-0.07 $\downarrow$) | 0.20 (+0.01 $\uparrow$) |
| **B-HOBJ** | 0.32 (-0.12 $\downarrow$) | 0.38 (-0.23 $\downarrow$) | 0.16 (-0.03 $\downarrow$) |
| **SB-NOUN** | 0.28 (-0.16 $\downarrow$) | 0.39 (-0.22 $\downarrow$) | 0.17 (-0.02 $\downarrow$) |
| **SB-VRB** | 0.36 (-0.08 $\downarrow$) | 0.57 (-0.04 $\downarrow$) | 0.21 (+0.02 $\uparrow$) |
| **VB-POSE** | 0.32 (-0.12 $\downarrow$) | 0.49 (-0.12 $\downarrow$) | 0.07 (-0.12 $\downarrow$) |
| **VB-MOBJ** | 0.38 (-0.06 $\downarrow$) | 0.53 (-0.09 $\downarrow$) | 0.09 (-0.10 $\downarrow$) |
| **VSB-NOBJ** | 0.16 (-0.28 $\downarrow$) | 0.26 (-0.35 $\downarrow$) | 0.09 (-0.10 $\downarrow$) |
| **V-Avg.** | 0.37 (-0.07 $\downarrow$) | 0.54 (-0.08 $\downarrow$) | 0.14 (-0.05 $\downarrow$) |
| **S-Avg.** | 0.30 (-0.14 $\downarrow$) | 0.50 (-0.11 $\downarrow$) | 0.19 (-0.00 -) |
| **B-Avg.** | 0.30 (-0.13 $\downarrow$) | 0.44 (-0.17 $\downarrow$) | 0.13 (-0.06 $\downarrow$) |

## Planning contract

DROID planning consumes one seeded `numpy.random.Generator` across ordered waves.
Shared planning uses its own seeded task/episode contract. All scene randomization occurs before
execution: objects, placement, scale, physics overrides, cameras, lights and language are journaled.

Reproduce plans with the same source, configuration, candidate ordering and arguments.
Reordering/removing draws or adding catalogue entries changes later choices and requires
benchmark review; the G0 plan goldens (`tests/test_plan_golden.py`) catch it on the host. Supported wave modes preserve rollout draw order; structural/global
settings may require serial waves. Journal execution metadata includes wave topology, so journals
need not be byte-identical across different wave sizes or devices.

Resume keeps the seed, repeat count, wave size and local identity unchanged. The engines regenerate
planning and skip committed episodes, trimming interrupted journal/artifact tails.
Interrupted simulator and policy state restart. See Logging for manifests and the
commit boundary; old runs without manifests require fresh cells.

### Plans do not depend on the host CPU

Comparisons run on a node during the week of 2026-11-16, before the fix, were like for like: BASE and NEW were planned
on the same node, so both used the node's plans (<= 47 ulp from login's in a reset posture, identical discrete
decisions).

## Record every experiment

Also retain the exact command, source archive, SIF checksum/build details, external asset
revisions/hashes, GPU/driver, policy checkpoint, normalization and server settings.
A local manifest cannot authenticate a remote checkpoint. Cluster `metadata.json` supplements
episode journals; it does not replace them.

## Validate and compare

```sh
uv run python -m realm audit --out tmp/verification/audit.json
uv run python -m realm validate --matrix --out tmp/verification/matrix.json
```

Host validation compiles 162 DROID plan cells (all 10 twins x 17 settings minus the 8 declared gates; the
parked drawer twins plan but do not execute) and all 76 shared specs.
The shared matrix compiles every task/setting/profile with its rubric, distinguishing ready,
refused and error. `--assets` additionally checks installed references.
Compilation does not establish physical success or instruction grounding.

### Wave composition on PhysX

- Repeats of one wave are bit-identical over 360 steps.
- A change confined to one env (env 5 held instead of pressing) left the other envs bit-identical through step 42
  and changed most of them from step 43, as the press ran away; the difference then grew to radians within a few
  steps and 5-6 verdicts per wave changed (round one; its raw outputs are lost).
- The changed env needs no contact: holding env 5 at two poses 5 cm apart (no robot contact in it in either run;
  tree `acd06d5`, `couple_dz_acd06d5.txt`) changed 13 of the other 15 envs, first at steps 44-55. Their own
  support contact began at step 32 (the report's env-contact flag) and their gripper passed its stop at step 33,
  so they stayed bit-identical for 11-22 steps of contact first. The two that never changed (envs 6 and 14)
  touched their main object from steps 77-78 and were never flagged `PHYSICS_DIVERGED`. 5 of the 15 report rows
  changed (stage, success, progression or fault).
- `--deterministic` (PhysX enhanced determinism) does not change this: those runs were bit-identical to the default
  (`89c1e36`).

- Repeats are bit-identical (control: 0 of 15 other envs changed).
- Ordinary contact does not couple: in the fingertip-push cell (support contact from step 37, main object from 61,
  no runaway) holding env 5 5 cm higher, or 0.1 mm higher, changed 0 of the other 15 envs and 0 report rows.
- The press cell no longer runs away on this tree (no gripper passes its stop), and the same 5 cm change now
  changes 1 of 15 envs (env 0, 7.7e-6 at step 237) and 0 report rows, against 13 of 15 and 5 rows on `acd06d5`.
  The coupling measured above came with the press runaway.
- Newton: not measured. `--deterministic` refused the `rotate_mug` cell (nv 55) at 16 and at 6 envs with the
  index-range overflow (the requested array was larger at 6 envs than at 16), so equality cannot be tested there.

Consequence (kept as the rule; on the current tree only a runaway contact was seen to couple): per-env equality across different wave compositions (`--num_envs`, shards, resume cuts, a built versus a
rebound scene, a parked env held one way or another) is expected for contact-poor rollouts and is not to be
demanded of contact-rich ones; compare those by rates with their counting noise. P2's 1-vs-4-env contact probe
differences (rollouts P2 does not touch: half_apple 918 vs 885, jar 5227 vs 5228) are consistent with this
(Status, SB-NOUN contact forces); that probe places each main into the fingers, which is not a
contact-poor state.

GPU physics/rendering and trained servers can vary across devices, drivers and runs.
Report statistical performance with the declared repeat budget; separately inspect policy images,
videos and contacts. Numerical trajectory equality cannot establish image equivalence.

## Version boundaries

`VERSION` (2.5.9) is the release source of truth and is recorded in every plan. Intentional changes
to the measurement (predicates, asset extents, catalogue membership, random draws) need review;
VERSION bumps are parked by the maintainer, so record the source identity of every run.

- **2.4:** back wall/switch support, corrected grasp closure, expanded metrics/failure schema.

Record source identity even when VERSION is unchanged.
