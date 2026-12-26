# Reproducibility

| Target | Checkout |
| --- | --- |
| Published paper tables | `v0.1.1`, OmniGibson 1.1.1-era release |
| Last OmniGibson 3.9.1 line | `v1.0.0` |
| Isaac Lab (DROID) | `v1.5.0`, with its assets, seed and execution settings |

These are different measurements: 1.5 changes the physics engine, renderer, objects, stages and robot model.
Do not pool results across these versions.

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

DROID planning consumes one seeded `numpy.random.Generator` across ordered waves. All scene randomization occurs before
execution: objects, placement, scale, physics overrides, cameras, lights and language are journaled.

Reproduce plans with the same source, configuration, candidate ordering and arguments. Reordering or removing
draws, or adding catalogue entries, changes later choices and needs benchmark review; the plan goldens
(`tests/test_plan_golden.py`) catch it on the host. A plan does not depend on the wave size; the journal records the
wave layout, so journals of different wave sizes or devices are not byte-identical.

Resume keeps the seed, repeat count, wave size and source unchanged. It replans, skips committed rollouts and
trims interrupted tails; interrupted simulator and policy state restart ([Resume](Running-Evaluations.md#resume)).

### Plans do not depend on the host CPU

Plan-building arithmetic goes through `realm/common/plan_math.py` (no BLAS or SIMD ufuncs on a plan value), so a
seed plans the same bits on every x86-64 host; `tests/test_host_arithmetic.py` guards it.

## Record every experiment

Also retain the exact command, source archive, SIF checksum/build details, external asset
revisions/hashes, GPU/driver, policy checkpoint, normalization and server settings.
A local manifest cannot authenticate a remote checkpoint. Cluster `metadata.json` supplements
episode journals; it does not replace them.

## Validate and compare

```sh
uv run python -m realm validate --out tmp/verification/validate.json
```

Host validation compiles 161 DROID plan cells (all 10 twins x 17 settings minus the 9 cells whose perturbation
the task type does not support). `--assets` additionally checks installed references.
Compilation does not establish physical success or instruction grounding.

### Wave composition on PhysX

The envs of a wave share one simulator, so a change in one env can reach the others:

- Repeats of one wave are bit-identical, with or without `--deterministic`.
- Ordinary contact does not couple envs: holding one env 5 cm (or 0.1 mm) higher in a fingertip-push cell changed
  none of the other 15 envs and no report row.
- A runaway contact can: when a press drove a gripper past its stop, the same change altered 13 of 15 other envs
  within a few dozen steps and 5 report rows. On the release tree that press no longer runs away (1 env moved by
  7.7e-6, no report row changed).
- Newton: not measured (`--deterministic` is not available for DROID there).

Rule: per-env equality across wave compositions (`--num_envs`, shards, resume cuts, a built versus a reused scene)
is expected for contact-poor rollouts and not to be demanded of contact-rich ones; compare those by rates with
their counting noise.

GPU physics/rendering and trained servers can vary across devices, drivers and runs.
Report statistical performance with the declared repeat budget; separately inspect policy images,
videos and contacts. Numerical trajectory equality cannot establish image equivalence.

## Version boundaries

`VERSION` (1.5.0) is the release source of truth and is recorded in every plan. Intentional changes
to the measurement (predicates, asset extents, catalogue membership, random draws) need review
and a VERSION bump; record the source identity of every run.

