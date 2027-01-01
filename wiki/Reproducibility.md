# Reproducibility

To reproduce the published paper tables, check out `v0.1.1` (the OmniGibson 1.1.1-era release).
Starting from `v1.5`, REALM uses a different physics engine, renderer, objects, stages, and robot model, so results are not directly comparable and should not be pooled across these versions.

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

## Determinism

- **Seeded scene plans:** `--seed` (default `1234`) deterministically generates all scene randomization — objects,
  poses, scales, physics overrides, cameras, lights, and instructions — before simulation starts. Each `(task, rollout)`
  derives its own RNG stream, so rollout *k* has the exact same scene regardless of `--num_envs`, host CPU, or physics
  engine.
- **Physics & rendering:** On PhysX, same-seed runs with the same `--num_envs` are bit-identical. Changing
  `--num_envs`, resuming mid-run, using Newton, or switching GPUs/drivers can introduce minor floating-point
  differences in contact-rich rollouts; compare across those setups statistically over the full repeat budget.
- **Resuming runs:** Resuming keeps the same seed and scene plans, skipping already-completed episodes.
- **Reporting:** Record the REALM `VERSION` (logged in every run), `--seed`, `--sim_preset`, `--num_envs`, GPU/driver,
  and policy checkpoint settings when reporting results.
