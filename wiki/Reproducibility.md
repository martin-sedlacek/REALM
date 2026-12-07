# Reproducibility

| Target | Checkout |
|---|---|
| Published paper tables | `v0.1.1`, OmniGibson 1.1.1-era release |
| Last OmniGibson 3.9.1 line | `v1.0.0` |
| Current Isaac Lab experiments | Same 2.5 source/configuration, assets, seed and execution settings |

These are different measurements. The port changes physics, renderer, objects, stage and robot.
Do not pool paper, 1.x or different 2.x releases. Original scope remains incomplete;
see [Benchmark parity](Benchmark-Parity.md).

## Paper results

Use a separate checkout of `v0.1.1` for the published experiment. Its budget was
10 tasks × 16 settings × 25 repeats = **4,000 rollouts per model**, with 800 steps per rollout.
Each setting row averages over the 10 tasks. GR00T N1.5 used a custom fine-tuned checkpoint,
not the public base model.

| Perturbation | **$\pi_0$** | **$\pi_0$-FAST** | **GR00T N1.5** |
|:---|:---:|:---:|:---:|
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
Interrupted simulator and policy state restart. See [Logging](Logging.md) for manifests and the
commit boundary; old runs without manifests require fresh cells.

### Plans do not depend on the host CPU

numpy chooses CPU-specific code when it loads. Its bundled OpenBLAS (0.3.34 in numpy 2.5.2) runs SkylakeX kernels on
an AVX-512 node (l40s-03, Xeon 6760P) and Haswell kernels on an AVX2 one (login01, Xeon 6710E), and on AVX-512 numpy
evaluates `exp` / `log` with its own vector code instead of the C library (libm). Until 2026-11-20 two plan values
went through such code: `np.linalg.inv` in the G1 raised-start IK (`twin_transfer.raised_start` -> `ArmIK.solve`;
`transfer.start` of every G1D plan differed by <= 6.5e-16 rad, at most 47 ulp, values near zero) and `np.exp` in the
B-HOBJ draw (pick_spoon `max_velocity_scale` by 1 ulp). Discrete decisions were identical; the plan hashes were not,
so `test_plan_golden` passed on login01 and failed on l40s-03.

Plan-building math now goes through `realm/plan_math.py` (planner decision A40): inverses and solves by Gauss-Jordan
elimination in a fixed order; dot products and norms as sequential sums (what OpenBLAS `ddot` does below 16 elements,
so those values kept their bits); `exp`, `log`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2` and
`power` through libm per element (numpy's float64 loops for them are libm on an AVX2 host, so those values kept their
bits too); matrix products through `pm.matmul`, which refuses a reduction longer than 4 (rotations and 4x4
transforms; one fused multiply-add chain per element: the Haswell and Zen kernels agree bit for bit on login01, the
non-FMA Sandybridge kernel does not), with `pm.exact_matmul` for longer
ones (the IK's 7-joint Jacobian products). `sqrt`, `+ - * /`, `np.cross`, `np.einsum` (no `optimize`), `np.hypot` and
numpy's reductions are exact or fixed-order and stay as they are. `tests/test_host_arithmetic.py` plans every
twin-matrix cell and every G1D / YAM_bimanual native task at seed 0 with numpy's host-dependent entry points trapped,
reads the source of every function that ran, and fails on `np.linalg`, `@`, `np.dot`, `.dot()`, the SIMD ufuncs and
`x ** y` for a non-trivial exponent; it also pins `plan_math`'s own bits. The fix moved `transfer.start` of the 357
ready G1D golden cells (all seeds and kinds; the goldens were regenerated) and no other plan. Verified on an
AVX-512 node (l40s-02, Xeon 6760P, CPU-only job 310085, 2026-11-20): `test_plan_golden` (every seed),
`test_host_arithmetic` and `test_scene_build_order` pass, and the hashes of all 17,544 twin and native plans (every
seed, all four shared robots) equal login01's (Xeon 6710E, AVX2), also with `NPY_DISABLE_CPU_FEATURES` set.

The assumptions behind "same bits": an x86-64-v3 CPU or newer (FMA; every login, compute and CI host), glibc's libm
(2.34 on Clara; a libm with different last bits for these functions would move plans and fail the digest test), and
the locked numpy / scipy. Runtime arithmetic (controllers, simulator, metrics) is out of scope: it is not part of a
plan.

Comparisons run on a node during the week of 2026-11-16, before the fix, were like for like: BASE and NEW were planned
on the same node, so both used the node's plans (<= 47 ulp from login's in a reset posture, identical discrete
decisions).

## Record every experiment

Plan records include version, seed, simulation backend/renderer/rates, device, sensors, performance
flags, Git revision and actual source/configuration SHA-256. DROID records catalogue hashes;
shared records registry hashes, robot provenance and resolved `BimanualKnobs`, including defaults.
A Git revision alone does not identify a dirty worktree.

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

Run the ordered [verification protocol](Verification-Protocol.md), including the GPU determinism
gate. It compares fresh same-seed debug processes for DROID, G1D, bimanual YAM and official G1:
four episodes in two waves, normalized plans, complete reports and finite qpos/actions within
absolute tolerance 1e-6 under `--deterministic`. DROID on Newton cannot run `--deterministic`
(dense solver, nv > 60), so it runs without it and must stay within Newton's fresh-vs-fresh spread:
plans and discrete report columns equal, qpos/actions within 1e-5, motion metrics within 1.6e-3 (+1e-4
relative), SPARC within 0.4. Those bounds come from 5 fresh same-seed pairs of the gate's cell on each of main
`e329e0f` (240 Hz, 2026-11-17) and the 120 Hz tick `d0322a3` (2026-11-18): largest spread qpos/actions 9.5e-7 /
1.3e-6, cart_jerk 3.9e-4 / 5.4e-4, ee_sparc 0.079 / 0.137, joint_sparc_mean 0.049 / 0.016; about 3x the larger
([Performance](Performance.md#measure-on-a-gpu-system)). A one-sample qpos change of 2e-5, a motion column
moved by 3.2e-3, an ee_sparc moved by 0.8 or one stage changed each fail the gate. Missing artifacts fail.
Newton 1.9 (2026-11-26, 8 fresh pairs in realm_a57b989.sif) also moves the solver's high-water marks: `ncon_peak`
140-148, a pair up to 8 apart, `nefc_peak` up to 1 (1.6.1: 150 and 0 every time), trajectories still within
1.3e-6. They are bounded at 24 and 3 contacts / rows; the overflow and drop columns stay exact. The gate remains owed here.
`tests/test_determinism.py --perf SWITCH` compares baseline against one optimization.

### Scope of the determinism gate on Newton

`--deterministic` on Newton pins MuJoCo-Warp's dense Jacobian (`realm/sim/newton_cfg.py`); runs without the flag
keep `auto` and have neither limit below. Under the flag a cell runs only when its scene has nv <= 60 degrees of
freedom per world (nv is per world, not per wave: robot + 6 per free or kinematic body + articulated joints) and its
solver workspace stays within Warp's signed 32-bit index range. Both refusals name the cell
(`realm/sim/newton_dense_limit.py`): the nv check before the solver builds, the index-range overflow at the first
step (seen on G1D `DROID10/put_banana_into_box`, nv 55, 2 envs; it is not predicted from nv). A host census of the
plans (`tooling/physics/nv_census.py`, 2026-11-19) puts 19.6 % of planned rollouts over 60: 78 % of DROID twin
rollouts, 61 % of shared-robot twin rollouts and 93 % of V-SC catalogue cells. So bit-repeatability on Newton is
verified only on the smaller scenes; larger Newton scenes are judged by discrete report columns and rates against
repeated BASE runs, as for DROID above.

### Wave composition on PhysX

On PhysX GPU an env's trajectory is exactly repeatable for the same wave, but it is not independent of the other
envs in the wave. Measured by the cause track (2026-11-18/19) in the PhysX DROID `put_banana_into_box` push cell,
16 envs, every env's gripper pressed into the desk (`tmp/code-quality/cause/`):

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

Re-measured on the merged tree (`028e114` = main `93610e6` + infra-docs, 2026-11-22, holder 313332;
`tmp/code-quality/bigbatch/infra-docs/couple_readout.txt`, read with `infra-docs/onset.py`), same cell and seed,
env 5 held, 16 envs, 360 steps:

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
([Status](Status.md), SB-NOUN contact forces); that probe places each main into the fingers, which is not a
contact-poor state.

GPU physics/rendering and trained servers can vary across devices, drivers and runs.
Report statistical performance with the declared repeat budget; separately inspect policy images,
videos and contacts. Numerical trajectory equality cannot establish image equivalence.

## Version boundaries

`VERSION` (2.5.9) is the release source of truth and is recorded in every plan. Intentional changes
to the measurement (predicates, asset extents, catalogue membership, random draws) need review;
VERSION bumps are parked by the maintainer, so record the source identity of every run.

- **2.4:** back wall/switch support, corrected grasp closure, expanded metrics/failure schema.
- **2.5:** DROID reference controller, shared registry/settings, drawer/hanging/pouring scoring,
  G1 friction/delay, rate-scaled holds and V-BG at ID 16. Generated semantic fallbacks define a
  new distribution where cached variants are absent.

Record source identity even when VERSION is unchanged.
