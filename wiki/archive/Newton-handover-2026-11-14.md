<!-- Archived verbatim from wiki/handovers/2026-11-14-newton-claude.md at a72e430 (2026-11-15). Only relative link targets were rewritten for this directory. -->

> **Archive.** Newton handover of 2026-11-14 00:02 UTC (branch newton-integrity, matrix eb927e9), formerly wiki/handovers/. Superseded: Newton work merged into main and the matrix passes 651/651 at 1f5bc21 (see [Status](../Status.md)).

# Newton handover for Claude — 2026-11-14

Written at approximately **00:02 UTC / 01:02 CET**. User requested an ASAP temporary conclusion and
handover; do not treat this as Newton acceptance or continue launching work on this agent's behalf.
Existing matrix workers remain running for the next operator.

## Temporary conclusion

**Newton is not ready for a full pass.** The expanded checks expose failures that the earlier
finite-state / 1.5 m/s gate missed. At this snapshot, of 2040 requested cells:

| Verdict | Count |
|---|---:|
| PASS | 868 |
| Support / placement review failure | 202 |
| Physics speed-gate FAIL | 5 |
| Partial articulated B-HOBJ | 10 |
| Pending | 906 |
| Live / incomplete | 4 |
| Declared incompatible | 30 |
| Deliberate verb opt-out | 15 |

Counts change as workers finish. Refusals, opt-outs, partials and reviews are not passes. Most
support failures repeat two contexts: marker roll-off and shared pick_spoon's half-apple loss.
A diagnostic-only general contact candidate helps the marker but **does not fix the half-apple**.
No new production physics fix or source asset edit was made in this handoff interval.

The newest native comparison is important: **native MuJoCo also ejects the half-apple** using the
same assembled geometry/settings and replayed controls/forces. Its initial plate impact is worse
than Newton at the same state. Therefore do not describe every observed scene failure as a
Newton-only collider bug. The marker has a separate, demonstrated native/Newton contact difference.

## User scope and boundaries

- Continue Newton integrity, then all 17 perturbation settings on eight active twins for **DROID,
  G1D, YAM, YAM_bimanual, YAM_crank_bimanual**, seeds 0, 1234, 2026.
- No object/scene-specific mass, collider, pose or friction patches. Systematic compatibility
  qualification is allowed; do not hide a failure by manually repairing one asset.
- PhysX + Kit private `main` stays frozen at **2.5.4**, tag `physx-kit-frozen-20261113`; do not rerun it.
- Drawers, G1 rigs, experts and trained-policy success remain parked. Georgy's branch stays separate.
- Prefer persistent interactive allocations; use available H200 rather than wait, L40S if both queued.
- Read `wiki/Status.md`, Architecture, Verification and Benchmark-Parity plus repository AGENTS first.

## Repository / immutable execution source

- Working repository: `/mnt/home_lustre/sedlam56/projects/REALM_v2`.
- Branch: **`newton-integrity`**, VERSION **2.5.9**.
- HEAD before this handover commit: **`6ec77f3`**, pushed to `origin/newton-integrity`. Working tree was clean.
- Frozen full-matrix execution source: **`eb927e9220e0ac4d863e74b9bf78f4f5c90eff07`** at
  `/mnt/home_lustre/sedlam56/projects/REALM_v2_wt_newton_matrix_anchor`.
- Manifest/evidence/gallery: **`tmp/newton_matrix_eb927e9/`** (`manifest.json`, `summary.json`, `index.html`).
- Per-profile reports/logs: `tmp/newton_matrix_eb927e9/workers/<PROFILE>/`.
- Runtime source SHA256: `9bdd89ad81310625ad714a7ce7aa3032da236e941a4e78c0ee059d154f5c12a7`.
- Verification SHA256: `94f7fe2e103c04641a3288d13ddb4ac51e3ff5fa4640c33f34e785ab6de8f779`.
- Plan-builder SHA256: `282c717cbca81712a99efab1ac050d555801d9669752da035c7eff0276903c19`.

Do not edit frozen worktrees. Container Git metadata is unavailable; actual file fingerprints are
checked. Older `230049d`, `6e053bf` and `_r1` campaigns are preserved pilots, not current acceptance.
Exact input plans were reused only with unchanged runtime/version/plan-builder hashes; older-source
execution evidence was not relabelled. Same-source switch probes were copied with `evidence_origin.json`.

## Live jobs — keep ownership clear

Both persistent allocations are on **h200-06**:

| Job | GPUs | Purpose | Slurm displayed end (CET) | UTC end |
|---|---:|---|---|---|
| **284293** | 1 H200 | DROID matrix + sequential overlapping diagnostics | Nov 14 03:50 | **02:50** |
| **284672** | 4 H200 | Four shared-profile matrix workers | Nov 14 05:07 | **04:07** |

These are eight-hour holders, not one batch per cell. They survive finished probes. Do not cancel
an entire allocation to stop one probe; identify and cancel its Slurm **step**. Four-GPU matrix step
was `284672.9`; query current steps before acting. Cold rendering diagnostic step `284672.10` was
cancelled, preserving its logs. The last native CPU replay should already have finished.

Worker launch scripts (ignored, existing):

- `tmp/interactive_debug/full_droid_worker.sh`
- `tmp/interactive_debug/full_matrix_workers.sh`
- `tmp/interactive_debug/run_probe.sh SOURCE_ROOT LOG_DIR [container command ...]`

Per-profile worker manifests have a deliberate breadth-first order: Default across eight tasks,
then physical/structural settings; seed 0 before 1234/2026. Each profile has its own summary to avoid
concurrent writes to one `.tmp` file. Root report should have only one writer at a time.

```sh
squeue -j 284293,284672
scontrol show step 284672
uv run python -m tooling.physics.twin_matrix report --out tmp/newton_matrix_eb927e9
```

For an interactive diagnostic on the one-GPU allocation:

```sh
srun --jobid=284293 --overlap --ntasks=1 --cpus-per-task=4 \
  bash tmp/interactive_debug/run_probe.sh \
  /mnt/home_lustre/sedlam56/projects/REALM_v2_wt_newton_matrix_anchor /ABSOLUTE/LOG_DIR \
  python -u /logs/probe.py ...
```

Use `/usr/bin/env` rather than bare `env` with srun: this account's PATH resolves bare `env` to an
unexecutable local file. Four-GPU steps use `--gpus-per-task=H200:1 --gpu-bind=single:1` to isolate
physical GPUs; each task may report logical CUDA device 0 while UUIDs differ. A typed GPU request
intermittently failed for 284293; an untyped inherited one-GPU step worked.

## What the verifier actually proves

`tooling/physics/twin_matrix.py` prepares every decision before simulation. `twin_cell.py` executes
one immutable plan, resets/settles, holds for 60 control steps, renders every 16/final step, and saves
actual policy cameras. A read-only monitor runs after every solver integration **inside production
CUDA graphs**, checking all bodies for nonfinite state and objects for near-spawn speed >1.5 m/s.
Overflow is inconclusive. Actual cooked collision support-map bounds check support; fixed objects
are checked against their physical root topology. Native mass, light, camera and image-augmentation
readbacks validate relevant effects. Shared twins now transfer all 17 settings from DROID's planner.

This is reset/hold + perturbation/physics/sensor acceptance, **not** task/policy/expert success.
Visual review remains pending globally. Image variance alone does not establish task visibility.

Workers publish durable verdicts inside the launcher and `os._exit`, following the shared launcher's
existing lifecycle. This avoids evidence loss in native OVRTX interpreter-exit cleanup; it does not
fix OVRTX itself. Each current worker has a periodic traceback watchdog. `run` preserves existing
results including failures/incomplete files; do not silently overwrite or retry under the same manifest.

## Main unresolved findings and evidence

All following directories are under `tmp/newton_integrity_20261113/` unless stated otherwise.

### 1. Marker roll-off — contact/manifold investigation

- `rotate_marker` Default loses its main object on all five baseline profiles; many other settings
  repeat it. The old speed-only gate missed this. Initial reset lifts it **5 cm**, giving ~1 m/s impact.
- Native MuJoCo 3.12 with the same cooked geometry/mass/inertia/friction/contact settings and initial
  state stays near x=0.5499; Newton can drift ~0.3 m or roll off. The first native long replay uses
  constant initial robot forces and reports marker contact only with the counter: bounded contact
  evidence, not a policy replay. Exact same-state one-step comparisons also show a manifold difference.
- `marker_trace_eb/`: initial MJB/NPZ, no-graph trajectory, native replay script/results.
- `marker_impact_eb/`: same-state first-impact contacts/velocities; Newton and native body pose error 0.
- `marker_graph_eb/`: **read-only CUDA graph** trace, 3840 actual ticks. Adding trace kernels changes
  numerical/contact ordering enough that this repeat stays on the counter; it is not a fix.
- Candidate: **always retain the primary MPR/GJK contact** in the generated manifold, globally.
  Current SDK drops it for near-parallel reconstructed manifold planes. Primary witnesses can differ
  materially in lever arm from approximated manifold points.
- `marker_deepest_candidate/`, `marker_deepest_repeat/`: diagnostic-only patch and traces. Two
  candidate runs remain on counter, final x≈0.578 and 0.614, versus traced baseline x≈0.848.
  **Not activated in production**, no VERSION bump, not a certified fix.
- Shape IDs differ with/without cameras. Physics-only marker shape 195 becomes **219** in these
  rendered traces. An initial export of rendered shape 195 was the DROID desk, not the marker;
  corrected export is `marker_deepest_repeat/shape_219.npz`. `check_surface.py` was corrected to use it.
  Approximate manifold witnesses are outside the actual hull by up to ~64 μm, versus the primary
  witness near the surface; this alone does not prove a complete causal fix.

### 2. Shared pick_spoon half-apple — native also fails

- Baseline `pick_spoon` loses `half_apple` (actually the lemon-half registry wrapper) on all four
  shared profiles; DROID's default repeat stays supported. It is initially above the plate.
- `manifold_physics_probe/`: generic physics-only, production-graph driver and read-only target trace.
  **All eight baseline/candidate comparisons (four profiles × two modes) still lose the half-apple.**
  Thus the primary-retention candidate does not fix this context.
- First impact is against plate pieces, not a simple fall through the tabletop. Table contacts still
  have positive gaps; plate contacts are already several mm penetrating and create lateral motion.
- `half_apple_native_G1D/`: first shadow missed initial impact because its speed-jump trigger only
  captured ground impacts; do not use it to characterize initial plate contact.
- **`half_apple_impact_G1D/`** captures ticks 45–69 explicitly, exact same-state native contacts,
  `initial.mjb`, `initial.npz`, **`full_history.npz` including native `ctrl` and external forces**,
  `replay.py`, and `native_replay_results.json`.
- At tick 53: Newton speed ~0.981 m/s, native same-state next speed ~1.795 m/s, body pose error 0.
  Native plate penetration is real too (~4.5–4.7 mm, versus Newton estimates up to ~6.3 mm).
- Full native replay from the exact initial state, using recorded controls/forces for 1200 steps,
  ejects it: **12.133 m/s near-level peak**, final [-3.955,1.894,0.0437]. Contacts include table, plate,
  beaker; **no robot contact reported**. This bounds the inference: the assembled contact context is
  problematic in native MuJoCo as well, not solely a Newton broad/narrow-phase defect. It does not
  establish that Newton's contact geometry is correct or justify asset-specific tuning.

### 3. Articulated B-HOBJ — unsupported velocity-limit enforcement

- Five switch probes have zero anchor error and no physics failure. Native gain/bias, damping,
  friction-loss and effort-range arrays match factors; DROID two-reset stability also checked.
- **SolverMuJoCo does not enforce joint_velocity_limit.** SDK
  `_src/solvers/mujoco/solver_mujoco.py:396` documents this; :5872 comments out conversion.
- The switch has a large default 1,000,000 rad/s limit, not an authored low cap. Lab/model property
  scaling alone does not prove enforcement. These cells correctly report **partial**, blocking an
  unqualified full B-HOBJ pass. Do not add a one-object velocity clamp or silently reclassify as pass.
- Evidence: `switch_native_6e/`, `switch_anchor_eb/`; implementation in current `twin_cell.py`.

### 4. Rendering and task visibility

- Native OVRTX cleanup hang: `warehouse_repeat_230/` watchdog stack at bindings.py:1940.
- Independent cold first-render stall: `half_apple_deepest_G1D/run.log` hangs in OVRTX
  `bindings.py:1286 wait_op` during `env.reset` camera refresh, **with Hub disabled**. That diagnostic
  was cancelled, not passed. Hub has not been proven causal; no production Hub-mode change made.
- `OMNICLIENT_HUB_MODE=disabled` was used only for some diagnostic processes, recorded in logs.
- Initial warehouse checks all five profiles PASS; `warehouse_lifecycle/review/` stores reviewed
  camera sheets and image hashes. Broad current-source visual acceptance remains pending.
- Default heads/external views for all 40 combinations reviewed in
  `tmp/newton_matrix_eb927e9/review/default_heads/`. Marker and half-apple loss visible.
  **G1D push_switch's default head camera misses the switch** (actual wall/table image). Wrist
  visibility/frustum projection still needs checking; nonblank images are insufficient. Do not
  modify frozen PhysX in response or claim all native policy views are already good.

## Earlier physics status to retain

- 2.5.8 generalized convex vertex-mean interior seeds fix 812 false overlaps / 110 excessive depth
  estimates in a 30k-position SAT sweep; actual CPU pipeline tests and GPU cup regression pass.
- Earlier free-body gyroscopic fix matches native MuJoCo 3.12; contact-buffer capacities increased
  after real overflow. Old 2.5.7 qualification is **316/317**, 216 movable SimReady + 101 registry
  assets, **not the full 2677-package inventory**.
- Mixed sponge/spray-can contact context still fails, and exact native replay also ejects (~7.274 m/s).
  Use `native_shadow_258_corrected/`; the earlier `native_shadow_258/` after-step comparison is invalid.
- Matrix resolves **129 USD paths**; composed geometry/physics fingerprints captured in
  `matrix_asset_fingerprints/fingerprints.json`. Repeat after final campaign to check asset stability.
- Sampling does not consume compatibility-gate caches. Do not silently blacklist sampled failures.

## Checks and next steps

- Host `make check`: **73 groups PASS** at 6e053bf; log `matrix_lifecycle_make_check.log`.
- Expanded transfer/verifier checks: **141 PASS** (117 + 24), `anchor_host_tests.log`.
- Actual Warp CPU monitor/cooked bounds: **2 PASS**, `monitor_bounds_cpu_tests.log`.
- Required-tree Ruff + matrix tooling passed. Whole tooling/physics has unrelated pre-existing lint
  findings; do not claim a clean whole-tree lint sweep.

For Claude:

1. Inspect current matrix counts and running steps; preserve failures and avoid duplicate workers.
2. Read the half-apple initial-impact and native replay evidence before choosing a physics change.
3. Keep the primary-retention candidate experimental until broad contact/corpus regressions and
   repeatability checks justify it. A real production result change needs VERSION bump and fresh
   source-bound acceptance; no manually repaired assets.
4. Investigate generic contact/reset integrity or systematically qualify incompatible contexts.
   Do not convert support losses, unsupported velocity limits or camera misses to passes.
5. Finish all runnable coverage and visual review, accounting separately for incompatibilities and
   opt-outs. Current evidence is a failing baseline, not a full pass. Trained policies remain out of scope.
6. Keep Status/Newton TODO current and push only the Newton branch. PhysX main and Georgy stay separate.
