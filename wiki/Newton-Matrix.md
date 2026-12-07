# Newton twin verification

The twin matrix executes saved plans of the eight active REALM10 twins on DROID, G1D, YAM and
YAM_crank_bimanual_aligned_pd_control, all 17 settings, and checks reset, settle, hold, perturbation application, physics and
policy-camera images on either engine. It is reset/hold and perturbation/physics/sensor acceptance, **not**
task, expert or trained-policy success. Drawers, G1 profiles, scripted experts and trained policies are out of
scope. The campaigns of 2026-11-13 and 2026-11-14 (pilots, `eb927e9`, `6e63436`, the same-plan PhysX
reference) are in [archive/Newton-Matrix-2026.md](archive/Newton-Matrix-2026.md).

## Current result

| Source | Scope | Result |
|---|---|---|
| `1f5bc21` (2026-11-15) | seed 0, 5 profiles x 17 kinds, Newton + OVRTX | **651 PASS / 0 FAIL / 0 review** of 651 runnable cells; 3,083 objects, 0 off support, 0 sunk, 0 nonfinite ([Status](Status.md#newton--ovrtx-twin-matrix-2026-11-15-1f5bc21)) |
| `6e63436` (2026-11-14) | seeds 0, 1234, 2026; 1,953 runnable of 2,040 | 1849 PASS / 60 review / 11 partial / 0 FAIL, 31 cells not run; 9,152 objects, 0 off support. Review and partial classes since accepted or fixed ([archive](archive/Newton-Matrix-2026.md#fixed-source-matrix-6e63436-2026-11-14)) |
| PhysX + Kit, same plans (2026-11-14, partial) | seed 0, 7 kinds, DROID 54 / 54, G1D 41 / 49 | 0 off support, 0 nonfinite on both engines; open items in [Status](Status.md#open) ([archive](archive/Newton-Matrix-2026.md#same-plan-physx-reference-2026-11-14-partial)) |

Not covered at the current source: seeds 1234 and 2026, visual review beyond the one-task gallery.

Cells that never count as a pass: 30 declared incompatible push settings, 15 push verb opt-outs and 42 G1D
`push_switch` cells refused at plan time (no policy camera of the shared head rig frames the wall switch).
Accepted by the maintainer (2026-11-14): single-arm YAM main objects hidden by the robot's own arm at reset
count as shown; a slender rescaled VB-MOBJ bottle that tips and lies near its place is recorded as tipped.

## How it works

`tooling.physics.twin_matrix prepare` samples every plan on the host, before simulation. It preserves the DROID
planner's scene, language, category sampling and RNG. Shared transfers run one environment per scene. Geometry
undergoes the established horizontal translation; B-HOBJ factors and V-AUG settings are copied into the shared
runtime. V-BG uses the drawn room; V-LIGHT authors the recorded dome intensity/tint before scene construction.
Under transferred V-VIEW, the sampled DROID external viewpoint becomes the shared head-rig anchor, preserving the
rig's relative stereo pose, its own pixel calibration and wrist mounts.

`tooling.physics.twin_cell` executes one saved plan: reset and settle, a 60-step hold (`HOLD_STEPS`), rendering
on demand every 16th step and the last (`RENDER_EVERY`). The engine-specific part is isolated in
`tooling/physics/twin_engines.py` (Newton: solver arrays and an in-graph monitor that observes every solver
integration inside the production CUDA graph without synchronizing or modifying state; PhysX: one tensor
rigid-body view, the stage's collider prims and a host monitor after every `sim.step`). Checks
(`tooling/physics/twin_checks.py`):

- nonfinite bodies or quaternions; near-spawn object speed over 1.5 m/s (`MAX_PEAK_LEVEL_MPS`); fixed bodies
  that move; buffer exhaustion is inconclusive, never a pass;
- support and sinking from cooked collision support-map bounds (no rotated-AABB false penetration);
  displacement from the plan; first-step contact depth;
- application evidence for all 17 kinds: native mass, joint gains / friction / effort ranges and velocity-limit
  enforcement for B-HOBJ, dome and camera read-backs, image augmentation;
- nonblank images, runtime prompts matching the plan, depth-aware task visibility.

PhysX does not report spawn contacts or solver buffer capacity (`not_measured` in every result).

## Run it

Use a committed frozen checkout and the prepared asset environment from [Verification](Verification-Protocol.md).
Reuse one persistent allocation sequentially; do not submit a batch per cell.

```sh
uv run python -m tooling.physics.twin_matrix prepare --out tmp/newton_matrix
uv run python -m tooling.physics.twin_matrix run --out tmp/newton_matrix --jobid JOB_ID
uv run python -m tooling.physics.twin_matrix report --out tmp/newton_matrix
```

- `--robots`, `--tasks`, `--kinds`, `--seeds` (default 0 1234 2026) select a subset; `--limit` caps an
  interactive probe; `--shard K/N` splits `run` across workers.
- `--preset physx` prepares the same matrix for PhysX + Kit; `--plans <earlier output>` takes those plans byte
  for byte and records whether the current planner still reproduces them.
- `--spawn-drop-m` is a diagnostic that replaces the reset drop; its cells report partial, never pass.
- Existing verdicts, including failures, are preserved: after a source fix, prepare a fresh output. A source or
  plan mismatch, missing image, incomplete process or declared refusal cannot satisfy a pass.
- Workers publish their verdict before launcher teardown and exit (OVRTX can hang in interpreter-exit
  cleanup); each cell has a periodic traceback watchdog. Stalls at `import carb`: see
  [Known issues](Known-Issues.md#troubleshooting).
