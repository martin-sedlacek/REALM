# Repository Guidelines

## Start Here

Read [Status](wiki/Status.md) first: current defaults, what is validated on GPU, what is in
progress and what is open. Then [Architecture](wiki/Architecture.md) for the module map and extension points,
[Verification](wiki/Verification-Protocol.md) for runtime acceptance, and
[Benchmark parity](wiki/Benchmark-Parity.md) for unresolved scope.

`realm/` contains the benchmark. `eval.py` / `rollout.py` drive DROID;
`shared_eval.py` drives G1, Unitree G1 and single/bimanual YAM. Planning/scoring live in
`environments/`, simulator bindings in `sim/`, robot definitions/plugins in `robots/`, policy
adapters in `inference/`, assets in `assets/` and configuration in `config/`. Policy-server clients that are not
REALM's (openpi's, AIRoA-0, UnifoLM, DreamZero) and the batched openpi server live in `packages/`.
Use `examples/` for entry points, `tests/` for checks and `wiki/` for operator documentation.

**Where code goes (one rule).** `realm/` holds everything the benchmark needs to fetch or prepare its
assets, plan, build, run and score; operators reach it as `python -m realm.<module>`. `tooling/` holds
developer tools that `realm/` never imports: diagnostics, generators of committed configs and assets,
analysis and viewers, grouped by subject (`tooling/<subject>/<tool>.py`, run as `python -m tooling...`),
never by engine or robot family. `scripts/` holds only operator wrappers (container launch, asset
staging, cluster submission and the host-side checks of those jobs) that call `realm` or `tooling` and
carry no logic of their own. (The shared-robot campaign set is `tooling/campaign/` and `scripts/clara/campaign/`;
the AIRoA-0 and UnifoLM policy checks are `tooling/policies/`.)

## Benchmark Invariants

- Plans are the contract. Sample every random decision at plan time from the engine's seeded
  generator. Preserve RNG calls, candidate ordering and serialized plans during refactors.
  Intentional result changes, including catalogue additions, require review and must say which
  plans change. Do not bump `VERSION` unless the maintainer asks (bumps are parked).
- Plan-building math goes through `realm/plan_math.py` (no `np.linalg`, `@` / `np.dot`, or SIMD ufuncs such as
  `np.exp` on a plan value), so plans are the same bits on every host; `tests/test_host_arithmetic.py` enforces it.
- Perturbations mutate specifications, never simulators. DROID uses `fn(env_spec, rng, ctx)`;
  shared structural settings require serial waves. Refuse incompatible cells explicitly.
- DROID `EnvSpec` poses are env-frame AABB centres, quaternions xyzw. Shared planning uses
  torso-frame inputs and wxyz helpers where named. Extents are full sizes, never half-sizes.
  Measure catalogue extents with `realm.assets.usd_inspect`; preserve asset hashes/provenance.
- Newton asset compatibility is measured systematically on unchanged source assets. Do not add
  object-name or scene-specific physics workarounds. Fix general engine defects with reproductions;
  record incompatible assets and distinguish asset failures from buffer exhaustion or invalid tests.
- Task-progression dictionaries and other mutable rollout state belong to one environment.
- DROID applies its reference impedance law every physics substep with zero implicit arm PD.
  Keep native DM Robotics in `/opt/realm-control-venv`; its MuJoCo pin must not enter Isaac's venv.
- Keep host modules Python 3.9-valid with future annotations. No module-scope `isaaclab`, `torch`,
  `warp` or `pxr` outside `realm/sim/*`, `environments/env.py`, `robots/robot_cfg.py`,
  `robots/ee_control.py` and inference transports; an adapter imports its `packages/` client when its model
  type is built, not at module scope.

## Build and Test

```sh
uv sync --locked
uv run make check
uv run python -m pytest -q tests/test_planner.py
uv run python -m realm validate
```

`make check` runs Ruff (`realm examples tests scripts tooling` and the REALM packages) and
every strict local group. Register new groups in `tests/run_suite.py`; name modules `test_<behavior>.py`.
Do not run `pytest tests/`: script-style drivers launch simulators. Kit exit codes are unreliable;
use printed verdicts and completed, current-source JSON/JUnit evidence. `--report --strict`
rechecks evidence; `--list` previews suite entries.

CI (`.github/workflows/static-checks.yml`) runs `make check` as **Tier 1 (make check)** and the MuJoCo
control test as **DROID control (MuJoCo)** on every push and on pull requests into `main`. Both are
meant to be required status checks on `main` (GitHub: Settings -> Rules/Branches -> protect `main`, require
status checks to pass, select both). Tier 1 needs Python 3.12 (`.python-version`); it does not pass on 3.9.
GPU tiers stay manual (Verification-Protocol.md).

Build with `./setup.sh --docker` or `--apptainer`; fetch the full catalogue with
`./setup.sh --assets --data-path D`. Shared assets use `scripts/prepare_assets.sh`.
On a prepared Linux host run the suite's `preflight` level, then its GPU levels.
For iterative development/debugging, prefer one persistent L40S allocation and reuse it for
sequential checks instead of submitting many one-off batches, especially when the cluster is full.
For batch campaigns, use available H200 capacity rather than wait; if both H200 and L40S
require queueing, prefer L40S.
The runner uses Apptainer on the current node; `--jobid JOB_ID` optionally targets a RUNNING
Slurm allocation. See Verification for exact commands, assets, manual checks and acceptance.

## Style and Review

Use four spaces, `snake_case`, `PascalCase` and `UPPER_CASE` constants. Keep established module
paths, YAML identifiers and action/frame conventions. Prefer explicit data and small shared
functions over duplicate implementations or speculative compatibility layers. Comments explain
constraints; operator instructions belong in the wiki. Keep generated output out of Git.

Without a GPU, cite the Isaac Lab 3.0.0 source file:line beside changed simulator calls, mark
unchecked behavior `VERIFY-IN-CONTAINER`, and record the exact owed tier-2 command in the review.
Use focused imperative commit subjects. Reviews state plan/result impact, checks run, relevant
issues and asset compatibility; include images/logs for visual or physical changes.

## Verification Boundary

State of `main` (VERSION 2.5.9): Newton + OVRTX is validated (2026-11-15, `1f5bc21`: seed-0 twin
matrix 651 PASS / 0 FAIL of 651, 5 profiles x 17 settings); the swappable grippers run on PhysX + Kit
only (parked on Newton). Newton work merges straight into `main`. The PhysX + Kit state before both
is the tag `physx-kit-frozen-20261113` (2.5.4); checkpoint `71657c7` preserves the completed port
snapshot. Since 2026-11-15 `main` also carries the behaviour-identical module restructuring
(G0 goldens green; [Architecture](wiki/Architecture.md)).
Defaults: Isaac Sim PhysX with the Kit RTX renderer for every embodiment
(`realm.sim.presets.DEFAULT_PRESET`) and render on demand at policy chunk queries; on PhysX the
DROID twins spawn the SimReady packages with their shipped colliders (`realm/assets/shipped.py`), the
configuration validated on the twin suite. PhysX + Kit behaviour is frozen. `--sim_preset newton`
selects Newton + OVRTX, with its own open list ([Newton TODO](wiki/Newton-TODO.md)). Never edit
asset files (USDs, wrappers, registries, shared asset roots), including REALM's own wrappers; fixes
go in build-time code. GPU-validated results, in-flight checks and open items live in
[Status](wiki/Status.md); keep it current.
Maintainer acceptance (2026-11-12): the current PhysX + Kit phase for the eight non-drawer DROID twins
is closed using existing evidence and targeted checks. Do not infer a blanket rerun requirement from
category-filter changes. DROID executes open_drawer / close_drawer (R1.7 of the REALM 1.5 track,
`realm/config/robot_tasks.yaml`); every other robot keeps them parked (NotImplementedError).
Host tests and matrix compilation do not prove physical execution. G1 rigs are fixed-base and
not sys-ID validated. Trained-policy behavior remains unverified. Original benchmark parity still
needs language/asset curation, archived-task work and legacy policy integrations; see the linked guides.
