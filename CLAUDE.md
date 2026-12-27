# CLAUDE.md

Guidance for Claude Code when working in the REALM 1.5.0 repository.
See [wiki/Home.md](wiki/Home.md) for user documentation — prefer linking to it over restating it.

## Overview

REALM 1.5.0 is a GPU-parallelized robotic manipulation generalization benchmark on **Isaac Lab 3.0.0**
(Isaac Sim 6.2 PhysX + Kit RTX by default; Newton MuJoCo-Warp + OVRTX via `--sim_preset newton`).
It evaluates policies on 10 DROID manipulation tasks across 17 settings (`Default` + 16 visual,
semantic, and behavioural perturbations) at **15 Hz control** over **120 Hz physics**.

The simulator runs inside the container image built from `.docker/realm.Dockerfile` or
`.docker/realm.def` with the repo mounted at `/app`. Host tools (lint, host tests, plan validation,
asset fetching, Streamlit viewer) run via `uv`.

## Benchmark Reproducibility Rule

**Do not silently move benchmark numbers.**
- Deterministic planning consumes a single seeded RNG stream (`realm/environments/planner.py`) using
  CPU-independent math (`realm/common/plan_math.py`). Reordering or removing random draws shifts
  downstream scenes; `tests/test_plan_golden.py` and `tests/test_host_arithmetic.py` guard this.
- Changes that intentionally alter plans, physics, or scoring require explicit review and a
  `VERSION` bump.

## Architecture Quick Map

- **Evaluation & CLI:** `realm/run/eval.py` (`evaluate()`), `realm/run/evaluation_cli.py`,
  `realm/run/run_config.py` (`ENTRY_DEFAULTS`), `realm/gym_env.py` (`RealmGymEnv` Gymnasium wrapper),
  `examples/02_evaluate.py`, `examples/04_vector_evaluate.py`, `examples/01_pi0_eval.py`,
  `examples/05_gym_rollout.py`.
- **Planning & Perturbations:** `realm/environments/planner.py`, `realm/environments/spec.py`,
  `realm/environments/env.py` (`Env` with explicit reader delegation), `realm/environments/layout_rules.py`,
  `realm/environments/perturbations/`.
- **Scoring:** `realm/environments/ladder.py`, `realm/environments/predicates.py`,
  `realm/environments/scoring.py`, `realm/config/tasks/task_progressions.yaml`.
- **Simulation & Presets:** `realm/sim/presets.py` (`physx`, `newton`, `smoke`),
  `realm/sim/newton_*.py` (Newton MuJoCo-Warp helpers & Warp kernels),
  `realm/sim/_isaaclab_compat.py` (isolated Isaac Lab 3.0.0 private-API shims),
  `realm/sim/scene_builder.py`, `realm/sim/cameras.py`, `realm/sim/render_schedule.py`.
- **Robot & Control:** `realm/robots/droid_franka.py`, `realm/robots/droid_control.py` (joint
  impedance), `realm/robots/ee_control.py` & `realm/robots/robot_ik/` (Cartesian IK in isolated
  `/opt/realm-control-venv`).
- **Policy Adapters:** `realm/inference/client.py` (`ADAPTERS`: `debug`, `openpi`, `dreamzero`),
  `realm/common/policy_conventions.py` (gripper conventions).
- **Results & Viewer:** `realm/results/metrics.py`, `realm/results/realm_logging.py`,
  `realm/results/artifacts.py`, `tooling/realm_viewer/dashboard.py`.

## Common Workflows

### Verify changes on the host (no GPU needed)

```sh
uv sync --locked
uv run make check                          # ruff lint + all container-free tests
uv run python tooling/docs/check_links.py  # verify README/wiki/agent doc links
uv run python -m realm validate            # compile all 161 DROID plan cells
```

Always check `python -m realm check-run <run_dir> --repeats N [--video]` for GPU runs; Isaac Sim /
Kit exit codes alone are not reliable (Kit can exit 0 after an exception or segfault on teardown
after writing valid outputs).

### Add a policy adapter

1. Add an adapter class implementing `__init__(host, port)` and `infer(...) -> np.ndarray` in
   `realm/inference/client.py` and register it in `ADAPTERS`.
2. Add its gripper convention (`"closure"` or `"opening"`) to `DROID_CONVENTIONS` in
   `realm/common/policy_conventions.py`.

### Add or modify a task / perturbation

- Task configs live in `realm/config/tasks/REALM_DROID10_TWIN/<task>/default.yaml`, stages in
  `realm/config/stages/twin_<task>.yaml`, and task IDs in `realm/run/eval.py::SUPPORTED_TASKS`
  (keep as a top-level literal list).
- Perturbations live in `realm/environments/perturbations/` and modify the `ScenePlan` at plan time
  (never the live simulator). Declare unsupported `(task_type, perturbation)` pairs in
  `realm/config/shared.py::UNSUPPORTED_BY_PERTURBATION`.

## Key Conventions

- Keep host modules free of `isaaclab` / `omni` / `carb` top-level imports.
- Launch container commands through `./scripts/run_docker.sh` or `./scripts/run_apptainer.sh`
  using `python` or `bash -c` (never `bash -lc`).
- Env-frame coordinates are metres, Z-up; quaternions are `xyzw`; `bounding_box` / `native_extent`
  are full extents.
- Store machine- or cluster-specific instructions in `CLAUDE.local.md` (not tracked in git).
