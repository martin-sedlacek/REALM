# Repository Guidelines

Guidance for contributors and coding agents working with REALM 1.5.0 (DROID on Isaac Lab 3.0.0).
User-facing documentation lives in [wiki/Home.md](wiki/Home.md) — link to it rather than duplicating it.

## Project Structure

- `realm/` — Core benchmark package:
  - `realm/run/` — Evaluation runner (`eval.py`), CLI parser (`evaluation_cli.py`), rollout loop (`rollout.py`), config (`run_config.py`), and host validation (`validate.py`).
  - `realm/environments/` — Scene specs (`spec.py`), deterministic planner (`planner.py`), layout/placement rules (`layout_rules.py`), scoring ladders (`ladder.py`, `predicates.py`), and perturbations (`perturbations/`).
  - `realm/sim/` — Simulation presets (`presets.py`), PhysX & Newton (`newton/`) builders, Isaac Lab private-API shims (`_isaaclab_compat.py`), cameras, lights, colliders, and render scheduling.
  - `realm/gym_env.py` — Thin Gymnasium-compatible wrapper (`RealmGymEnv`) over `Env`.
  - `realm/robots/` — DROID Franka + Robotiq 2F-85 definitions, joint impedance controller (`droid_control.py`), and Cartesian IK worker (`ee_control.py`, `robot_ik/`).
  - `realm/inference/` — Policy adapters (`client.py`: `debug`, `openpi`, `dreamzero`) and chunking (`chunks.py`).
  - `realm/results/` — Metrics (`metrics.py`), CSV/JSONL/Parquet logging (`realm_logging.py`), and artifact verification (`artifacts.py`).
  - `realm/config/` — Layered YAML configs for tasks, stages, robots, and objects.
- `examples/` — Entry points: `01_pi0_eval.py` (Python API), `02_evaluate.py` (single-env CLI), `04_vector_evaluate.py` (vectorized CLI), `05_gym_rollout.py` (Gymnasium wrapper).
- `scripts/` — Container wrappers (`run_docker.sh`, `run_apptainer.sh`) and helper scripts.
- `tooling/` — Host tools, including the Streamlit results viewer (`tooling/realm_viewer/`), twin asset builder (`tooling/twins/`), and doc link checker (`tooling/docs/check_links.py`).
- `tests/` — Host-safe pytest modules and GPU/container test suite (`tests/run_suite.py`).
- `wiki/` — User documentation.

Avoid committing generated artifacts under `logs/` or `tmp/`.

## Core Benchmark Invariant

REALM is a reproducibility-sensitive benchmark. Refactors must preserve behavior and deterministic
RNG draw order (`realm/environments/seeding.py`, `realm/common/plan_math.py`). Any change that
intentionally alters scene plans, physics, or scoring requires explicit review and a `VERSION` bump.

## Build, Lint, and Test Commands

Simulator code runs inside the Docker or Apptainer container (`.docker/realm.Dockerfile` /
`.docker/realm.def`); `uv` manages the host environment for linting, host tests, planning, and
the viewer.

- **Install host tools:** `uv sync --locked`
- **Tier-1 check (lint + all host-safe tests, no GPU):** `uv run make check`
- **Lint only:** `uv run make lint`
- **Fast host pytest loop:** `uv run make test-fast`
- **Validate plans / installed assets on host:** `uv run python -m realm validate [--assets]`
- **Check Markdown links:** `uv run python tooling/docs/check_links.py`
- **Check a completed run's artifacts:** `uv run python -m realm check-run <run_dir> --repeats N [--video]`
- **Run simulator inside container:**
  `./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none ...`
  (or `./scripts/run_apptainer.sh ...`). Always launch via the wrappers with plain `python` or
  `bash -c`, never `bash -lc`.

## Coding Style & Conventions

- Use 4-space indentation, `snake_case` for functions/modules/variables, `PascalCase` for classes,
  and `UPPER_CASE` for constants.
- Keep host-importable modules free of simulator (`isaaclab`, `omni`, `carb`) imports at module
  top level so host validation and tier-1 tests run without a GPU container.
- Positions in `ObjectSpec` are env-frame (metres, Z-up), quaternions are `xyzw`, and
  `bounding_box` / `native_extent` are full extents (not half-sizes).
- Keep `SUPPORTED_TASKS` and `SUPPORTED_PERTURBATIONS` in `realm/run/eval.py` as top-level list
  literals (host tests AST-parse them).
- Keep comments and docstrings concise and contract-focused.

## Pull Request Guidelines

- Keep commits focused with concise, imperative subjects.
- State which checks were run (host `make check`, container smoke/eval runs) and call out any
  changes affecting benchmark results, assets, or dependencies.
