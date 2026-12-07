# Contributing to REALM

Thank you for improving REALM. Bug reports, documentation fixes, new robot or policy integrations,
and carefully validated benchmark changes are welcome.

## Environments

REALM has two deliberately separate environments:

- **Docker or Apptainer/SIF is the runtime.** It is built on `nvcr.io/nvidia/isaac-sim:6.2.0`
  with Isaac Lab main 85362ac33d (Newton 1.9, MuJoCo-Warp 3.17, OVRTX 0.7; PhysX through Kit) plus REALM's
  runtime dependencies, one image for both engines; the recipes are
  `.docker/realm.Dockerfile` and `.docker/realm.def`. Follow `wiki/Installation.md`, which also
  covers fetching the SimReady assets.
- **uv is only for host work.** Run `uv sync --locked`, then the tier-1 commands under
  [Testing](#testing). This environment runs the planner, the catalogue, the asset fetch and the
  viewer; it cannot run simulations and must not accumulate runtime dependencies.

## Making Changes

REALM is a benchmark, so preserve observable behavior and random-number draw order during refactors.
Plans are the contract: every random decision is made at plan time
(`realm/environments/planner.py` and the perturbation modules) from one seeded generator, and the
draw order inside each perturbation function is its specification. A defect fix may change plans
or draw order, but only on purpose: say which plans change and get it reviewed. Adding a package to
`realm/config/objects/simready_catalog.yaml` changes the sampling draws and counts as such a change.
Do not bump `VERSION` unless the maintainer asks. The G0 goldens (`tests/test_plan_golden.py`,
`tests/golden/`) catch unintended plan changes; never regenerate them in a restructuring change.

Never edit asset files (USDs, wrappers, registries, shared asset roots), REALM's own wrappers
included; fixes go in build-time code. PhysX + Kit behaviour is frozen.

Keep rollout semantics in `realm/rollout.py` and constants in `realm/config/shared.py`. Add tasks,
stages, perturbations and robots through the existing YAML layers and registries (see the developer
workflows in [Architecture](wiki/Architecture.md#extension-points)); avoid hard-coded parallel lists.
Keep module-scope `isaaclab`, `torch`, `warp` and `pxr` imports confined to `realm/sim/*`,
`realm/environments/env.py`, `realm/robots/robot_cfg.py`, `realm/robots/ee_control.py` and the
inference transports; everything else stays host-importable (see [AGENTS.md](AGENTS.md)).

## Testing

Run tier 1 before submitting — lint and the container-free tests, as separate commands so a lint
failure does not hide the test result:

```bash
uv run ruff check realm examples tests scripts tooling packages/realm-policy-clients packages/openpi-batch-server
uv run python tests/run_suite.py --only local --strict \
    --out tmp/suite/results.json --junit-xml tmp/suite/results.xml
```

(`uv run make check` is the same.) Do not run `pytest tests/`: the script-style tests boot a
simulator in a child process. GPU-capable changes should also run the smallest relevant tier-2
level through `tests/run_suite.py` against a RUNNING allocation; typically:

```bash
python tests/run_suite.py --jobid <slurm jobid> --level smoke --strict \
    --out tmp/suite/results.json --junit-xml tmp/suite/results.xml
```

**Changes without a GPU.** A change to isaaclab-facing code must cite the Isaac Lab source it
was written against (main 85362ac33d) (file:line next to the call), mark what the host cannot check
`VERIFY-IN-CONTAINER`, and record the container-side verification in the pull request — the exact
command and verdict, or that it is still owed and by whom.

## Pull Requests

Use a focused, imperative commit subject, such as `rollout: validate camera selection`. Explain the
behavioral impact (does any plan change for a given seed?), exact commands and tiers tested,
affected assets/configuration, and any result compatibility implications. Link related issues and
include logs or images when output changes.
