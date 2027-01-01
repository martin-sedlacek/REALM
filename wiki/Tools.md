# Tools

REALM ships lightweight host-side tools (no GPU or container required) installed via `uv sync --locked`:
a web-based **results viewer** for inspecting runs and videos, **task and scene authoring** utilities, and
offline **validation** commands.

## Results viewer

The Streamlit dashboard (`tooling/realm_viewer/dashboard.py`) reads completed or in-progress run directories
and displays summary tables, Bayesian progression plots, stage breakdowns, causal perturbation insights, and
rollout videos.

```sh
uv sync --locked                                                          # once, from the repo root
REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py
```

Open <http://localhost:8501>, select an experiment, and click **Unpack All Parquet Videos** to decode the
recorded rollouts into playable MP4s. See the full [dashboard guide](../tooling/realm_viewer/README.md) and
[causal insights reference](../tooling/realm_viewer/analytics.md).

To extract rollout MP4s from a run directory without starting the dashboard:

```sh
uv run python tooling/realm_viewer/videos_parquet_to_mp4.py /path/to/run_dir
```

## Task and scene authoring

### Custom tasks

1. Copy an existing task config under `realm/config/tasks/` into `realm/config/tasks/custom/<your_task>/default.yaml` and
   point it at a stage YAML under `realm/config/stages/`.
2. Set `task_type` to one of the supported atomic skills (`put`, `pick`, `rotate`, `push`, `stack`,
   `open_drawer`, `close_drawer` — see [Tasks and skills](Tasks.md)), or add a custom stage ladder in
   `realm/config/tasks/task_progressions.yaml`.
3. Run the new task directly with `--task custom/<your_task>/default.yaml` (no code changes
   required), or append it to `SUPPORTED_TASKS` in `realm/run/eval.py` to assign a `--task_id`.

<!-- ### Twin asset preparation

Twin room panoramas, procedural furniture, and room proxies are defined declaratively in
`tooling/twins/sources.yaml` and `tooling/twins/recipe.yaml` and built deterministically from public sources:

```sh
uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare --asset-root /path/to/assets
# Verify existing assets without downloading or rebuilding:
uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare --asset-root /path/to/assets --check-only
``` -->

## Validation and verification

- **Validate scene plans and installed assets on the host:**
  ```sh
  uv run python -m realm validate [--assets]
  ```
- **Verify a completed run's artifacts (CSVs, JSONL plans, trajectories, videos):**
  ```sh
  uv run python -m realm check-run /path/to/run_dir --repeats N [--video]
  ```
- **Run the tier-1 host lint and unit-test suite:**
  ```sh
  uv run make check
  ```
