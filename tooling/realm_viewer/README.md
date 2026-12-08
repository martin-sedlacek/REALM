# REALM dashboard

A Streamlit dashboard for experiment results. Host-only: no GPU or container.

```bash
uv sync --locked                                                          # from the repository root
uv run streamlit run tooling/realm_viewer/dashboard.py                    # reads ./logs
REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py
```

Streamlit serves it at <http://localhost:8501>.

## What it reads

Runs live at `<logs>/<experiment>/<model>/<run>` (`realm.common.paths.run_log_dir`); any folder with a
`reports/` directory or videos counts as a run. The layout is the frozen contract in
`realm/results/realm_logging.py`:

| Path | Used for |
|---|---|
| `reports/*.csv` | every table, plot and the [causal insights](analytics.md) |
| `videos/*.mp4`, `videos/{task}.parquet` | the video grid; the **Unpack Parquet Videos** button writes MP4s next to the parquet |
| `metadata.json` (experiment) | completeness checks against the intended run budget; optional |
| `plans/{task}_{perturbation}.jsonl` | not read; open with `realm.results.realm_logging.read_plan_lines` or any JSONL tool |

Runs under `<logs>/nvdata_box_frompolicy_*` get one-click **Load** buttons.
`tooling/realm_viewer/videos_parquet_to_mp4.py RUN_DIR` extracts videos without the dashboard.

The layout is the same for 1.x and 2.x runs, so both load, but do not compare them: they come from
different simulators ([Reproducibility](../../wiki/Reproducibility.md)).

## Known issues

- **Generate PDF Report** (`report.py`) is broken: it draws on matplotlib axes but calls the Plotly
  plot functions in `plots/`, so it fails. Use **Download CSV** or the on-screen plots.
