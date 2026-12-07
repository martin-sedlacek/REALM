# Legacy 1.x task configs

REALM 1.x (OmniGibson) task suites, kept for reference:

| Folder | Contents |
|---|---|
| `IMPACT/` | the five 1.x IMPACT tasks (`default.yaml` plus 1.x per-setting variants `PS*`, `DS*`, `TT*`, `LT*`) |
| `REALM_DROID100/` | the 100-task DROID set, `generation_manifest.json`, written by [`tooling/task_authoring/`](../../../../tooling/task_authoring/README.md) |
| `other/` | `open_close_drawer`, `trajectory_replay` |

They use the 1.x schema (`main_objects` / `target_objects` / `distractors` with 1.x object-dataset
`category` + `model` ids, `supported_scenes` into the deleted `realm/config/scenes/scenes.yaml`) and
are NOT loadable by `realm/environments/planner.py`, which requires `schema: 2`. The tests skip
this folder. The 2.x DROID suite is `REALM_DROID10_TWIN/`; what porting DROID100 would take is
in [Benchmark parity](../../../../wiki/Benchmark-Parity.md).
