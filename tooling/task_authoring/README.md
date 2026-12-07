# REALM task-authoring dashboard (1.x, not runnable)

> **This is REALM 1.x tooling and does not work against the current repository.** It targets the 1.x
> task schema and the 1.x OmniGibson object dataset. The inputs it reads were deleted in 2.x
> (`realm/config/scenes/scenes.yaml`, `realm/config/objects/categories.yaml`,
> `realm/config/env/external_sensors/camera_extrinsics.yaml`), so the dashboard starts with no scene
> regions, DROID categories or camera pairs, and `generate_realm_droid100.py` stops with "no
> tabletop scene region is large enough". Anything it writes lacks `schema: 2` and is refused by `realm/environments/planner.py`.
> Kept for reference only; author 2.x tasks with [Adding a task](../../wiki/Adding-a-Task.md).
>
> Porting means replacing the OmniGibson catalogue index with `realm.assets.catalog`, the scene
> backdrop with the stage YAMLs in `realm/config/stages/`, and the output with the 2.x task schema.

## What it was

| File | Role |
|---|---|
| `dashboard.py` (+ `pages/agentic_task_authoring.py`, `workspace.html`) | Streamlit 3D workspace: place catalogue objects on a scene support, assign roles, export a task YAML draft |
| `save_server.py` | localhost save endpoint; writes `realm/config/tasks/REALM_DROID10/<task>/default.yaml`, never overwrites |
| `authoring.py` | asset discovery, layout and validation helpers; the deterministic "Describe the task" prompt-to-draft planner (no hosted model) |
| `generate_realm_droid100.py` | batch generator of the 1.x `REALM_DROID100` family (now archived in [`realm/config/tasks/_legacy_1x/`](../../realm/config/tasks/_legacy_1x/README.md)) |
| `convert_droid_extrinsics.py` | converts DROID camera extrinsics; its output pool still feeds the 2.x `v_view` perturbation |
| [AUTHORING_RULES.md](AUTHORING_RULES.md) | geometry and semantic rules the generator and review applied |

The 1.x launch command (dataset from `OMNIGIBSON_DATASET_PATH`, `OG_DATASET_PATH`, `./datasets` or
`./data`):

```bash
OMNIGIBSON_DATASET_PATH=/path/to/og_dataset \
  uv run streamlit run tooling/task_authoring/dashboard.py --server.port 8503
```

Workspace controls: left-drag moves an object on XY, the gizmo constrains XYZ, right-drag orbits,
middle-drag pans, the wheel zooms; the inspector edits exact transforms (Euler XYZ degrees, exported
as an XYZW quaternion). New objects are `distractors`; `main_objects` / `target_objects` are unique
per task.

Three.js 0.128.0 and OrbitControls are vendored (MIT, `THREE-LICENSE.txt`) so the workspace runs
without a CDN.
