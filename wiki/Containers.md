# Docker and Apptainer

This page covers the two launch wrappers, what they mount, and the caches and temporary space they need.
Every simulator command runs through one of them.

```sh
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh                      # interactive shell
./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none ...   # one command

export REALM_SIF=/path/to/realm.sif
./scripts/run_apptainer.sh                   # interactive shell
./scripts/run_apptainer.sh python -u examples/02_evaluate.py --viz none ...
```

`run_docker.sh --gui` forwards X11 for a windowed viewer; everything else is headless (`--viz none`).

## Mounts

| Host path | Container path | Wrapper |
| --- | --- | --- |
| The checkout | `/app` | both (the image's copy is shadowed, so edits need no rebuild) |
| `$REALM_ASSET_ROOT` (default `$REALM_DATA_PATH/realm_assets`) | `/data/realm_assets` | both |
| `$REALM_LOG_DIR` (default `<repo>/logs`) | `/logs` | both |
| `$REALM_TMP_DIR` (default `<repo>/tmp`) | `/tmp` | Apptainer |
| `$REALM_DATA_PATH/isaac-sim/...` | Kit and user-home caches (shaders, converted assets, REALM's collider cache) | Docker |
| `$REALM_KIT_CACHE` (see below) | `/isaac-sim/kit/cache` | Apptainer |

## Variables

| Variable | Wrapper | Meaning |
| --- | --- | --- |
| `REALM_DATA_PATH` | both, required | Parent of `realm_assets/` and the `isaac-sim/` caches |
| `REALM_SIF` | Apptainer, required | The image built by `./setup.sh --apptainer` |
| `REALM_IMAGE` | Docker | Image tag (default `realm:latest`) |
| `ACCEPT_EULA` | Docker | `Y` skips the Omniverse EULA prompt |
| `CONTAINER_HOME` | Docker | Container home that holds the Kit and OVRTX caches (default `/root`) |
| `REALM_ASSET_ROOT`, `REALM_LOG_DIR`, `REALM_TMP_DIR` | see Mounts | Host paths of the mounts |
| `REALM_KIT_CACHE` | Apptainer | Kit cache directory. In a Slurm job the default is a node-local per-job copy, `/tmp/<user>-kitcache-<jobid>`, seeded from the shared caches; outside Slurm, or with `shared`, it is `$REALM_DATA_PATH/isaac-sim/kit/cache` |
| `REALM_OVERLAY_DIR` | Apptainer | Parent of a node-local writable overlay per container (default in a Slurm job: `/tmp/<user>-overlay-<jobid>`); `tmpfs` uses Apptainer's small in-memory overlay |
| `REALM_APPTAINER_ARGS` | Apptainer | Extra flags, e.g. `--bind /scratch` |
| `REALM_ASSET_DIR` | both | REALM's own asset directory (object-list sources, rooms, HDRIs); default `$REALM_ASSET_ROOT/realm` when it holds `assets/`, else the checkout's `custom_assets/realm` |
| `REALM_AUTO_DOWNLOAD` | both | `0` stops a missing V-BG room or HDRI from being fetched on first use (default: fetched) |

Runtime variables read by REALM itself are listed in
[CLI, engines, and presets](CLI-and-Engines.md#environment-variables).

## Rules

- Use the wrappers. A bare `apptainer exec ... python` skips the runtime activation that puts Isaac Lab's
  Python and `/app` on the path.
- Call Python directly or through `bash -c`. A login shell (`bash -lc`) re-sources the host profile and can
  select the wrong interpreter.
- Give every cluster job its own real-disk `REALM_TMP_DIR`. Apptainer's in-memory overlay can be as small as
  64 MiB, and Kit and OVRTX write to `/tmp`.
- Inside a Slurm job the per-job Kit cache (3-9 GB) and overlays sit on the node's `/tmp`. Remove them when the
  job ends:

```sh
source scripts/slurm_job_cleanup.sh  # runs in the full repository
trap realm_job_cleanup EXIT
```

`scripts/cluster_evals/run_single_eval.sh` (runs in the full repository) does this already. It removes only the current job's directories.

## Render caches

The first render of a scene compiles shaders and materials; later runs reuse the cache. OVRTX keeps its
derived-data cache at `/isaac-sim/kit/cache/ovrtx_datastore` (override with `OVRTX_DATASTORE_CACHE_PATH`), so it
lands on the Kit cache bind. Under Apptainer nothing writes to the shared cache unless `REALM_KIT_CACHE=shared`:
to warm it for new rooms or assets, run the V-BG cells once with that setting on a single allocation.

A cold V-BG room compiles for 13-15 minutes on the CPU before its first frame (a Hospital-room cell: 880 s cold,
177 s warm). Keep the V-BG cells of a sweep in one allocation and avoid two cold compiles on one node.

## Collider cache

The importer writes collider metrics and Newton's CoACD convex decompositions to `~/.cache/realm/colliders`
([`REALM_COLLIDER_CACHE`](CLI-and-Engines.md#environment-variables) overrides it). A cold cache makes a
Newton build decompose every non-pre-fitted object once (about 4–7 min cold across all task objects on
8–16 CPUs via `REALM_COLLIDER_COACD_WORKERS`, vs ~28 s cached for one build).

- Under Apptainer, the host `$HOME` is bound, so `~/.cache/realm/colliders` is shared across runs.
- To time a cold build without deleting the shared cache, point `REALM_COLLIDER_CACHE` at an empty
  directory (under Docker, pass it inside the command: `env REALM_COLLIDER_CACHE=/tmp/cold python ...`).
- Maintainers verifying or re-pinning CoACD digests against `tests/golden/coacd_pins.json` can run
  `scripts/run_apptainer.sh python -m tooling.physics.coacd_pins --census --rebuild`.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `isaaclab` not found | Launch through the wrapper with plain `python` or `bash -c`, not `bash -lc` |
| Apptainer temporary-space error | Set a real per-job `REALM_TMP_DIR` |
| A V-BG cell sits in its first render for 30+ minutes, the log full of `Should not store into a bucket that has been deleted` / `Failed to load OVTex ... rebuilding` | The OVRTX cache has no disk: `REALM_OVERLAY_DIR=tmpfs`, or `OVRTX_DATASTORE_CACHE_PATH` on a full disk |
| A V-BG cell is silent for 15-40 minutes after `CUDA graph took`, CPU busy, GPU idle | Cold material compile; warm the cache first or allow more time |
| Kit dies at start with `Failed to create shared memory named carb-RStringInternals-<pid>` | A stale `/dev/shm` file from another user's process with a reused pid; rerun |
| Every run on a node hangs in `import carb` | Delete the stale `/dev/shm/sem.carbonite-sharedmemory` left by a killed Kit process |
| Every rendered OVRTX run on one GPU ends in Vulkan `ERROR_DEVICE_LOST` about 25 s in | A node or GPU fault; move to another node |
