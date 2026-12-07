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
|---|---|---|
| The checkout | `/app` | both (the image's copy is shadowed, so edits need no rebuild) |
| `$REALM_ASSET_ROOT` (default `$REALM_DATA_PATH/realm_assets`) | `/data/realm_assets` | both |
| `$REALM_LOG_DIR` (default `<repo>/logs`) | `/logs` | both |
| `$REALM_TMP_DIR` (default `<repo>/tmp`) | `/tmp` | Apptainer |
| `$REALM_DATA_PATH/isaac-sim/...` | Kit and user-home caches (shaders, converted assets, REALM's collider cache) | Docker |
| `$REALM_KIT_CACHE` (see below) | `/isaac-sim/kit/cache` | Apptainer |

## Variables

| Variable | Wrapper | Meaning |
|---|---|---|
| `REALM_DATA_PATH` | both, required | Parent of `realm_assets/` and the `isaac-sim/` caches |
| `REALM_SIF` | Apptainer, required | The image built by `./setup.sh --apptainer` |
| `REALM_IMAGE` | Docker | Image tag (default `realm:latest`) |
| `ACCEPT_EULA` | Docker | `Y` skips the Omniverse EULA prompt |
| `CONTAINER_HOME` | Docker | Container home that holds the Kit and OVRTX caches (default `/root`) |
| `REALM_ASSET_ROOT`, `REALM_LOG_DIR`, `REALM_TMP_DIR` | see Mounts | Host paths of the mounts |
| `REALM_KIT_CACHE` | Apptainer | Kit cache directory. In a Slurm job the default is a node-local per-job copy, `/tmp/<user>-kitcache-<jobid>`, seeded from the shared caches; outside Slurm, or with `shared`, it is `$REALM_DATA_PATH/isaac-sim/kit/cache` |
| `REALM_OVERLAY_DIR` | Apptainer | Parent of a node-local writable overlay per container (default in a Slurm job: `/tmp/<user>-overlay-<jobid>`); `tmpfs` uses Apptainer's small in-memory overlay |
| `REALM_APPTAINER_ARGS` | Apptainer | Extra flags, e.g. `--bind /scratch` |

All variables, including the simulator knobs, are listed in [Environment variables](Environment-Variables.md).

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
source scripts/slurm_job_cleanup.sh
trap realm_job_cleanup EXIT
```

`scripts/cluster_evals/run_single_eval.sh` does this already. It removes only the current job's directories.

## Render caches

The first render of a scene compiles shaders and materials; later runs reuse the cache. OVRTX keeps its
derived-data cache at `/isaac-sim/kit/cache/ovrtx_datastore` (override with `OVRTX_DATASTORE_CACHE_PATH`), so it
lands on the Kit cache bind. Under Apptainer nothing writes to the shared cache unless `REALM_KIT_CACHE=shared`:
to warm it for new rooms or assets, run the V-BG cells once with that setting on a single allocation.

A cold V-BG room compiles for 13-15 minutes on the CPU before its first frame (a Hospital-room cell: 880 s cold,
177 s warm). Keep the V-BG cells of a sweep in one allocation and avoid two cold compiles on one node.

## Collider cache

The importer writes collider metrics and Newton's convex pieces to `~/.cache/realm/colliders`
(`REALM_COLLIDER_CACHE` overrides it; [Environment variables](Environment-Variables.md)). A cold cache makes a
Newton build decompose every object that is not shipped pre-fitted again (P5c-D's build timing, 2026-11-18: Newton
60.5 s cold against 28.1 s cached).

- Apptainer binds the host `$HOME`, so the cache is the host's `~/.cache/realm/colliders`, shared by every run of
  that user.
- `run_docker.sh` mounts `$REALM_DATA_PATH/isaac-sim/cache/realm` over `$CONTAINER_HOME/.cache/realm` (default
  `/root`, the home of the image's `isaaclab` user) and creates it on the host first, so the cache outlives the
  `--rm` container. Host-tested by `tests/test_cluster_launchers.py` with a stub `docker`; a real Docker run is
  not done on Clara.

To start from a cold cache (for example to time a cold build), point `REALM_COLLIDER_CACHE` at an empty directory
for that run rather than deleting the shared one. Apptainer passes the host's value through; `run_docker.sh` does
not, so there it goes inside the command (`env REALM_COLLIDER_CACHE=/tmp/cold python ...`).

### CoACD pins

Newton decomposes the task objects whose hull is not close enough with CoACD (69 components over every plan and the
object list as Newton's importer splits them, `tooling.physics.coacd_pins --census` 2026-11-22; the A29.3 re-measure
counted 61 with REALM's own component split), in one-thread child processes, and stores the pieces in this cache as
`coacd_<key>.npz` (the key: the component's bytes, the CoACD settings and `CACHE_VERSION` in
`realm/sim/colliders/newton_coacd.py`). Decided 2026-11-22: they are **generated once per install and reused**,
never committed. The first Newton build that meets a component builds it (all of them cold: about 7 min on 8 CPUs,
about 4 min on 16; `REALM_COLLIDER_COACD_WORKERS` sets the pool); later builds read the cache. To regenerate, run
with `REALM_COLLIDER_CACHE` on an empty directory, or delete the `coacd_*.npz` files from the cache. Two cold
builds give bit-identical pieces, also across machines (login node and L40S node, 3 days apart).

What would differ is another CoACD build, library version or REALM parameter. `tests/golden/coacd_pins.json`
pins one digest per component (its pieces' vertices and triangles, in order), the CoACD version and the parameters
that shape the pieces:

- `make check` (`tests/test_coacd_pins.py`) fails when a pinned parameter changes, or when a pinned component in
  this machine's cache has other pieces; it skips that part when none is cached (CI) and checks the installed CoACD
  version inside the image.
- Full check, simulator image, CPU only (about 7 min on 8 CPUs plus the census): finds every component the plans
  decompose with Newton's own importer, builds them all in a fresh temporary cache and compares:

```sh
scripts/run_apptainer.sh python -m tooling.physics.coacd_pins --census --rebuild
```

- `python -m tooling.physics.coacd_pins` alone compares the cache (`--cache DIR`) with the pins; `--census` adds
  the components that are not pinned or no longer used (a new object, a changed rule).
- After a reviewed change (a CoACD upgrade, a new object, a changed parameter), re-pin with the same command plus
  `--write` and commit the table. `--write --partial` pins what an existing cache holds and lists the rest under
  `unbuilt` (reported, not failed); the first table (2026-11-22) was made that way from a login node's cache built
  by the image's CoACD 1.0.7. Re-pinned 2026-11-26 for the Newton 1.9 image (realm_a57b989.sif) from a full cold
  `--census --rebuild` (69 components, 722 s on 8 CPUs): Newton 1.9's importer gives 11 components new keys (other
  component bytes); 10 of them rebuild to the old pieces bit for bit, and `sm_dishware_plastic_tray_a01_01` splits
  differently (32 pieces as before, same bounds, summed hull volume 7.08e-4 -> 6.44e-4 m^3). A 1.6.1 cache misses
  those 11 and rebuilds them once. A change in pieces changes Newton's contacts: say which objects moved in the
  review.

## Troubleshooting

| Symptom | Action |
|---|---|
| `isaaclab` not found | Launch through the wrapper with plain `python` or `bash -c`, not `bash -lc` |
| Apptainer temporary-space error | Set a real per-job `REALM_TMP_DIR` |
| Fakeroot build fails on Lustre | Build on local disk, then copy the SIF |
| A V-BG cell sits in its first render for 30+ minutes, the log full of `Should not store into a bucket that has been deleted` / `Failed to load OVTex ... rebuilding` | The OVRTX cache has no disk: `REALM_OVERLAY_DIR=tmpfs`, or `OVRTX_DATASTORE_CACHE_PATH` on a full disk |
| A V-BG cell is silent for 15-40 minutes after `CUDA graph took`, CPU busy, GPU idle | Cold material compile; warm the cache first or allow more time |
| Kit dies at start with `Failed to create shared memory named carb-RStringInternals-<pid>` | A stale `/dev/shm` file from another user's process with a reused pid; rerun |
| Every run on a node hangs in `import carb` | Delete the stale `/dev/shm/sem.carbonite-sharedmemory` left by a killed Kit process |
| Every rendered OVRTX run on one GPU ends in Vulkan `ERROR_DEVICE_LOST` about 25 s in | A node or GPU fault; move to another node |
