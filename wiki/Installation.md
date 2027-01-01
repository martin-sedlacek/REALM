# Installation

REALM is currently not
pip-installable - the simulator requires an image built on `nvcr.io/nvidia/isaac-sim:6.2.0` and REALM runs inside it with the repository mounted at `/app`. You will need to install [Docker](https://docs.docker.com/engine/install/) or [Apptainer](https://apptainer.org/docs/admin/main/installation.html) in order to run the software, as well as [uv](https://docs.astral.sh/uv/getting-started/installation/) to download the assets, verify installation, and run local tools.
<!--with Isaac Lab main
85362ac33d (Newton 1.9 kitless, PhysX through Isaac Sim 6.2's Kit, OVRTX 0.7)--> 

| Requirement | Notes |
| --- | --- |
| Linux, NVIDIA GPU | ≥ 16 GB VRAM (ideally 24–48 GB, e.g. L40S, for 16–32 parallel envs). Must be an RTX-capable GPU compatible with Isaac Sim 6.2 — GPUs without RT Cores (such as A100 / H100) are not supported (see [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)). |
| Disk space | Reserve up to 35 GB total (container image, assets and Kit/OVRTX shader caches) |
| Software requirements | [Docker](https://docs.docker.com/engine/install/) or [Apptainer](https://apptainer.org/docs/admin/main/installation.html) (container runtime), [uv](https://docs.astral.sh/uv/getting-started/installation/) (asset download, tests, and host tools) |
| Internet access | Needed once to build the container and download assets; compute nodes can run completely offline afterwards (see [Offline / HPC nodes](#optional-offline--hpc-node-setup)). |

## 1. Code checkout

```sh
git clone https://github.com/martin-sedlacek/REALM.git
cd REALM
uv sync --locked
uv run make check          # lint + host tests; no GPU needed
```

## 2. Building a container 

```sh
./setup.sh --docker                                   # docker build -t realm:latest -f .docker/realm.Dockerfile .
./setup.sh --apptainer --sif-path /path/to/realm.sif  # apptainer build from .docker/realm.def; exports REALM_SIF
```

The image adds the policy clients, video encoding, and an isolated DM Robotics control environment (`/opt/realm-control-venv`) to Isaac Lab's. The `--force-build` flag rebuilds from scratch even if an image already exists (e.g., from a previous version of REALM).

> [!WARNING]
> Pulling the base Isaac Sim image from `nvcr.io` may require `docker login nvcr.io` (with a free NVIDIA NGC account).

<!-- - Always launch through `./scripts/run_docker.sh` (add `--gui` for X11) or `./scripts/run_apptainer.sh`
  with plain `python` or `bash -c`, never `bash -lc`.-->

The following container binds are worth noting explicitly as you might wish to customize them later to fit your file system:

| Host path | Container path | Notes |
| --- | --- | --- |
| The REALM checkout (`<repo>`, parent of `scripts/`) | `/app` | Shadows the image's copy, so local edits need no rebuild |
| `$REALM_ASSET_ROOT` (default `$REALM_DATA_PATH/realm_assets`) | `/data/realm_assets` | Downloaded SimReady, room, HDRI, and scene assets |
| `$REALM_LOG_DIR` (default `<repo>/logs`) | `/logs` | Evaluation reports, plans, trajectories, and videos |
| `$REALM_TMP_DIR` (default `<repo>/tmp`) | `/tmp` | Apptainer only; set a real-disk path per Slurm job if running concurrent evaluations on multiple GPUs |

## 3. Asset Download

> [!WARNING]
> Run on a networked host (e.g., on most compute clusters, use the login node or a download node).

<!--`setup.sh --assets` uses `uv` on the host; the Nucleus mirror command needs
the image (inside it `/data/realm_assets` is the host asset root, `$REALM_DATA_PATH/realm_assets` by default).-->

```sh
export REALM_DATA_PATH=/path/to/realm/data
export REALM_SIF=/path/to/realm.sif
./setup.sh --assets --data-path "$REALM_DATA_PATH"        # SimReady assets + registry_fetch -> $REALM_DATA_PATH/realm_assets
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus   # DROID robot USD closure
```

<!--
| Source | Contents |
| --- | --- |
| SimReady assets (`setup.sh --assets`) | DROID10 task objects and every perturbation candidate, verified against each package's BOM |
| Object-list sources, rooms and HDRIs (`setup.sh --assets`, its second step `realm.assets.registry_fetch`) | The Hugging Face meshes the plans draw outside SimReady (Palatial, ForgeCAD), the V-BG rooms with the files they reference, and the default HDRIs, under `$REALM_DATA_PATH/realm_assets` |
| Scene prepare step (`tooling.twins.prepare`) | The ten DROID10 scenes' panoramas (Poly Haven, CC0), room proxies and furniture (dressed in SimReady tile textures, CC-BY-4.0), built from public sources pinned by SHA-256 |
| Nucleus mirror (`realm.assets.nucleus`) | The DROID robot USD and its referenced USD, MDL and texture files, for offline nodes |
-->

<!-- `setup.sh --assets` downloads and verifies all required assets (SimReady assets, extra meshes, `V-BG` rooms, and
default HDRIs) into `$REALM_DATA_PATH/realm_assets`. -->
> [!TIP]
> Export `HF_TOKEN` if Hugging Face rate-limits anonymous downloads (HTTP 429); re-runs skip already-verified packages.

Next, build the ten DROID10 scenes' panoramas, room proxies, and furniture (requires `uv` and network access):

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare
```

<!-- This writes `twins/<task>/` and `twin__<task>.jpg` under `$REALM_ASSET_ROOT` and verifies every file
against `realm/config/twins/derived_assets.json` (use `usd-core==26.11` so USD output matches). A DROID
run refuses to start if a required twin file is missing or modified; rerun the command above to rebuild.
Useful flags: `--tasks T ...` (subset), `--check-only` (verify without writing). -->

### *(optional)* Offline / HPC node setup

On networked nodes, Isaac Lab fetches the DROID robot USD from NVIDIA's asset server (`ISAAC_NUCLEUS_DIR`). For offline compute nodes, mirror it once from a
networked node:

```sh
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus
```

When the mirror's SHA-256 manifest is present, the container entrypoint sets `REALM_NUCLEUS_DIR`
automatically. You can pass `--verify-only` to check an existing mirror is working once set up.

<!-- Partial downloads for development:

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.fetch --tasks
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.fetch --catalog --verify-only
``` -->

<!-- | `realm.assets.fetch` flag | Effect |
| --- | --- |
| `--catalog` / `--tasks` / `--packages ID ...` | Every SimReady package / the packages the task and stage configs reference / named packages |
| `--verify-only` | Check what is on disk; download nothing |
| `--dry-run` | List what would be downloaded |
| `--force` | Download again even when the BOM verifies |
| `--no-textures` | USD layers only; not usable for rendered evaluations |
| `--revision REV` | Dataset revision (default `main`) | -->

## 4. Check the installation on a GPU

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm validate --assets
```

## 5. Next steps

Then run the [Quickstart](Quick-Start.md) rollout on a GPU node. A debug rollout checks the plumbing, not task
success or physical fidelity.

<!-- <details>
<summary>Contributors: running host DM Robotics IK tests without the container</summary>

Inside the container image, the DM Robotics Cartesian IK worker lives in `/opt/realm-control-venv`. To run
`tests/test_droid_mujoco.py` directly on the host (as CI's `droid-control` job does):

```sh
uv venv --python 3.12 .control-venv
uv pip install --python .control-venv/bin/python -r .docker/control-requirements.lock
MUJOCO_GL=disable PYTHONPATH=. .control-venv/bin/python -m pytest -q tests/test_droid_mujoco.py
REALM_CONTROL_PYTHON=$PWD/.control-venv/bin/python python3 tests/check_control_env.py
```

</details> -->
