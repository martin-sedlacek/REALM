# Installation

This page installs the host tools, builds the container image and downloads the assets. REALM is not
pip-installed: the simulator comes from one image built on `nvcr.io/nvidia/isaac-sim:6.2.0` with Isaac Lab main
85362ac33d (Newton 1.9 kitless, PhysX through Isaac Sim 6.2's Kit, OVRTX 0.7), and REALM runs inside it with the repository mounted at `/app`.

| Requirement | Needed for | Notes |
| --- | --- | --- |
| Linux, NVIDIA GPU, Docker or Apptainer | Simulation | ≥ 16 GB VRAM for single-env / small waves; 24–48 GB (e.g. L40S) for 16–32 parallel envs |
| Disk space | Container, assets, caches | ~25–35 GB total (container image + SimReady catalogue + Kit/OVRTX shader caches) |
| [uv](https://docs.astral.sh/uv/) | Host tools | Tests, planning, asset download, Streamlit results viewer |
| Network access to `nvcr.io` and Hugging Face | One-time setup | Building the image and downloading assets (offline runs supported afterwards) |

## Host tools

```sh
git clone https://github.com/martin-sedlacek/REALM.git
cd REALM
uv sync --locked
uv run make check          # lint + host tests; no GPU needed
```

## Container image

```sh
./setup.sh --docker                                   # docker build -t realm:latest -f .docker/realm.Dockerfile .
./setup.sh --apptainer --sif-path /path/to/realm.sif  # apptainer build from .docker/realm.def; exports REALM_SIF
```

`--force-build` rebuilds an existing image. The image adds the policy clients, video encoding and an isolated
DM Robotics control environment (`/opt/realm-control-venv`) to Isaac Lab's.

- `nvcr.io` may require `docker login nvcr.io`.
- Recheck an existing SIF without a GPU: `apptainer test /path/to/realm.sif`.
- A 1.x image cannot run this version.
- Always launch through `./scripts/run_docker.sh` (add `--gui` for X11) or `./scripts/run_apptainer.sh`
  with plain `python` or `bash -c`, never `bash -lc`.

| Host path | Container path | Notes |
| --- | --- | --- |
| The checkout | `/app` | Shadows the image's copy, so local edits need no rebuild |
| `$REALM_ASSET_ROOT` (default `$REALM_DATA_PATH/realm_assets`) | `/data/realm_assets` | Downloaded SimReady, room, HDRI, and twin assets |
| `$REALM_LOG_DIR` (default `<repo>/logs`) | `/logs` | Evaluation reports, plans, trajectories, and videos |
| `$REALM_TMP_DIR` (default `<repo>/tmp`) | `/tmp` | Apptainer only; set a real-disk path per Slurm job |

## Assets

Run on a networked host or CPU node. `setup.sh --assets` uses `uv` on the host; the Nucleus mirror command needs
the image (inside it `/data/realm_assets` is the host asset root, `$REALM_DATA_PATH/realm_assets` by default).

```sh
export REALM_DATA_PATH=/path/to/realm/data
export REALM_SIF=/path/to/realm.sif
./setup.sh --assets --data-path "$REALM_DATA_PATH"        # SimReady catalogue + registry_fetch -> $REALM_DATA_PATH/realm_assets
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus   # DROID robot USD closure
```

| Source | Contents |
| --- | --- |
| SimReady catalogue (`setup.sh --assets`) | DROID twin objects and every perturbation candidate, verified against each package's BOM |
| Object-list sources, rooms and HDRIs (`setup.sh --assets`, its second step `realm.assets.registry_fetch`) | The Hugging Face meshes the plans draw outside the catalogue (Palatial, ForgeCAD), the V-BG rooms with the files they reference, and the default HDRIs, under `$REALM_DATA_PATH/realm_assets` |
| Twin prepare step (`tooling.twins.prepare`) | The ten DROID twins' panoramas (Poly Haven, CC0), room proxies and furniture (dressed in SimReady tile textures, CC-BY-4.0), built from public sources pinned by SHA-256 |
| Nucleus mirror (`realm.assets.nucleus`) | The DROID robot USD and its referenced USD, MDL and texture files, for offline nodes |

`setup.sh --assets` fetches the full pinned catalogue; a task-only download does not cover the settings that
draw new objects. It then copies the checkout's committed object sources and the rooms' dependency list next to the catalogue
and runs the registry fetch, which downloads the object list's other sources, the V-BG rooms (with the files they
reference) and the default HDRIs under `$REALM_DATA_PATH/realm_assets`. Host tools and the container find them there
from `REALM_ASSET_ROOT` alone. After a first `setup.sh --assets`, the fetch reruns on its own as

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.registry_fetch
```

Export `HF_TOKEN` if anonymous Hugging Face downloads are rate-limited (HTTP 429). Repeated
fetches skip verified packages. The container entrypoint finds the Nucleus mirror and sets `REALM_NUCLEUS_DIR`.

The DROID twins' panoramas, room proxies, and furniture are built once from public sources on the host
(requires network and `uv`):

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare
```

This writes `twins/<task>/` and `twin__<task>.jpg` under `$REALM_ASSET_ROOT` and verifies every file
against `realm/config/twins/derived_assets.json` (use `usd-core==26.11` so USD output matches). A DROID
run refuses to start if a required twin file is missing or modified; rerun the command above to rebuild.
Useful flags: `--tasks T ...` (subset), `--check-only` (verify without writing).

### Offline / HPC nodes (Nucleus mirror)

On networked nodes, Isaac Lab fetches the DROID robot USD (`franka.usd`, variant `Gripper=Robotiq_2F_85`)
from NVIDIA's asset server (`ISAAC_NUCLEUS_DIR`). For offline compute nodes, mirror it once from a
networked node:

```sh
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus
```

When the mirror's SHA-256 manifest is present, the container entrypoint sets `REALM_NUCLEUS_DIR`
automatically. Pass `--verify-only` to check an existing mirror.

Partial downloads for development:

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.fetch --tasks
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.fetch --catalog --verify-only
```

| `realm.assets.fetch` flag | Effect |
| --- | --- |
| `--catalog` / `--tasks` / `--packages ID ...` | Every catalogue package / the packages the task and stage configs reference / named packages |
| `--verify-only` | Check what is on disk; download nothing |
| `--dry-run` | List what would be downloaded |
| `--force` | Download again even when the BOM verifies |
| `--no-textures` | USD layers only; not usable for rendered evaluations |
| `--revision REV` | Dataset revision (default `main`) |

## Check the installation

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm validate --assets
```

Then run the [Quickstart](Quick-Start.md) rollout on a GPU node. A debug rollout checks the plumbing, not task
success or physical fidelity.

<details>
<summary>Contributors: running host DM Robotics IK tests without the container</summary>

Inside the container image, the DM Robotics Cartesian IK worker lives in `/opt/realm-control-venv`. To run
`tests/test_droid_mujoco.py` directly on the host (as CI's `droid-control` job does):

```sh
uv venv --python 3.12 .control-venv
uv pip install --python .control-venv/bin/python -r .docker/control-requirements.lock
MUJOCO_GL=disable PYTHONPATH=. .control-venv/bin/python -m pytest -q tests/test_droid_mujoco.py
REALM_CONTROL_PYTHON=$PWD/.control-venv/bin/python python3 tests/check_control_env.py
```

</details>
