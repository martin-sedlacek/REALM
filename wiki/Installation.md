# Installation

This page installs the host tools, builds the container image and downloads the assets. REALM is not
pip-installed: the simulator comes from one image built on `nvcr.io/nvidia/isaac-sim:6.2.0` with Isaac Lab main
85362ac33d (Newton 1.9 kitless, PhysX through Isaac Sim 6.2's Kit, OVRTX 0.7), and REALM runs inside it with the repository mounted at `/app`.

| Requirement | Needed for |
|---|---|
| Linux, NVIDIA GPU, Docker or Apptainer | Simulation |
| [uv](https://docs.astral.sh/uv/) | Host tools: tests, planning, asset download, results viewer |
| Network access to `nvcr.io` and Hugging Face | Building the image, downloading assets (once) |

## Host tools

```sh
git clone https://github.com/martin-sedlacek/REALM_v2.git
cd REALM_v2
uv sync --locked
uv run make check          # lint + host tests; no GPU needed
```

The DROID end-effector mapper's DM Robotics tests run in an isolated CPU venv (in the image:
`/opt/realm-control-venv`, the `test_control_cpu` suite entry). To run them on the host, build that venv as CI's
droid-control job does:

```sh
uv venv --python 3.12 .control-venv
uv pip install --python .control-venv/bin/python -r .docker/control-requirements.lock
MUJOCO_GL=disable PYTHONPATH=. .control-venv/bin/python -m pytest -q tests/test_droid_mujoco.py
REALM_CONTROL_PYTHON=$PWD/.control-venv/bin/python python3 tests/check_control_env.py   # test_control_cpu
```

## Container image

```sh
./setup.sh --docker                                   # docker build -t realm:latest -f .docker/realm.Dockerfile .
./setup.sh --apptainer --sif-path /path/to/realm.sif  # apptainer build from .docker/realm.def; exports REALM_SIF
```

`--force-build` rebuilds an existing image. The image adds the policy clients, video encoding and an isolated
DM Robotics control environment (`/opt/realm-control-venv`) to Isaac Lab's.

- `nvcr.io` may require `docker login nvcr.io`.
- Build Apptainer images on local disk; fakeroot builds can fail on Lustre. Copy the SIF afterwards.
- Recheck an existing SIF without a GPU: `apptainer test /path/to/realm.sif`.
- A 1.x image cannot run this version.

## Assets

Run on a networked host or CPU node. `setup.sh --assets` uses `uv` on the host; the Nucleus mirror command needs
the image (inside it `/data/realm_assets` is the host asset root, `$REALM_DATA_PATH/realm_assets` by default).

```sh
export REALM_DATA_PATH=/path/to/realm/data
export REALM_SIF=/path/to/realm.sif
./setup.sh --assets --data-path "$REALM_DATA_PATH"        # SimReady catalogue + registry_fetch -> $REALM_DATA_PATH/realm_assets
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus   # DROID robot USD closure
```

The shared-engine robots also need their object sources, rooms and HDRIs (needs the image):

```sh
scripts/prepare_assets.sh --data-path "$REALM_DATA_PATH"  # shared-engine objects, rooms, HDRIs
```

| Source | Contents |
|---|---|
| SimReady catalogue (`setup.sh --assets`) | DROID twin objects and every perturbation candidate, verified against each package's BOM |
| Object-list sources, rooms and HDRIs (`setup.sh --assets`, its second step `realm.assets.registry_fetch`) | The Hugging Face meshes the plans draw outside the catalogue (Palatial, ForgeCAD), the V-BG rooms with the files they reference, and the default HDRIs, under `$REALM_DATA_PATH/realm_assets` |
| `scripts/prepare_assets.sh` | Shared-engine object sources, robots, rooms and HDRIs (object wrappers are built from the registry at scene build) |
| Twin prepare step (`tooling.twins.prepare`) | The ten DROID twins' panoramas (Poly Haven, CC0), room proxies and furniture (dressed in SimReady tile textures, CC-BY-4.0), built from public sources pinned by SHA-256 |
| Nucleus mirror (`realm.assets.nucleus`) | The DROID robot USD and its referenced USD, MDL and texture files, for offline nodes |
| Repository (`custom_assets/`, `realm/robots/`) | Robot profiles, YAM and Unitree assets, REALM's drawer cabinet and switch |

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

The DROID twins' panoramas, room proxies and furniture are built by the twin prepare step, the only way to obtain
them (host, network, `uv`):

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare
```

It downloads the nine Poly Haven panoramas and the SimReady tile textures, each checked against its SHA-256 in
`tooling/twins/sources.yaml` (a tile already in a fetched catalogue package is copied), builds the files the twin
stages reference under `$REALM_ASSET_ROOT` (`twins/<task>/` and the `twin__<task>.jpg` panoramas), and prints one
line per file, `equal` to the digest in `realm/config/twins/derived_assets.json`, `same content` (a USD file with the
same prims and values written in another order), `differs` or `missing`; it exits non-zero unless all pass.
`--tasks T ...` limits it to some twins, `--check-only` rechecks what is on disk (read-only), and
`--reference ROOT` compares with another prepared root instead (an image within 2 levels of its pixels passes as
`within bound`, a USD file with its prims and values written in another order as `same content`). Use `usd-core`
26.11 and the locked Pillow (12.3.0) as above: another USD version can write other bytes.
A DROID run refuses to start when a twin file its plan loads is missing or its content is not what this
checkout generates (the message names the file); rerun the prepare step.

Partial downloads for development:

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.fetch --tasks
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm.assets.fetch --catalog --verify-only
```

| `realm.assets.fetch` flag | Effect |
|---|---|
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

This plans every DROID cell and every shared task on the host and checks that each robot's USD is installed; it
prints a JSON report and exits non-zero on an error.

Then run the [Quickstart](Quick-Start.md) rollout on a GPU node. A debug rollout checks the plumbing, not task
success or physical fidelity; the maintainer's acceptance gates are in the
[verification protocol](Verification-Protocol.md).
