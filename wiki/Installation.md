# Installation

This page installs the host tools, builds the container image and downloads the assets. REALM is not
pip-installed: the simulator comes from one image built on `nvcr.io/nvidia/isaac-sim:6.2.0` with Isaac Lab main
85362ac33d (Newton 1.9 kitless, PhysX through Isaac Sim 6.2's Kit, OVRTX 0.7), and REALM runs inside it with the repository mounted at `/app`.

| Requirement | Needed for |
| --- | --- |
| Linux, NVIDIA GPU, Docker or Apptainer | Simulation |
| [uv](https://docs.astral.sh/uv/) | Host tools: tests, planning, asset download, results viewer |
| Network access to `nvcr.io` and Hugging Face | Building the image, downloading assets (once) |

## Host tools

```sh
git clone https://github.com/martin-sedlacek/REALM.git
cd REALM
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
- Recheck an existing SIF without a GPU: `apptainer test /path/to/realm.sif`.
- A 1.x image cannot run this version.

## Assets

Run on a networked host or CPU node (compute nodes often have no outbound network):

```sh
./setup.sh --assets --data-path /path/to/realm/data     # exports REALM_DATA_PATH
```

It fills `$REALM_DATA_PATH/realm_assets` in three steps, each checked against pinned digests and skipping what
already verifies:

| Step | Contents |
| --- | --- |
| `realm.assets.fetch --catalog` | The SimReady catalogue: the twin objects and every perturbation candidate, checked against each package's BOM |
| `realm.assets.registry_fetch` | The object list's other sources (Hugging Face meshes: Palatial, ForgeCAD), the V-BG rooms with the files they reference, and the default HDRIs |
| `tooling.twins.prepare` | The ten DROID twins: Poly Haven panoramas (CC0), room proxies and furniture dressed in SimReady tile textures, built from sources pinned by SHA-256 in `tooling/twins/sources.yaml` |

Export `HF_TOKEN` if anonymous Hugging Face downloads are rate-limited (HTTP 429). Each step reruns on its own, for
example after a checkout update:

```sh
export REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets"
uv run python -m realm.assets.registry_fetch
uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare     # --check-only: verify, write nothing
```

The twin step prints one line per file (`equal`, `same content`, `differs` or `missing` against
`realm/config/twins/derived_assets.json`) and exits non-zero unless all pass. Use `usd-core` 26.11 and the locked
Pillow as above: another USD version can write other bytes. A DROID run refuses to start when a twin file its plan
loads is missing or differs, and names the file.

### The robot model on offline nodes

The DROID robot is Isaac Sim's Nucleus `franka.usd` (variant `Gripper=Robotiq_2F_85`), used under NVIDIA's Isaac Sim
asset terms and not redistributed. With network access Isaac Lab opens it from NVIDIA's asset server. For offline
nodes, mirror it once from a networked node with the image:

```sh
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus
```

This copies `franka.usd` and every USD, MDL and texture file it references, with a SHA-256 manifest; the container
entrypoint then points `REALM_NUCLEUS_DIR` at the mirror. `--verify-only` checks it. Without network or mirror the
simulator fails when it spawns the robot.

### Partial downloads

| `realm.assets.fetch` flag | Effect |
| --- | --- |
| `--catalog` / `--tasks` / `--packages ID ...` | Every catalogue package / the packages the task and stage configs reference / named packages |
| `--verify-only` | Check what is on disk; download nothing |
| `--dry-run` | List what would be downloaded |
| `--force` | Download again even when the BOM verifies |
| `--no-textures` | USD layers only; not usable for rendered evaluations |
| `--revision REV` | Dataset revision (default `main`) |

A task-only download (`--tasks`) does not cover the settings that draw new objects.

## Check the installation

```sh
REALM_ASSET_ROOT="$REALM_DATA_PATH/realm_assets" uv run python -m realm validate --assets
```

Then run the [Quickstart](Quick-Start.md) rollout on a GPU node. A debug rollout checks the plumbing, not task
success or physical fidelity; the release's validation is
summarised in the [release notes](Release-Notes.md#validation).
