#!/bin/bash
# Open the REALM 2.0 container (Apptainer) with the standard binds, or run one command inside it.
#
#   export REALM_SIF=/path/to/realm.sif            # built from .docker/realm.def
#   export REALM_DATA_PATH=/path/to/realm/data     # holds realm_assets/ and the isaac-sim/ caches
#   ./scripts/run_apptainer.sh                                          # interactive shell
#   ./scripts/run_apptainer.sh python -u examples/02_evaluate.py --viz none --task_id 0 ...
#
# Optional overrides (all host paths):
#   REALM_ASSET_ROOT   SimReady / nucleus asset root   default $REALM_DATA_PATH/realm_assets  -> /data/realm_assets
#   REALM_LOG_DIR      run artifacts                   default <repo>/logs                     -> /logs
#   REALM_TMP_DIR      scratch bound over /tmp         default <repo>/tmp   (per-job dirs on clusters)
#   REALM_KIT_CACHE    host directory bound over /isaac-sim/kit/cache (shader caches, OVRTX derived-data cache).
#                      Default inside a Slurm job: a node-local per-job copy /tmp/<user>-kitcache-<jobid>, seeded
#                      once from the shared shader caches (several containers sharing one Lustre cache make
#                      Kit's DerivedDataCache reject stores and stall first renders for 30+ minutes).
#                      Outside Slurm, or with REALM_KIT_CACHE=shared: $REALM_DATA_PATH/isaac-sim/kit/cache.
#   REALM_APPTAINER_ARGS   extra flags, e.g. "--bind /scratch"
#
# Binds. The repo is bound over the image's baked /app so edits take effect without a rebuild (the
# entrypoint puts /app first on PYTHONPATH). Isaac Sim's kit/cache, kit/data and kit/logs live
# inside the read-only image -- docker-compose names them as volumes -- so host directories are
# bound there; the user-home caches (~/.cache/ov, ~/.cache/warp, ~/.nv/ComputeCache) land in the
# host $HOME, which Apptainer binds by default. /tmp is bound to real disk because the
# --writable-tmpfs overlay is capped (64 MiB on some hosts) and OVRTX / Kit spill into it.
#
# The entrypoint is called explicitly so both a built REALM image and the rootless base-image
# installation use the same Python environment. Never wrap the command in `bash -lc`: it re-sources
# ~/.bashrc and can shadow the container's python.
set -e

if [[ -z "${REALM_SIF:-}" ]]; then
  echo "REALM_SIF is not set. Set it to the REALM image, e.g. export REALM_SIF=/path/to/realm.sif" >&2
  exit 1
fi
if [[ -z "${REALM_DATA_PATH:-}" ]]; then
  echo "REALM_DATA_PATH is not set. Set it to the directory holding realm_assets/ and the" >&2
  echo "isaac-sim/ caches, e.g. export REALM_DATA_PATH=/path/to/realm/data" >&2
  echo "Fetch the assets with: ./setup.sh --assets   (or python -m realm.assets.fetch --catalog)" >&2
  exit 1
fi

if ! apptainer exec "$REALM_SIF" test -x /opt/isaaclab-venv/bin/python; then
  echo "ERROR: $REALM_SIF does not provide the Isaac Lab Python environment." >&2
  exit 1
fi

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REALM_ROOT=$( cd -- "$( dirname -- "${SCRIPT_DIR}" )" &> /dev/null && pwd )

ASSETS_HOST=${REALM_ASSET_ROOT:-$REALM_DATA_PATH/realm_assets}
LOGS_HOST=${REALM_LOG_DIR:-$REALM_ROOT/logs}
TMP_HOST=${REALM_TMP_DIR:-$REALM_ROOT/tmp}
KIT_CACHE=$REALM_DATA_PATH/isaac-sim/kit
if [[ -z "${REALM_KIT_CACHE:-}" && -n "${SLURM_JOB_ID:-}" && -d /tmp ]]; then
  REALM_KIT_CACHE=/tmp/$(id -un)-kitcache-$SLURM_JOB_ID
fi
if [[ "${REALM_KIT_CACHE:-shared}" == "shared" ]]; then
  KIT_CACHE_HOST=$KIT_CACHE/cache
else
  KIT_CACHE_HOST=$REALM_KIT_CACHE
  mkdir -p "$KIT_CACHE_HOST"
  # Seed the per-run cache with the compiled shaders once; concurrent starts in one job wait on the lock.
  (
    flock 9
    if [[ ! -e "$KIT_CACHE_HOST/.seeded" ]]; then
      for sub in Kit ogn_generated shadercache nv_shadercache ovrtx_shadercache ovrtx_datastore; do
        [[ -d "$KIT_CACHE/cache/$sub" && ! -e "$KIT_CACHE_HOST/$sub" ]] && cp -r "$KIT_CACHE/cache/$sub" "$KIT_CACHE_HOST/"
      done
      touch "$KIT_CACHE_HOST/.seeded"
    fi
  ) 9>"$KIT_CACHE_HOST/.seed.lock"
fi
EXTRA_BINDS=()
for library in /usr/lib64/libnvidia-ngx.so.1 /usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1; do
  if [[ -e "$library" ]]; then
    EXTRA_BINDS+=(--bind "$(readlink -f "$library"):/usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1")
    break
  fi
done
if [[ -d "$REALM_DATA_PATH/control-venv" ]]; then
  EXTRA_BINDS+=(--bind "$REALM_DATA_PATH/control-venv:/opt/realm-control-venv")
fi
PYDEPS_HOST=${REALM_PYDEPS:-$REALM_DATA_PATH/pydeps312}
if [[ -d "$PYDEPS_HOST" ]]; then
  EXTRA_BINDS+=(--bind "$PYDEPS_HOST:/opt/realm-pydeps" --env REALM_PYDEPS=/opt/realm-pydeps)
fi
if [[ -d "$ASSETS_HOST/bimanual/assets" ]]; then
  EXTRA_BINDS+=(--env REALM_BIMANUAL_ROOT=/data/realm_assets/bimanual)
fi

# Apptainer requires bind sources to exist.
mkdir -p "$ASSETS_HOST" "$LOGS_HOST" "$TMP_HOST" \
         "$KIT_CACHE_HOST" "$KIT_CACHE/data" "$KIT_CACHE/logs"

cd "$REALM_ROOT"
if [ $# -eq 0 ]; then
  set -- /bin/bash --norc --noprofile
fi

# Writable root. --writable-tmpfs is capped at 64 MiB and Kit's DerivedDataCache measures its disk
# budget there (not on the cache bind), so it reports "max cache size 0.000 GB", rejects every chunk
# over 1 GiB (V-BG rooms such as Hospital) and the renderer loops on OVTex rebuilds. Inside a Slurm
# job a node-local directory overlay gives the container the node disk instead. REALM_OVERLAY_DIR
# names the parent directory (one subdirectory per container); REALM_OVERLAY_DIR=tmpfs keeps the
# tmpfs overlay.
WRITABLE=(--writable-tmpfs)
OVERLAY_DIR=""
if [[ "${REALM_OVERLAY_DIR:-}" != "tmpfs" && ( -n "${REALM_OVERLAY_DIR:-}" || ( -n "${SLURM_JOB_ID:-}" && -d /tmp ) ) ]]; then
  OVERLAY_DIR=${REALM_OVERLAY_DIR:-/tmp/$(id -un)-overlay-${SLURM_JOB_ID:-nojob}}/$$
  mkdir -p "$OVERLAY_DIR"
  WRITABLE=(--overlay "$OVERLAY_DIR")
fi

# The host's REALM_ASSET_ROOT / REALM_LOG_DIR name HOST paths; inside the container they must name
# the bind targets, so both are set explicitly (Apptainer passes the host environment through).
APPTAINER_CMD=(apptainer exec
  --userns
  --nv
  "${WRITABLE[@]}"
  --pwd /app
  --bind "$REALM_ROOT":/app
  --bind "$ASSETS_HOST":/data/realm_assets
  --bind "$LOGS_HOST":/logs
  --bind "$KIT_CACHE_HOST":/isaac-sim/kit/cache
  --bind "$KIT_CACHE/data":/isaac-sim/kit/data
  --bind "$KIT_CACHE/logs":/isaac-sim/kit/logs
  --bind "$TMP_HOST":/tmp
  --env TMPDIR=/tmp
  --env REALM_ASSET_ROOT=/data/realm_assets
  --env REALM_LOG_DIR=/logs
  --env NVIDIA_DRIVER_CAPABILITIES=all
  --env PYTHONUNBUFFERED=1
  "${EXTRA_BINDS[@]}"
  ${REALM_APPTAINER_ARGS:-}
  "$REALM_SIF"
  /app/.docker/realm-entrypoint.sh
  "$@")
if [[ -z "$OVERLAY_DIR" ]]; then
  exec "${APPTAINER_CMD[@]}"
fi
# Keep the shell to remove the overlay afterwards; forward termination to the container.
"${APPTAINER_CMD[@]}" &
APPTAINER_PID=$!
trap 'kill -TERM "$APPTAINER_PID" 2>/dev/null' TERM INT HUP
RC=0
wait "$APPTAINER_PID" || RC=$?   # (set -e: a trapped signal makes wait return 128+signal)
if kill -0 "$APPTAINER_PID" 2>/dev/null; then
  # A trapped signal interrupted the first wait; wait for the container to actually exit.
  wait "$APPTAINER_PID" || RC=$?
fi
rm -rf "$OVERLAY_DIR"
rmdir "$(dirname "$OVERLAY_DIR")" 2>/dev/null || true   # the per-job parent, once its last container is gone
exit "$RC"
