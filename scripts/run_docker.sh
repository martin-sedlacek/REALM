#!/usr/bin/env bash
# Open the REALM 2.0 container (Docker) with the standard mounts, or run one command inside it.
#
#   export REALM_DATA_PATH=/path/to/realm/data      # holds realm_assets/ and the isaac-sim/ caches
#   ./scripts/run_docker.sh                                            # interactive shell, headless
#   ./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none --task_id 0 ...
#   ./scripts/run_docker.sh --gui                                      # forward X11 for --viz kit
#
# Optional overrides (host paths): REALM_IMAGE (realm:latest), REALM_ASSET_ROOT
# ($REALM_DATA_PATH/realm_assets -> /data/realm_assets), REALM_LOG_DIR (<repo>/logs -> /logs),
# CONTAINER_HOME (/root: the image's DOCKER_USER_HOME, where Kit and OVRTX keep their caches).
#
# Mounts follow Isaac Lab's docker-compose volume list: Kit's cache/data/logs under /isaac-sim/kit
# and the user-home caches, persisted under $REALM_DATA_PATH/isaac-sim so shaders and converted
# assets survive across runs. REALM's collider cache (~/.cache/realm: convex decompositions the importer
# fits on first use) persists the same way, under $REALM_DATA_PATH/isaac-sim/cache/realm. The repo is bound
# over the image's baked /app.
set -e -o pipefail

REALM_IMAGE="${REALM_IMAGE:-realm:latest}"
GUI=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gui) GUI=true; shift ;;
    -h|--headless) GUI=false; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ -z "${REALM_DATA_PATH:-}" ]]; then
  echo "REALM_DATA_PATH is not set. Set it to the directory holding realm_assets/ and the" >&2
  echo "isaac-sim/ caches, e.g. export REALM_DATA_PATH=/path/to/realm/data" >&2
  exit 1
fi

echo "The NVIDIA Omniverse License Agreement (EULA) must be accepted before Isaac Sim can start."
echo "https://docs.omniverse.nvidia.com/app_isaacsim/common/NVIDIA_Omniverse_License_Agreement.html"
if [[ "${ACCEPT_EULA:-}" != "Y" ]]; then
  while true; do
    read -r -p "Do you accept the Omniverse EULA? [y/n] " yn
    case $yn in
      [Yy]* ) break;;
      [Nn]* ) exit;;
      * ) echo "Please answer yes or no.";;
    esac
  done
fi

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REALM_ROOT=$( cd -- "$( dirname -- "${SCRIPT_DIR}" )" &> /dev/null && pwd )
ASSETS_HOST=${REALM_ASSET_ROOT:-$REALM_DATA_PATH/realm_assets}
LOGS_HOST=${REALM_LOG_DIR:-$REALM_ROOT/logs}
CHOME=${CONTAINER_HOME:-/root}
CACHE=$REALM_DATA_PATH/isaac-sim

mkdir -p "$ASSETS_HOST" "$LOGS_HOST" \
         "$CACHE/kit/cache" "$CACHE/kit/data" "$CACHE/kit/logs" \
         "$CACHE/cache/ov" "$CACHE/cache/pip" "$CACHE/cache/glcache" "$CACHE/cache/computecache" \
         "$CACHE/cache/warp" "$CACHE/cache/realm" "$CACHE/logs" "$CACHE/data" "$CACHE/documents"

GUI_ARGS=()
if [ "$GUI" = true ]; then
  xhost +local:root >/dev/null 2>&1 || true
  GUI_ARGS=(-e DISPLAY="${DISPLAY:-}" -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
fi

cd "$REALM_ROOT"
exec docker run --rm -it \
  --gpus all \
  --network=host \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT="${PRIVACY_CONSENT:-N}" \
  -e REALM_ASSET_ROOT=/data/realm_assets \
  -e REALM_LOG_DIR=/logs \
  "${GUI_ARGS[@]}" \
  -v "$REALM_ROOT":/app:rw \
  -v "$ASSETS_HOST":/data/realm_assets \
  -v "$LOGS_HOST":/logs:rw \
  -v "$CACHE/kit/cache":/isaac-sim/kit/cache:rw \
  -v "$CACHE/kit/data":/isaac-sim/kit/data:rw \
  -v "$CACHE/kit/logs":/isaac-sim/kit/logs:rw \
  -v "$CACHE/cache/ov":"$CHOME/.cache/ov":rw \
  -v "$CACHE/cache/pip":"$CHOME/.cache/pip":rw \
  -v "$CACHE/cache/warp":"$CHOME/.cache/warp":rw \
  -v "$CACHE/cache/realm":"$CHOME/.cache/realm":rw \
  -v "$CACHE/cache/glcache":"$CHOME/.cache/nvidia/GLCache":rw \
  -v "$CACHE/cache/computecache":"$CHOME/.nv/ComputeCache":rw \
  -v "$CACHE/logs":"$CHOME/.nvidia-omniverse/logs":rw \
  -v "$CACHE/data":"$CHOME/.local/share/ov/data":rw \
  -v "$CACHE/documents":"$CHOME/Documents":rw \
  "${REALM_IMAGE}" "$@"
