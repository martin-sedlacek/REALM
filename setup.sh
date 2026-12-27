#!/bin/bash
# Build the REALM 1.5 container and fetch its assets.
#
#   ./setup.sh --docker                     build realm:latest from .docker/realm.Dockerfile
#   ./setup.sh --apptainer [--sif-path P]   build realm.sif from .docker/realm.def (exports REALM_SIF)
#   ./setup.sh --assets [--data-path D]     download the SimReady packages the catalogue references into
#                                           D/realm_assets (default ./data), then the object list's other sources,
#                                           rooms and HDRIs (realm.assets.registry_fetch) into D/realm_assets/realm,
#                                           build the ten DROID twins (tooling.twins.prepare), and export
#                                           REALM_DATA_PATH
#   --force-build                           rebuild even if the image exists
#
# The asset fetch runs on the HOST through the uv environment (`uv sync --locked` first): it needs
# only huggingface_hub, no GPU, and cluster compute nodes usually have no outbound network while
# login nodes do. Nothing else is downloaded: the robot comes from Isaac Sim's own asset pack
# (ISAAC_NUCLEUS_DIR, resolved by Isaac Lab inside the container; a local mirror can be placed under
# $REALM_DATA_PATH/realm_assets/nucleus and pointed at with REALM_NUCLEUS_DIR).
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

CONTAINER_TYPE=""
FETCH_ASSETS=false
FORCE_BUILD=false
DATA_PATH="$SCRIPT_DIR/data"
SIF_PATH=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --docker)
      [ -n "$CONTAINER_TYPE" ] && { echo "Error: --docker and --apptainer cannot be used together." >&2; exit 1; }
      CONTAINER_TYPE="docker"; shift ;;
    --apptainer)
      [ -n "$CONTAINER_TYPE" ] && { echo "Error: --docker and --apptainer cannot be used together." >&2; exit 1; }
      CONTAINER_TYPE="apptainer"; shift ;;
    --force-build) FORCE_BUILD=true; shift ;;
    --assets|--dataset) FETCH_ASSETS=true; shift ;;
    --data-path) DATA_PATH="$2"; shift 2 ;;
    --sif-path) SIF_PATH="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [ -n "$SIF_PATH" ] && [ "$CONTAINER_TYPE" != "apptainer" ]; then
  echo "Error: --sif-path can only be used with --apptainer." >&2
  exit 1
fi
if [ -z "$CONTAINER_TYPE" ] && [ "$FETCH_ASSETS" = false ]; then
  CONTAINER_TYPE="docker"
fi

# --- helper: add or update an environment variable in ~/.bashrc ----------------------------------

add_to_bashrc() {
    [ "$#" -eq 2 ] || { echo "Usage: add_to_bashrc VAR_NAME VAR_VALUE" >&2; return 1; }
    local VAR_NAME="$1" VAR_VALUE="$2" SCRIPT_NAME="setup.sh"
    case "$VAR_NAME" in
      [a-zA-Z_][a-zA-Z0-9_]*) ;;
      *) echo "Invalid variable name: $VAR_NAME" >&2; return 1 ;;
    esac
    local BASHRC="$HOME/.bashrc"
    printf -v EXPORT_LINE 'export %s=%q' "$VAR_NAME" "$VAR_VALUE"
    local MARKER_BEGIN="# >>> $VAR_NAME (managed by REALM:$SCRIPT_NAME) >>>"
    local MARKER_END="# <<< $VAR_NAME (managed by REALM:$SCRIPT_NAME) <<<"
    touch "$BASHRC"
    local tmp
    tmp="$(mktemp "${BASHRC}.XXXXXX")" || { echo "Failed to create temporary file for $BASHRC" >&2; return 1; }
    if ! awk -v b="$MARKER_BEGIN" -v e="$MARKER_END" '
    BEGIN { inblock = 0 }
    $0 == b { inblock = 1; next }
    $0 == e { inblock = 0; next }
    !inblock { print }
    ' "$BASHRC" > "$tmp"; then
      echo "Failed to process $BASHRC with awk" >&2; rm -f "$tmp"; return 1
    fi
    mv "$tmp" "$BASHRC" || { echo "Failed to replace $BASHRC" >&2; rm -f "$tmp"; return 1; }
    { echo; echo "$MARKER_BEGIN"; echo "$EXPORT_LINE"; echo "$MARKER_END"; } >> "$BASHRC"
    echo "$VAR_NAME added to ~/.bashrc:"
    echo "  $EXPORT_LINE"
    echo "Run:  source \"$BASHRC\"  or open a new shell to apply it."
}

# --- builds ---------------------------------------------------------------------------------------

build_docker_image() {
    if [ "$FORCE_BUILD" = false ] && docker image inspect realm:latest &> /dev/null; then
        echo "Docker image realm:latest already exists, skipping build (--force-build to rebuild)."
        return
    fi
    echo "Building docker image from .docker/realm.Dockerfile (base: nvcr.io/nvidia/isaac-sim:6.2.0 + Isaac Lab main)..."
    echo "The base image is pulled from NGC; log in first if needed: docker login nvcr.io"
    ( cd "$SCRIPT_DIR" && DOCKER_BUILDKIT=1 docker build -t realm:latest -f .docker/realm.Dockerfile . )
}

build_apptainer_image() {
    local OUT_SIF="${SIF_PATH:-$SCRIPT_DIR/realm.sif}"
    if [ "$FORCE_BUILD" = false ] && [ -f "$OUT_SIF" ]; then
        echo "Image $OUT_SIF already exists, skipping build (--force-build to rebuild)."
        export REALM_SIF=$OUT_SIF
        add_to_bashrc "REALM_SIF" "$OUT_SIF"
        return
    fi
    local DEF_FILE="$SCRIPT_DIR/.docker/realm.def"
    [ -f "$DEF_FILE" ] || { echo "ERROR: Definition file not found: $DEF_FILE" >&2; exit 1; }
    local BUILDER=""
    if command -v apptainer >/dev/null 2>&1; then BUILDER="apptainer"
    elif command -v singularity >/dev/null 2>&1; then BUILDER="singularity"
    else echo "ERROR: Neither 'apptainer' nor 'singularity' found in PATH." >&2; exit 1; fi
    mkdir -p "$(dirname "$OUT_SIF")"
    echo "Building Apptainer image"
    echo "  Definition file : $DEF_FILE"
    echo "  Output image    : $OUT_SIF"
    echo "  Builder         : $BUILDER   (run from the repository root: %files uses relative paths)"
    echo
    cd "$SCRIPT_DIR"
    if ! "$BUILDER" build "$OUT_SIF" "$DEF_FILE"; then
      echo "Build failed without privileges, retrying with --fakeroot..."
      "$BUILDER" build --fakeroot "$OUT_SIF" "$DEF_FILE"
    fi
    echo; echo "Image successfully built: $OUT_SIF"; echo
    export REALM_SIF=$OUT_SIF
    add_to_bashrc "REALM_SIF" "$OUT_SIF"
}

# --- assets ---------------------------------------------------------------------------------------

fetch_assets() {
    local ASSET_ROOT="$DATA_PATH/realm_assets"
    mkdir -p "$ASSET_ROOT" "$DATA_PATH/isaac-sim/kit/cache" "$DATA_PATH/isaac-sim/kit/data" \
             "$DATA_PATH/isaac-sim/kit/logs"
    echo "Fetching the SimReady packages the catalogue references into $ASSET_ROOT ..."
    command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found; install uv, then: uv sync --locked" >&2; exit 1; }
    cd "$SCRIPT_DIR"
    REALM_ASSET_ROOT="$ASSET_ROOT" uv run python -m realm.assets.fetch --catalog
    # The object list's other sources (Hugging Face meshes the plans draw), the V-BG rooms and the default HDRIs,
    # into the registry root beside the catalogue (realm.common.paths.realm_asset_dir: $REALM_ASSET_ROOT/realm), after
    # staging the checkout's shipped half of it (committed sources, the room dependency manifest).
    echo "Fetching the object list's other sources, the rooms and the HDRIs into $ASSET_ROOT/realm ..."
    mkdir -p "$ASSET_ROOT/realm/assets"
    cp -R -n "$SCRIPT_DIR/custom_assets/realm/." "$ASSET_ROOT/realm/"
    REALM_ASSET_ROOT="$ASSET_ROOT" REALM_ASSET_DIR="$ASSET_ROOT/realm" \
      uv run python -m realm.assets.registry_fetch
    # The twins' panoramas, room proxies and furniture are built from sources pinned by SHA-256; usd-core 26.11 writes
    # the bytes realm/config/twins/derived_assets.json records, and a DROID run refuses assets that differ.
    echo "Building the DROID twins into $ASSET_ROOT ..."
    REALM_ASSET_ROOT="$ASSET_ROOT" uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare
    export REALM_DATA_PATH="$DATA_PATH"
    add_to_bashrc "REALM_DATA_PATH" "$DATA_PATH"
    echo "Assets ready under $ASSET_ROOT (bound to /data/realm_assets by the launchers)."
}

# --- main -----------------------------------------------------------------------------------------

case "$CONTAINER_TYPE" in
  docker) build_docker_image ;;
  apptainer) build_apptainer_image ;;
esac
[ "$FETCH_ASSETS" = true ] && fetch_assets

echo "Setup complete."
