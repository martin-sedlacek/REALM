#!/bin/bash
# Pull the base SIF and prepare a dependency overlay on a Linux node with internet.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/clara/lib/paths.sh"
SIF=${REALM_SIF_V2:-$REALM_SHARED/isaaclab-3.0.0.sif}
DATA=${REALM_DATA_PATH_V2:-$REALM_SHARED/data}
mkdir -p "$(dirname "$SIF")" "$DATA/pydeps312" "$DATA/build-cache"
if [[ ! -f "$SIF" ]]; then
  apptainer pull "$SIF" docker://nvcr.io/nvidia/isaac-lab:3.0.0
fi
apptainer exec "$SIF" /opt/isaaclab-venv/bin/python -c \
  'import importlib.metadata as m; print("\n".join(d.metadata["Name"] + "==" + d.version for d in m.distributions() if d.metadata["Name"]))' \
  > "$DATA/build-cache/base-constraints.txt"
IN_BASE=(apptainer exec --bind "$ROOT:/app" --bind "$DATA:/realm-data" "$SIF")
"${IN_BASE[@]}" uv pip install --python /opt/isaaclab-venv/bin/python --target /realm-data/pydeps312 \
  --constraint /realm-data/build-cache/base-constraints.txt \
  /app/packages/openpi-client -r /app/.docker/requirements.txt
"${IN_BASE[@]}" uv venv --relocatable --python /opt/isaaclab-venv/bin/python /realm-data/control-venv
"${IN_BASE[@]}" uv pip install --python /realm-data/control-venv/bin/python -r /app/.docker/control-requirements.lock
REALM_SIF="$SIF" REALM_DATA_PATH="$DATA" "$ROOT/scripts/run_apptainer.sh" python -c \
  'import casadi, openpi_client, moviepy, pyarrow, realm_policy_clients.unifolm; import realm.robots.manipulators; print("PASSED -- rootless dependencies import")'
printf 'export REALM_SIF_V2=%q\nexport REALM_DATA_PATH_V2=%q\n' "$SIF" "$DATA"
