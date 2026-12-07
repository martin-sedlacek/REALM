#!/bin/bash
# Entrypoint for the REALM container (Docker ENTRYPOINT and Apptainer %runscript).
#
# Puts the Isaac Lab venv's python first on PATH and exports the Isaac Sim Kit variables exactly
# the way ${ISAACLAB_PATH}/isaaclab.sh -p does, then execs the command. Without the Kit variables a
# preset that launches Kit (--sim_preset physx, or --renderer isaacsim_rtx) cannot find the app
# experience files; the kitless presets (newton, smoke) do not need them but are not harmed.
#
# setup_python_env.sh prepends Kit's pip_prebundle directories to PYTHONPATH, which ship older
# torch / typing_extensions copies; the venv's site-packages is put back in front, as isaaclab.sh
# does (isaaclab/__init__.py additionally demotes those paths at import time).
set -e

VIRTUAL_ENV="${VIRTUAL_ENV:-/opt/isaaclab-venv}"
ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/isaaclab}"
export VIRTUAL_ENV ISAACLAB_PATH
export PATH="${VIRTUAL_ENV}/bin:${PATH}"

if [ -f "${ISAACLAB_PATH}/_isaac_sim/setup_python_env.sh" ]; then
  export ISAAC_PATH="${ISAACLAB_PATH}/_isaac_sim"
  export CARB_APP_PATH="${ISAAC_PATH}/kit"
  export EXP_PATH="${ISAAC_PATH}/apps"
  export RESOURCE_NAME="${RESOURCE_NAME:-IsaacSim}"
  # shellcheck disable=SC1091
  . "${ISAACLAB_PATH}/_isaac_sim/setup_python_env.sh" >/dev/null 2>&1 || true
  site=$("${VIRTUAL_ENV}/bin/python" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)
  if [ -n "${site}" ]; then
    export PYTHONPATH="${site}:${PYTHONPATH}"
  fi
fi

# REALM itself, ahead of everything, so a repo bound over /app wins over the baked copy; with it its own
# wire clients (packages/realm-policy-clients), from the same checkout, so no image or overlay rebuild is needed.
export PYTHONPATH="${REALM_REPO:-/app}:${REALM_REPO:-/app}/packages/realm-policy-clients/src:${REALM_PYDEPS:+${REALM_PYDEPS}:}${PYTHONPATH}"
export REALM_REPO="${REALM_REPO:-/app}"
export REALM_ASSET_ROOT="${REALM_ASSET_ROOT:-/data/realm_assets}"
if [ -f "${REALM_ASSET_ROOT}/nucleus/manifest.json" ]; then
  export REALM_NUCLEUS_DIR="${REALM_ASSET_ROOT}/nucleus/Isaac"
fi

if [ $# -eq 0 ]; then
  exec /bin/bash
fi
exec "$@"
