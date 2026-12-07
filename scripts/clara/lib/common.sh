#!/bin/bash
# Paths, defaults and job-directory helpers of the CLARA evaluation launchers.
# Source with: source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

# Do not derive REALM_ROOT from the submission directory or inherit it from a
# shell profile: either may still point at the 1.x checkout.  paths.sh resolves
# this checkout from its own location and deliberately uses only *_V2 overrides.
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=paths.sh
source "$_COMMON_DIR/paths.sh"
[ "${REALM_PATHS_SH:-}" = 1 ] || {
  echo "ERROR: could not source $_COMMON_DIR/paths.sh" >&2
  return 1
}
# shellcheck source=eval.sh
source "$_COMMON_DIR/eval.sh"

RUN_ID=$(date +%Y%m%d_%H%M%S)
DEBUG=false
SIM_PRESET="physx"   # = realm.sim.presets.DEFAULT_PRESET (pinned by tests/test_cluster_launchers.py)
RENDERING_MODE_FLAG=""        # "--rendering_mode rt|pt|r"; empty = the preset's own
MULTI_VIEW_FLAG=""
RESUME_FLAG=""
RESUME=false
TASK_CFG_PATH=""
NO_RENDER_FLAG=""
NO_RECORD_FLAG=""
ROBOT_FLAG=""
CONTROL_FLAG=""
EXTRA_APPTAINER_ARGS=""
BASE_PORT=8000
MAX_STEPS=800
HORIZON=8
REPEATS=25
NUM_ENVS=1
SEED=1234
HOST="127.0.0.1"
PERF_ARGS=()
BATCHED=false

# Per-job scratch bound over the container's /tmp (scripts/run_apptainer.sh reads REALM_TMP_DIR).
setup_job_dirs() {
  export REALM_TMP_DIR="$REALM_ROOT/tmp/${SLURM_JOB_ID:-local}"
  mkdir -p "$REALM_TMP_DIR"
}

# Remove per-job temp dirs on success; preserve them on failure for debugging.
# Usage: cleanup_job_dirs <exit_code> [label]
cleanup_job_dirs() {
  local exit_code=$1
  local label="${2:-Job}"
  if [ "$exit_code" -eq 0 ]; then
    echo "$label finished (exit 0 -- NOT a success signal on its own; check the report rows). Cleaning up..."
    rm -rf "$REALM_TMP_DIR"
  else
    echo "$label failed (exit code $exit_code). Preserving $REALM_TMP_DIR for debugging."
  fi
}
