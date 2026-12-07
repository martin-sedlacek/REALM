#!/bin/bash
#SBATCH --job-name realm-eval
#SBATCH --partition=qgpu_free
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --ntasks-per-node=1
#SBATCH --account=OPEN-34-32
#SBATCH --time 00-04:00:00
#
# Karolina variant of scripts/cluster_evals/run_single_eval.sh: same flags, same container entry
# (scripts/run_apptainer.sh), only the site paths differ. Submit from the repository root; needs
# REALM_SIF and REALM_DATA_PATH. Unknown arguments are skipped.

REALM_ROOT=$(pwd)
source "$REALM_ROOT/scripts/clara/lib/eval.sh"
source "$REALM_ROOT/scripts/clara/lib/server.sh"

RUN_ID=$(date +%Y%m%d_%H%M%S)
DEBUG=false
NUM_ENVS=1
SIM_PRESET="physx"   # = realm.sim.presets.DEFAULT_PRESET (pinned by tests/test_cluster_launchers.py)
RENDERING_MODE_FLAG=""
MULTI_VIEW_FLAG=""
RESUME_FLAG=""
TASK_CFG_PATH=""
NO_RENDER_FLAG=""
NO_RECORD_FLAG=""
ROBOT_FLAG=""
CONTROL_FLAG=""
HORIZON=8
BASE_PORT=8000
SEED=1234
HOST="127.0.0.1"

: "${REALM_SIF:?Set REALM_SIF to the REALM Apptainer image}"
: "${REALM_DATA_PATH:?Set REALM_DATA_PATH to the REALM data directory}"

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --task_id)         TASK_ID="$2";         shift 2 ;;
    --perturbation_id) PERTURBATION_ID="$2"; shift 2 ;;
    *) parse_eval_flag "$@" || EVAL_SHIFT=1; shift "$EVAL_SHIFT" ;;
  esac
done

#---------------------------------------------------------------------------------

setup_hf_cache
port=$((BASE_PORT + PERTURBATION_ID + 100 * TASK_ID))

if [ "$DEBUG" = "false" ]; then
  if [ "$MODEL_TYPE" = "openpi" ]; then
    OPENPI_SIF=${OPENPI_SIF:-/scratch/project/open-34-32/sedlam/projects/openpi_realm/uv_cuda128.sif}
    cd "$POLICY_RUN_DIR" || exit
    apptainer exec \
      --writable-tmpfs \
      --nv \
      --bind /scratch \
      --bind "$(pwd)":/app \
      --bind "$CHECKPOINT_PATH":/checkpoint \
      --env XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 \
      --env XDG_CACHE_HOME="$XDG_CACHE_HOME" \
      --env GIT_LFS_SKIP_SMUDGE=1 \
      "$OPENPI_SIF" uv run /app/scripts/serve_policy.py \
        --port="$port" \
        policy:checkpoint \
        --policy.config="$POLICY_CONFIG" \
        --policy.dir=/checkpoint & SERVER_PID=$!
  elif [ "$MODEL_TYPE" = "dreamzero" ]; then
    echo "dreamzero: start the DreamZero server yourself and pass --base_port; see scripts/clara/run_dreamzero_eval.sh" >&2
  fi
  wait_for_policy_server 127.0.0.1 "$port" || true   # this launcher runs the eval regardless
fi

#---------------------------------------------------------------------------------

cd "$REALM_ROOT" || exit
export REALM_TMP_DIR="$REALM_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$REALM_TMP_DIR"
compute_model_name
eval_cell_command "$TASK_ID" "$PERTURBATION_ID" "$RUN_ID"
./scripts/run_apptainer.sh "${EVAL_COMMAND[@]}"

EXIT_CODE=$?
stop_policy_server

# The exit code is NOT a success signal (Kit exits 0 after an unhandled exception). Check the
# report row count: logs/<experiment>/<model>/<run_id>/reports/<task>_<perturbation>.csv.
if [ $EXIT_CODE -eq 0 ]; then
  echo "Job finished (exit 0 -- verify the report row count). Cleaning up..."
  rm -rf "$REALM_TMP_DIR"
else
  echo "Job failed (exit code $EXIT_CODE). Preserving $REALM_TMP_DIR for debugging."
fi
exit $EXIT_CODE
