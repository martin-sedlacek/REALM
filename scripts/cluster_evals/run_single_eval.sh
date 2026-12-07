#!/bin/bash
#SBATCH --job-name realm-eval
#SBATCH --gpus 1
#SBATCH --mem 120G
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-gpu 64
#SBATCH --time 00-04:30:00
#
# One (task, perturbation) evaluation as a Slurm job: start the policy server when one is needed,
# wait for its port, run examples/02_evaluate.py (or 04_vector_evaluate.py with --num_envs > 1)
# inside the REALM container through scripts/run_apptainer.sh, then `realm check-run`.
# Scheduler-neutral: pass the partition / account from sbatch. Submit from the repository root.
#
# Needs REALM_SIF and REALM_DATA_PATH (see scripts/run_apptainer.sh); OPENPI_SIF for openpi.

set -e
REALM_ROOT=$(pwd)
source "$REALM_ROOT/scripts/slurm_job_cleanup.sh"
source "$REALM_ROOT/scripts/clara/lib/eval.sh"
source "$REALM_ROOT/scripts/clara/lib/server.sh"
source "$REALM_ROOT/scripts/clara/lib/apptainer.sh"
cleanup_server() {
  stop_policy_server
  realm_job_cleanup   # node /tmp: this job's Kit cache and overlays
}
trap cleanup_server EXIT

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
PERF_ARGS=()
BATCHED=false
EXTRA_APPTAINER_ARGS=${REALM_APPTAINER_ARGS:-}

: "${REALM_SIF:?Set REALM_SIF to the REALM Apptainer image}"
: "${REALM_DATA_PATH:?Set REALM_DATA_PATH to the REALM data directory}"

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --task_id)         TASK_ID="$2";         shift 2 ;;
    --perturbation_id) PERTURBATION_ID="$2"; shift 2 ;;
    *) parse_eval_flag "$@" || { echo "Unknown argument: $1" >&2; exit 2; }; shift "$EVAL_SHIFT" ;;
  esac
done

#---------------------------------------------------------------------------------

setup_hf_cache
port=$((BASE_PORT + PERTURBATION_ID + 100 * TASK_ID))

if [ "$DEBUG" = "false" ]; then
  if [ "$MODEL_TYPE" = "openpi" ]; then
    : "${OPENPI_SIF:?Set OPENPI_SIF to the OpenPI Apptainer image}"
    POLICY_SERVER=(/app/scripts/serve_policy.py --port="$port" policy:checkpoint
                   --policy.config="$POLICY_CONFIG" --policy.dir=/checkpoint)
    if [ "$BATCHED" = true ]; then
      POLICY_SERVER=(/realm/packages/openpi-batch-server/src/openpi_batch_server/serve_batched.py --port "$port"
                     --config "$POLICY_CONFIG" --dir /checkpoint --batch "$NUM_ENVS")
    fi
    cd "$POLICY_RUN_DIR" || exit
    apptainer exec \
      --writable-tmpfs \
      --nv \
      --bind "$(pwd)":/app \
      --bind "$REALM_ROOT":/realm:ro \
      --bind "$CHECKPOINT_PATH":/checkpoint \
      --env XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 \
      --env XDG_CACHE_HOME="$XDG_CACHE_HOME" \
      --env GIT_LFS_SKIP_SMUDGE=1 \
      "$OPENPI_SIF" uv run "${POLICY_SERVER[@]}" & SERVER_PID=$!
  elif [ "$MODEL_TYPE" = "dreamzero" ]; then
    echo "dreamzero: start the DreamZero server yourself and pass --base_port; see scripts/clara/run_dreamzero_eval.sh" >&2
  fi
  wait_for_policy_server 127.0.0.1 "$port" || exit 1
fi

#---------------------------------------------------------------------------------

cd "$REALM_ROOT" || exit
export REALM_TMP_DIR="$REALM_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$REALM_TMP_DIR"
compute_model_name
# Parallel cells must never append to the same task parquet: each writes into RUN_ID/t<i>_p<j>.
run_eval_cell "$TASK_ID" "$PERTURBATION_ID"
echo "Job finished with complete artifacts; scratch: $REALM_TMP_DIR"
