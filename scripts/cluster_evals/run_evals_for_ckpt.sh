#!/bin/bash
# Submit one scripts/cluster_evals/run_single_eval.sh job per supported (task, perturbation) pair;
# run from the repository root.

source "$(dirname "${BASH_SOURCE[0]}")/../clara/lib/eval.sh"

unset EXPERIMENT_NAME T_RAW P_RAW TASK_IDS PERT_IDS
set -e

#---------------------------------------------------------------------------------

BASE_PORT=8000
MAX_STEPS=800
REPEATS=25
RUN_ID=$(date +%Y%m%d_%H%M%S)
DEBUG=false
MULTI_VIEW_FLAG=""
RESUME_FLAG=""
ROBOT_FLAG=""
CONTROL_FLAG=""
RENDERING_MODE_FLAG=""
SIM_PRESET="physx"   # = realm.sim.presets.DEFAULT_PRESET (pinned by tests/test_cluster_launchers.py)
NUM_ENVS=1
HORIZON=8
SEED=1234
NO_RECORD_FLAG=""
PERF_ARGS=()

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --run-id) RUN_ID="$2"; shift 2 ;;
    *) parse_sweep_flag "$@" || parse_eval_flag "$@" || { echo "Unknown argument: $1" >&2; exit 2; }
       shift "$EVAL_SHIFT" ;;
  esac
done

default_sweep_ids
if [ -z "$EXPERIMENT_NAME" ]; then
  EXPERIMENT_NAME="t${T_RAW//,/_}_p${P_RAW//,/_}_s${MAX_STEPS}_r${REPEATS}"
fi

write_sweep_metadata "logs/$EXPERIMENT_NAME"
extract_task_pert_names
job_flags

#---------------------------------------------------------------------------------

for i in "${TASK_IDS[@]}"; do
  for j in "${PERT_IDS[@]}"; do
    cell_supported "$i" "$j" || continue
    sbatch scripts/cluster_evals/run_single_eval.sh --task_id "$i" --perturbation_id "$j" \
      --base_port "$BASE_PORT" "${JOB_FLAGS[@]}"
  done
done
