#!/bin/bash
# Submit one scripts/karolina/run_eval_single.sh job per (task, perturbation) pair; run from the
# repository root. Unknown arguments are skipped.

source "$(dirname "${BASH_SOURCE[0]}")/../clara/lib/eval.sh"

unset EXPERIMENT_NAME T_RAW P_RAW TASK_IDS PERT_IDS
mkdir -p "$REALM_ROOT/tmp"

#---------------------------------------------------------------------------------

BASE_PORT=8000
MAX_STEPS=800
REPEATS=25
RUN_ID=$(date +%Y%m%d_%H%M%S)
DEBUG=false
MULTI_VIEW_FLAG=""
RESUME_FLAG=""
RESUME=false
ROBOT_FLAG=""
CONTROL_FLAG=""
RENDERING_MODE_FLAG=""
SIM_PRESET="physx"   # = realm.sim.presets.DEFAULT_PRESET (pinned by tests/test_cluster_launchers.py)
NUM_ENVS=1
HORIZON=8
SEED=1234
NO_RECORD_FLAG=""

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --run-id) RUN_ID="$2"; shift 2 ;;
    *) parse_sweep_flag "$@" || parse_eval_flag "$@" || EVAL_SHIFT=1
       shift "$EVAL_SHIFT" ;;
  esac
done

default_sweep_ids
if [ -z "$EXPERIMENT_NAME" ]; then
  EXPERIMENT_NAME="t${T_RAW//,/_}_p${P_RAW//,/_}_s${MAX_STEPS}_r${REPEATS}"
fi

# The ID lists as typed ("0-9" stays a range): the viewer's metadata reader expands them.
METADATA_DIR="logs/$EXPERIMENT_NAME"
mkdir -p "$METADATA_DIR"
{
  echo "{"
  echo "  \"max_steps\": $MAX_STEPS,"
  echo "  \"horizon\": $HORIZON,"
  echo "  \"repeats\": $REPEATS,"
  echo "  \"num_envs\": $NUM_ENVS,"
  echo "  \"sim_preset\": \"$SIM_PRESET\","
  echo "  \"seed\": $SEED,"
  echo "  \"task_ids\": [${T_RAW}]",
  echo "  \"perturbation_ids\": [${P_RAW}]"
  echo "}"
} > "$METADATA_DIR/metadata.json"

extract_task_pert_names
job_flags            # before compute_model_name: each job resolves --debug itself
compute_model_name

#---------------------------------------------------------------------------------

for i in "${TASK_IDS[@]}"; do
  for j in "${PERT_IDS[@]}"; do
    if [ "$RESUME" = "true" ]; then
      TASK_NAME=${ALL_TASKS[$i]}
      PERT_NAME=${ALL_PERTS[$j]}
      # A pair is complete when its report carries every requested rollout row.
      REPORT=$(report_csv "$TASK_NAME" "$PERT_NAME")
      COUNT=$(report_rows "$TASK_NAME" "$PERT_NAME")
      if [ "$COUNT" -ge "$REPEATS" ]; then
        echo "Skipping Task $i ($TASK_NAME) Pert $j ($PERT_NAME): $COUNT/$REPEATS rows in $REPORT."
        continue
      fi
    fi
    sbatch scripts/karolina/run_eval_single.sh --task_id "$i" --perturbation_id "$j" \
      --base_port "$BASE_PORT" "${JOB_FLAGS[@]}"
  done
done
