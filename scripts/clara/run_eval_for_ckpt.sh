#!/bin/bash
# Submit one run_eval_sequential.sh job per (task, perturbation) pair for a checkpoint.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib/common.sh"
set -e

unset EXPERIMENT_NAME T_RAW P_RAW TASK_IDS PERT_IDS
mkdir -p "$REALM_ROOT/tmp"

#--- Argument parsing ----------------------------------------------------------

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --host)            HOST="$2";   shift 2 ;;
    --run-id)          RUN_ID="$2"; shift 2 ;;
    *) parse_sweep_flag "$@" || parse_eval_flag "$@" || { echo "Unknown argument: $1" >&2; exit 2; }
       shift "$EVAL_SHIFT" ;;
  esac
done

default_sweep_ids
[ -z "$EXPERIMENT_NAME" ] && \
  EXPERIMENT_NAME="t${T_RAW//,/_}_p${P_RAW//,/_}_s${MAX_STEPS}_h${HORIZON}_r${REPEATS}"

write_sweep_metadata

#--- Setup ---------------------------------------------------------------------

extract_task_pert_names
compute_model_name
job_flags

#--- Submit sbatch jobs --------------------------------------------------------

for i in "${TASK_IDS[@]}"; do
  for j in "${PERT_IDS[@]}"; do
    cell_supported "$i" "$j" || continue
    sbatch --job-name="realm-${EXPERIMENT_NAME}-t${i}-p${j}" "$SCRIPT_DIR/run_eval_sequential.sh" \
      --task_ids "$i" --perturbation_ids "$j" --base_port "$((BASE_PORT + 100 * i + j))" \
      --host "$HOST" "${JOB_FLAGS[@]}"
  done
done
