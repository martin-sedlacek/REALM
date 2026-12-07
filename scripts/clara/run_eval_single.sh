#!/bin/bash
#SBATCH --job-name realm-eval
#SBATCH --partition l40s
#SBATCH --gpus 1
#SBATCH --mem 120G
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-gpu 32
#SBATCH --time 00-04:30:00
#
# One (task, perturbation) pair with its own policy server, inside the REALM container.

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/clara/lib/common.sh" ]]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR/scripts/clara"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
source "$SCRIPT_DIR/lib/common.sh"
source "$SCRIPT_DIR/lib/server.sh"
source "$SCRIPT_DIR/lib/apptainer.sh"
trap stop_policy_server EXIT

#--- Argument parsing ----------------------------------------------------------

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --task_id)         TASK_ID="$2";         shift 2 ;;
    --perturbation_id) PERTURBATION_ID="$2"; shift 2 ;;
    --host)            HOST="$2";            shift 2 ;;
    *) parse_eval_flag "$@" || { echo "Unknown argument: $1" >&2; exit 2; }; shift "$EVAL_SHIFT" ;;
  esac
done

#--- Setup ---------------------------------------------------------------------

setup_hf_cache
port=$((BASE_PORT + PERTURBATION_ID + 100 * TASK_ID))
extract_task_pert_names
cell_supported "$TASK_ID" "$PERTURBATION_ID" || exit 2

if [ "$DEBUG" = "false" ]; then start_policy_server || exit 1; fi

cd "$REALM_ROOT" || exit
setup_job_dirs
compute_model_name

#--- Evaluation ----------------------------------------------------------------

run_eval_cell "$TASK_ID" "$PERTURBATION_ID"
