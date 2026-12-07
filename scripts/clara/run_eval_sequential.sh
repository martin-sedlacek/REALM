#!/bin/bash
#SBATCH --job-name realm-eval-sequential
#SBATCH --partition l40s
#SBATCH --gpus 1
#SBATCH --mem 120G
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-gpu 32
#SBATCH --time 01-00:00:00
#
# One policy server, then every (task, perturbation) pair in sequence inside the REALM container.
#   sbatch scripts/clara/run_eval_sequential.sh --task_ids 0-9 --perturbation_ids 0,13 \
#       --model_type openpi --policy_run_dir ... --policy_config ... --checkpoint_path ... \
#       --repeats 25 --max_steps 800 [--num_envs 4] [--sim_preset physx|newton]

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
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
    --host) HOST="$2"; shift 2 ;;
    *) parse_sweep_flag "$@" || parse_eval_flag "$@" || { echo "Unknown argument: $1" >&2; exit 2; }
       shift "$EVAL_SHIFT" ;;
  esac
done

default_sweep_ids
[ -z "$EXPERIMENT_NAME" ] && \
  EXPERIMENT_NAME="t${T_RAW//,/_}_p${P_RAW//,/_}_s${MAX_STEPS}_h${HORIZON}_r${REPEATS}"

#--- Setup ---------------------------------------------------------------------

extract_task_pert_names
setup_hf_cache
compute_model_name

port=$BASE_PORT
if [ "$DEBUG" = "false" ]; then start_policy_server || exit 1; fi

cd "$REALM_ROOT" || exit
setup_job_dirs

#--- Evaluation loop -----------------------------------------------------------

for i in "${TASK_IDS[@]}"; do
  for j in "${PERT_IDS[@]}"; do
    cell_supported "$i" "$j" || continue
    echo "Starting evaluation for Task $i, Perturbation $j..."
    run_eval_cell "$i" "$j" || exit $?
  done
done

echo "Sequential evaluation finished with complete artifacts"
