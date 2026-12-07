#!/bin/bash
#SBATCH --job-name realm-dreamzero
#SBATCH --partition l40s
#SBATCH --gpus 1
#SBATCH --mem 40G
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-gpu 32
#SBATCH --time 01-00:00:00
#
# DreamZero evaluation on CLARA in one job: submits the DreamZero inference server as its own
# 2x H200 job, waits until it listens, reads the server node's IP from its log, runs every
# (task, perturbation) pair in sequence against it and cancels the server on exit.
#
#   sbatch scripts/clara/run_dreamzero_eval.sh \
#       --task_ids 0 --perturbation_ids 0,2,13,15 \
#       --experiment_name my_exp --repeats 10
#   sbatch scripts/clara/run_dreamzero_eval.sh \
#       --task_ids 4 --perturbation_ids 0 \
#       --dz_checkpoint checkpoints/dreamzero_droid_3epoch_h200 \
#       --base_port 12345
#
# DreamZero defaults:
#   --model_type dreamzero  (forced)
#   --multi-view            (forced: DreamZero requires the second camera)
#   --rendering_mode pt     (default, overridable; path tracing on the preset's renderer)
#   --horizon 24            (default, overridable)
#   --sim_preset physx      (default, overridable; newton for Newton + OVRTX)

#--- Source helpers -------------------------------------------------------------

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR/scripts/clara"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
source "$SCRIPT_DIR/lib/common.sh"
source "$SCRIPT_DIR/lib/apptainer.sh"

#--- DreamZero defaults (override common.sh defaults where needed) -------------

RENDERING_MODE_FLAG="--rendering_mode pt"
HORIZON=24

DZ_CHECKPOINT="checkpoints/DreamZero-DROID"
DZ_CONDA_ENV="dreamzero"
DZ_TIME="30:00:00"
DZ_DREAMZERO_DIR=""    # auto-detected below
DZ_SERVER_TIMEOUT=900  # seconds to wait for the server to load
DZ_POLL_SECONDS=10

#--- Argument parsing (unknown arguments are skipped) ---------------------------

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --dz_checkpoint)     DZ_CHECKPOINT="$2";     shift 2 ;;
    --dz_conda_env)      DZ_CONDA_ENV="$2";      shift 2 ;;
    --dz_time)           DZ_TIME="$2";           shift 2 ;;
    --dz_dir)            DZ_DREAMZERO_DIR="$2";  shift 2 ;;
    --dz_server_timeout) DZ_SERVER_TIMEOUT="$2"; shift 2 ;;
    *) parse_sweep_flag "$@" || parse_eval_flag "$@" || EVAL_SHIFT=1
       shift "$EVAL_SHIFT" ;;
  esac
done
# Forced whatever the command line says; the DreamZero eval runs without --perf.
MODEL_TYPE="dreamzero"
MULTI_VIEW_FLAG="--multi-view"
DEBUG=false
PERF_ARGS=()

default_sweep_ids
[ -z "$EXPERIMENT_NAME" ] && \
  EXPERIMENT_NAME="dz_t${T_RAW//,/_}_p${P_RAW//,/_}_s${MAX_STEPS}_h${HORIZON}_r${REPEATS}"

#--- Auto-detect dreamzero repo if not set -------------------------------------

if [[ -z "$DZ_DREAMZERO_DIR" ]]; then
  for candidate in \
      "$REALM_ROOT/../dreamzero" \
      "$HOME/projects/dreamzero" \
      "/mnt/home_lustre/$USER/projects/dreamzero"; do
    if [[ -d "$candidate" ]]; then
      DZ_DREAMZERO_DIR="$(cd "$candidate" && pwd)"
      break
    fi
  done
fi
if [[ -z "$DZ_DREAMZERO_DIR" || ! -d "$DZ_DREAMZERO_DIR" ]]; then
  echo "ERROR: dreamzero repo not found. Pass --dz_dir /path/to/dreamzero" >&2
  exit 1
fi

#--- Logging helpers -----------------------------------------------------------

DZ_LOG_DIR="$REALM_ROOT/tmp/dreamzero_logs"
mkdir -p "$DZ_LOG_DIR"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

log() {
  echo "[$(ts)] [dreamzero-eval] $*"
}

log_section() {
  echo ""
  echo "========================================================================"
  echo " $(ts) | $*"
  echo "========================================================================"
  echo ""
}

# The last <lines> lines of the server log, as log lines.
log_server_tail() {
  log "Server log tail:"
  tail -"$1" "$DZ_SERVER_LOG" 2>/dev/null | while IFS= read -r line; do log "  | $line"; done
}

#--- Setup ---------------------------------------------------------------------

extract_task_pert_names
setup_hf_cache
compute_model_name
port=$BASE_PORT

cd "$REALM_ROOT" || exit
setup_job_dirs

#===============================================================================
# PHASE 1: Launch the DreamZero inference server on 2x H200
#===============================================================================

log_section "PHASE 1: Launching DreamZero server"

DZ_SERVER_LOG="$DZ_LOG_DIR/server_eval${SLURM_JOB_ID}.log"
DZ_SERVER_JOB_ID=""

log "Configuration:"
log "  checkpoint    : $DZ_CHECKPOINT"
log "  conda env     : $DZ_CONDA_ENV"
log "  dreamzero dir : $DZ_DREAMZERO_DIR"
log "  port          : $port"
log "  server time   : $DZ_TIME"
log "  server log    : $DZ_SERVER_LOG"
log "  load timeout  : ${DZ_SERVER_TIMEOUT}s"

cleanup_server() {
  local exit_code=$?
  if [[ -n "$DZ_SERVER_JOB_ID" ]]; then
    log "Cleaning up DreamZero server (job $DZ_SERVER_JOB_ID)..."
    scancel "$DZ_SERVER_JOB_ID" 2>/dev/null && \
      log "Server job $DZ_SERVER_JOB_ID cancelled." || \
      log "Server job $DZ_SERVER_JOB_ID already finished."
  fi
  cleanup_job_dirs $exit_code "DreamZero evaluation"
}
trap cleanup_server EXIT

# An independent sbatch job, not srun: Slurm does not permit nested step allocations across
# different gres specs (this job is on l40s, the server needs 2x h200).
log "Requesting 2x H200 allocation for DreamZero server..."

DZ_SERVER_SUBMIT_SCRIPT="$DZ_LOG_DIR/server_eval${SLURM_JOB_ID}.sbatch"
cat > "$DZ_SERVER_SUBMIT_SCRIPT" <<EOF
#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=32
#SBATCH --mem-per-gpu=250G
#SBATCH --gpu-bind=closest
#SBATCH --time=$DZ_TIME
#SBATCH --job-name=dz-srv-${SLURM_JOB_ID}
#SBATCH --output=$DZ_SERVER_LOG

bash "$REALM_ROOT/scripts/run_dreamzero_server.sh" \\
    --port "$port" \\
    --checkpoint "$DZ_CHECKPOINT" \\
    --dreamzero-dir "$DZ_DREAMZERO_DIR" \\
    --conda-env "$DZ_CONDA_ENV"
EOF

DZ_SERVER_JOB_ID=$(sbatch --parsable "$DZ_SERVER_SUBMIT_SCRIPT")

if [[ -z "$DZ_SERVER_JOB_ID" ]]; then
  log "ERROR: failed to submit DZ server sbatch."
  exit 1
fi

log "Server SLURM job ID: $DZ_SERVER_JOB_ID"

#===============================================================================
# PHASE 2: Wait for server to be ready
#===============================================================================

log_section "PHASE 2: Waiting for DreamZero server to load"

elapsed=0
last_status=""

while [[ $elapsed -lt $DZ_SERVER_TIMEOUT ]]; do
  if ! squeue -j "$DZ_SERVER_JOB_ID" -h -o "%i" 2>/dev/null | grep -qx "$DZ_SERVER_JOB_ID"; then
    sstate=$(sacct -j "$DZ_SERVER_JOB_ID" -n -o State --parsable2 2>/dev/null | head -n1 | awk '{print $1}')
    log "ERROR: DZ server SLURM job $DZ_SERVER_JOB_ID is no longer queued/running (state=$sstate)."
    log_server_tail 20
    exit 1
  fi

  if [[ -f "$DZ_SERVER_LOG" ]]; then
    if grep -q "server listening" "$DZ_SERVER_LOG" 2>/dev/null; then
      log "Server is listening! Loading complete."
      break
    fi

    new_status=""
    if grep -q "Loading shard" "$DZ_SERVER_LOG" 2>/dev/null; then
      loaded=$(grep -c "Loading shard" "$DZ_SERVER_LOG" 2>/dev/null)
      new_status="loading_shards ($loaded shards loaded)"
    elif grep -q "loading model" "$DZ_SERVER_LOG" 2>/dev/null; then
      new_status="building_model"
    elif grep -q "Worker loop started" "$DZ_SERVER_LOG" 2>/dev/null; then
      new_status="worker_ready"
    elif grep -q "Loading model" "$DZ_SERVER_LOG" 2>/dev/null; then
      new_status="starting_load"
    elif grep -q "CLIENT ENDPOINT" "$DZ_SERVER_LOG" 2>/dev/null; then
      new_status="node_allocated"
    fi

    if [[ -n "$new_status" && "$new_status" != "$last_status" ]]; then
      log "Server status: $new_status"
      last_status="$new_status"
    fi
  else
    if [[ $((elapsed % 30)) -eq 0 ]]; then
      log "Waiting for server log to appear (SLURM allocation pending)... (${elapsed}s)"
    fi
  fi

  sleep "$DZ_POLL_SECONDS"
  elapsed=$((elapsed + DZ_POLL_SECONDS))
done

if ! grep -q "server listening" "$DZ_SERVER_LOG" 2>/dev/null; then
  log "ERROR: Server did not become ready within ${DZ_SERVER_TIMEOUT}s."
  log_server_tail 30
  exit 1
fi

HOST=$(grep "node ip" "$DZ_SERVER_LOG" | awk '{print $NF}' | head -n1)
if [[ -z "$HOST" ]]; then
  log "ERROR: Could not extract server IP from log."
  exit 1
fi

log_section "PHASE 2 COMPLETE — Server ready"
log "  Server endpoint : ${HOST}:${port}"
log "  Server job ID   : ${DZ_SERVER_JOB_ID}"
log "  Server log      : ${DZ_SERVER_LOG}"

#===============================================================================
# PHASE 3: Run the sequential evaluation loop
#===============================================================================

log_section "PHASE 3: Running evaluation"
log "  tasks           : ${TASK_IDS[*]}"
log "  perturbations   : ${PERT_IDS[*]}"
log "  repeats         : $REPEATS"
log "  max_steps       : $MAX_STEPS"
log "  horizon         : $HORIZON"
log "  sim_preset      : $SIM_PRESET"
log "  rendering_mode  : ${RENDERING_MODE_FLAG#--rendering_mode }"
log "  num_envs        : $NUM_ENVS"
log "  experiment_name : $EXPERIMENT_NAME"
log "  run_id          : $RUN_ID"
log "  model_name      : $MODEL_NAME"
log "  host            : $HOST"
log "  port            : $port"
log "  log_dir         : ${REALM_LOG_DIR:-logs}/$EXPERIMENT_NAME/$MODEL_NAME/$RUN_ID"
log ""

for i in "${TASK_IDS[@]}"; do
  for j in "${PERT_IDS[@]}"; do
    TASK_NAME=${ALL_TASKS[$i]}
    PERT_NAME=${ALL_PERTS[$j]}

    if [ "$RESUME" = "true" ]; then
      COUNT=$(report_rows "$TASK_NAME" "$PERT_NAME")
      if [ "$COUNT" -ge "$REPEATS" ]; then
        log "Skipping Task $i ($TASK_NAME) Pert $j ($PERT_NAME): $COUNT/$REPEATS report rows."
        continue
      fi
    fi

    log "Starting Task $i ($TASK_NAME), Perturbation $j ($PERT_NAME)..."

    if ! squeue -j "$DZ_SERVER_JOB_ID" -h -o "%T" 2>/dev/null | grep -qx "RUNNING"; then
      log "ERROR: DreamZero server SLURM job $DZ_SERVER_JOB_ID is no longer RUNNING!"
      log_server_tail 20
      exit 1
    fi

    eval_cell_command "$i" "$j" "$RUN_ID"
    apptainer_exec "${EVAL_COMMAND[@]}"
    EVAL_EXIT=$?
    if [ $EVAL_EXIT -ne 0 ]; then
      log "WARNING: Eval returned exit code $EVAL_EXIT for Task $i Pert $j"
    else
      log "Completed Task $i ($TASK_NAME), Perturbation $j ($PERT_NAME)"
    fi
  done
done

# Per-cell failures are logged above; the loop itself always completes (the EXIT trap cleans up).
log_section "PHASE 3 COMPLETE — Evaluation finished (exit code 0)"
log "Results: ${REALM_LOG_DIR:-logs}/$EXPERIMENT_NAME/$MODEL_NAME/$RUN_ID/"
exit 0
