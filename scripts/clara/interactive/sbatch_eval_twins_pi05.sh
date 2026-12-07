#!/bin/bash
# pi0.5 on the REALM10 twins (realm/config/tasks/REALM_DROID10_TWIN): one job, its OWN policy
# server, then every listed twin task in turn as a 16-env vectorized eval, each gated by
# check_run.py. Submit it FROM A FROZEN WORKTREE: the checkout this script sits in is the code that
# runs, and it refuses a dirty tree, so an edit during the queue wait cannot leak into the run.
#
#   git worktree add --detach ../REALM_v2_wt_$(git rev-parse --short HEAD) HEAD
#   cd ../REALM_v2_wt_<commit>
#   sbatch scripts/clara/interactive/sbatch_eval_twins_pi05.sh                        # every built twin
#   TASKS="pick_spoon rotate_mug" EXPERIMENT=twin_spoon sbatch scripts/clara/interactive/sbatch_eval_twins_pi05.sh
#   DRY_RUN=1 bash scripts/clara/interactive/sbatch_eval_twins_pi05.sh                # print, launch nothing
#
# Defaults: 16 envs x 16 repeats, horizon 8 (pi0.5's chunk), the default engine (--sim_preset physx:
# PhysX + Kit RTX, render on demand), --perf profile (performance.json). The pi0.5 twin numbers in
# wiki/REALM10-Twins.md were measured with SIM_PRESET=newton (OVRTX); pi0.5 at 16 envs on PhysX is
# not measured yet (PhysX needs about twice the GPU memory: lower NUM_ENVS if the renderer runs out).
# TASKS defaults to every task directory under REALM_DROID10_TWIN. Each twin's own Poly Haven room
# comes from its task config.
#
# PORT is 8000 + job id % 1000: two jobs Slurm puts on one node must not share a port. With a fixed
# 8000 the second server dies on "address already in use" and its eval silently talks to the other
# job's server until that job ends.
#
#SBATCH --job-name realm-verify
#SBATCH --partition l40s
#SBATCH --gres=gpu:L40S:1
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 96G
#SBATCH --time 04:00:00
#SBATCH --output=/mnt/home_lustre/sedlam56/projects/REALM_v2_shared/logs/twin_pi05_%j.log

set -uo pipefail

# Locate lib/paths.sh as sbatch_eval_pi05.sh does: under sbatch BASH_SOURCE is Slurm's spool copy.
_lib=$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" 2>/dev/null && pwd)
if [ ! -f "${_lib:-/nonexistent}/paths.sh" ]; then
  _cmd=$(scontrol show job "${SLURM_JOB_ID:-}" 2>/dev/null | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)
  _lib=$(cd "$(dirname "${_cmd:-/nonexistent}")/../lib" 2>/dev/null && pwd)
fi
[ -f "${_lib:-/nonexistent}/paths.sh" ] || _lib=${SLURM_SUBMIT_DIR:-$PWD}/scripts/clara/lib
[ -f "$_lib/paths.sh" ] || { echo "ERROR: cannot locate scripts/clara/lib/paths.sh" >&2; exit 1; }
source "$_lib/paths.sh"
[ "${REALM_PATHS_SH:-}" = 1 ] || { echo "ERROR: could not source $_lib/paths.sh" >&2; exit 1; }

OPENPI_ROOT=${OPENPI_ROOT:-/mnt/home_lustre/sedlam56/projects/openpi}
CKPT=${CKPT:-/home/sedlam56/.cache/openpi/openpi-assets/checkpoints/pi05_droid_jointpos}
POLICY_CONFIG=${POLICY_CONFIG:-pi05_full_droid_finetune}
MODEL_NAME=${MODEL_NAME:-pi05_droid_jointpos}

TWIN_DIR="$REALM_ROOT/realm/config/tasks/REALM_DROID10_TWIN"
TASKS=${TASKS:-$(cd "$TWIN_DIR" 2>/dev/null && ls -d */ | tr -d / | tr '\n' ' ')}
NUM_ENVS=${NUM_ENVS:-16}
REPEATS=${REPEATS:-16}
MAX_STEPS=${MAX_STEPS:-500}
HORIZON=${HORIZON:-8}
SIM_PRESET=${SIM_PRESET:-physx}   # = realm.sim.presets.DEFAULT_PRESET (pinned by tests/test_cluster_launchers.py)
PERF=${PERF:-profile}
SEED=${SEED:-1234}
TASK_TIMEOUT=${TASK_TIMEOUT:-5400}       # seconds per task; a hung render must not eat the allocation
EXPERIMENT=${EXPERIMENT:-twin_pi05}
JOB=${SLURM_JOB_ID:-local}
PORT=${PORT:-$((8000 + (${SLURM_JOB_ID:-0} % 1000)))}
SERVER_WAIT=${SERVER_WAIT:-300}
DRY_RUN=${DRY_RUN:-0}

COMMIT=$(git -C "$REALM_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
for t in $TASKS; do
  [ -f "$TWIN_DIR/$t/default.yaml" ] || { echo "ERROR: no twin task $t ($TWIN_DIR/$t/default.yaml)" >&2; exit 1; }
done
[ -n "$TASKS" ] || { echo "ERROR: no twin tasks under $TWIN_DIR" >&2; exit 1; }
if [ "$DRY_RUN" != 1 ]; then
  [ -z "$(git -C "$REALM_ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ] || [ "${ALLOW_DIRTY:-0}" = 1 ] \
    || { echo "ERROR: $REALM_ROOT has uncommitted changes; submit from a frozen worktree (or ALLOW_DIRTY=1)" >&2; exit 1; }
  [ -f "$REALM_SIF" ]                    || { echo "ERROR: no SIF at $REALM_SIF" >&2; exit 1; }
  [ -d "$REALM_DATA_PATH/realm_assets" ] || { echo "ERROR: no assets under $REALM_DATA_PATH/realm_assets" >&2; exit 1; }
  [ -d "$CKPT/params" ]                  || { echo "ERROR: no params/ under $CKPT" >&2; exit 1; }
  [ -f "$OPENPI_ROOT/scripts/serve_policy.py" ] || { echo "ERROR: no serve_policy.py under $OPENPI_ROOT" >&2; exit 1; }
fi

export REALM_TMP_DIR="$REALM_ROOT/tmp/$JOB"
RESULTS_ROOT="$REALM_LOG_DIR/$EXPERIMENT/$MODEL_NAME"
LOGS="$REALM_LOG_DIR/$EXPERIMENT/job_$JOB"

echo "=================================================================="
echo " pi0.5 twins  tasks=[$TASKS]"
echo " num_envs=$NUM_ENVS repeats=$REPEATS max_steps=$MAX_STEPS horizon=$HORIZON preset=$SIM_PRESET perf=$PERF"
echo " root=$REALM_ROOT commit=$COMMIT  port=$PORT  node=$(hostname)  results=$RESULTS_ROOT/<task>"
echo "=================================================================="

eval_cmd() {   # the container command for one twin task
  printf '%q ' ./scripts/run_apptainer.sh python -u /app/examples/04_vector_evaluate.py --viz none \
    --task_cfg_path "REALM_DROID10_TWIN/$1/default.yaml" --model_type openpi --model_name "$MODEL_NAME" \
    --port "$PORT" --host 127.0.0.1 --num_envs "$NUM_ENVS" --repeats "$REPEATS" --max_steps "$MAX_STEPS" \
    --horizon "$HORIZON" --sim_preset "$SIM_PRESET" --perf "$PERF" --seed "$SEED" \
    --experiment_name "$EXPERIMENT" --run_id "$1" --log_dir /logs
}

if [ "$DRY_RUN" = 1 ]; then
  for t in $TASKS; do echo "[dry-run] timeout $TASK_TIMEOUT $(eval_cmd "$t")"; done
  exit 0
fi

mkdir -p "$REALM_TMP_DIR" "$LOGS"

#--- own policy server ----------------------------------------------------------------------------
SERVER_LOG="$LOGS/server.log"
(
  cd "$OPENPI_ROOT" || exit 1
  export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 HF_HUB_OFFLINE=1
  exec uv run scripts/serve_policy.py --port="$PORT" policy:checkpoint \
      --policy.config="$POLICY_CONFIG" --policy.dir="$CKPT"
) >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT
for i in $(seq 1 "$SERVER_WAIT"); do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[twins] server died:" >&2; tail -30 "$SERVER_LOG" >&2; exit 1; }
  (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && { echo "[twins] server up after ${i}s on $PORT"; break; }
  [ "$i" = "$SERVER_WAIT" ] && { echo "[twins] FATAL: no server on $PORT after ${SERVER_WAIT}s" >&2; tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 1
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader

#--- one gated eval per twin ----------------------------------------------------------------------
cd "$REALM_ROOT" || exit 1
FAILED=()
for t in $TASKS; do
  EVAL_LOG="$LOGS/eval_$t.log"
  START_EPOCH=$(date +%s)
  echo "$(date -u +%FT%TZ) START $t"
  ( while sleep 30; do nvidia-smi --query-gpu=memory.used --format=csv,noheader; done ) > "$LOGS/gpu_mem_$t.log" 2>&1 &
  MON=$!
  eval "timeout --signal=TERM --kill-after=60s $TASK_TIMEOUT $(eval_cmd "$t")" > "$EVAL_LOG" 2>&1
  EXIT=$?
  kill $MON 2>/dev/null
  printf '### EXIT_CODE=%s\n' "$EXIT" >> "$EVAL_LOG"
  # Exit codes prove nothing under Kit (sbatch_eval_pi05.sh); the artifacts and the log decide.
  if python3 "$REALM_ROOT/scripts/clara/interactive/check_run.py" "$RESULTS_ROOT/$t" "$EVAL_LOG" \
       --repeats "$REPEATS" --newer-than "$START_EPOCH"; then
    python3 - "$RESULTS_ROOT/$t" "$t" <<'EOF'
import glob, json, sys
for p in glob.glob(f"{sys.argv[1]}/reports/*.summary.json"):
    d = json.load(open(p))
    print(f"[twins] {sys.argv[2]}: {d['successes']}/{d['rollouts']} success, progress {d['task_progression_mean']:.2f}")
EOF
  else
    FAILED+=("$t")
  fi
  echo "$(date -u +%FT%TZ) END $t exit=$EXIT"
done

echo "=================================================================="
echo " commit=$COMMIT  results=$RESULTS_ROOT  logs=$LOGS"
[ ${#FAILED[@]} -eq 0 ] && { echo " ALL TWINS GATED OK"; rm -rf "$REALM_TMP_DIR"; exit 0; }
echo " FAILED GATE: ${FAILED[*]} -- do not report numbers for these; $REALM_TMP_DIR kept" >&2
exit 1
