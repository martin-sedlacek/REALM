#!/bin/bash
# Self-contained pi0.5 REALM eval: starts its OWN policy server on this node, runs the eval, tears
# the server down. One server per batch of evals, so several of these can run in parallel on
# different nodes without sharing a port or a GPU.
#
#   VEC=4 PERT_ID=0  MAX_STEPS=800 REPEATS=25 RUN_ID=def_vec4  sbatch scripts/clara/interactive/sbatch_eval_pi05.sh
#   VEC=1 PERT_ID=13 MAX_STEPS=800 REPEATS=25 RUN_ID=vbpose_single sbatch scripts/clara/interactive/sbatch_eval_pi05.sh
#   SIM_PRESET=newton VEC=4 sbatch scripts/clara/interactive/sbatch_eval_pi05.sh  # Newton + OVRTX (default: physx, Kit + Isaac RTX)
#
# VEC is --num_envs: rollouts stepped together in one simulator (waves of VEC). Every perturbation
# is sampled at plan time in 2.0, so all of them are safe to vectorize.
#
# WHY THIS SCRIPT DOES NOT TRUST THE EVAL'S EXIT CODE: Kit's SimulationApp.close() hard-exits the
# process with status 0, so an unhandled Python exception still leaves $? at 0. The authoritative
# signal is the ARTIFACTS plus a scan of the run's own log -- see check_run.py and the "eval gate"
# block at the bottom. Exit code is reported but never decides.
#
#SBATCH --job-name realm-pi05-eval
#SBATCH --partition l40s
#SBATCH --gres=gpu:L40S:1
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 32
#SBATCH --mem 120G
#SBATCH --time 04:00:00
#SBATCH --output=/mnt/home_lustre/sedlam56/projects/REALM_v2_shared/logs/pi05_eval_%j.log

set -uo pipefail

# REALM_ROOT / REALM_SIF / REALM_DATA_PATH / REALM_LOG_DIR, all derived from this script's own
# location (scripts/clara/lib/paths.sh). The #SBATCH --output above cannot use any of this --
# Slurm parses those directives before a shell exists -- so it names the shared log tree literally.
#
# Locating paths.sh needs more than ${BASH_SOURCE[0]} here: under sbatch, Slurm runs a COPY of
# this script out of /var/spool/slurmd, so BASH_SOURCE points into the spool dir. `scontrol show
# job` still reports the path sbatch was handed; $SLURM_SUBMIT_DIR is the last resort.
_lib=$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" 2>/dev/null && pwd)
if [ ! -f "${_lib:-/nonexistent}/paths.sh" ]; then
  _cmd=$(scontrol show job "${SLURM_JOB_ID:-}" 2>/dev/null | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)
  _lib=$(cd "$(dirname "${_cmd:-/nonexistent}")/../lib" 2>/dev/null && pwd)
fi
[ -f "${_lib:-/nonexistent}/paths.sh" ] || _lib=${SLURM_SUBMIT_DIR:-$PWD}/scripts/clara/lib
[ -f "$_lib/paths.sh" ] || { echo "ERROR: cannot locate scripts/clara/lib/paths.sh (BASH_SOURCE=${BASH_SOURCE[0]} SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset})" >&2; exit 1; }
source "$_lib/paths.sh"
[ "${REALM_PATHS_SH:-}" = 1 ] || { echo "ERROR: could not source $_lib/paths.sh" >&2; exit 1; }

# OPENPI_ROOT, POLICY_CONFIG and CKPT are ONE unit -- a config name only resolves in the checkout
# that defines it, and only an *inference* config carries the DROID policy transforms. Serving a
# checkpoint under a training config yields a silent 0% run, not an error.
#
#   pi0.5    OPENPI_ROOT=.../openpi        POLICY_CONFIG=pi05_full_droid_finetune
#                                          CKPT=.../pi05_droid_jointpos
#   pi0-FAST OPENPI_ROOT=.../openpi_realm  POLICY_CONFIG=pi0_fast_droid_jointpos
#                                          CKPT=.../pi0_fast_droid_jointpos
OPENPI_ROOT=${OPENPI_ROOT:-/mnt/home_lustre/sedlam56/projects/openpi}
CKPT=${CKPT:-/home/sedlam56/.cache/openpi/openpi-assets/checkpoints/pi05_droid_jointpos}
POLICY_CONFIG=${POLICY_CONFIG:-pi05_full_droid_finetune}

VEC=${VEC:-4}
PERT_ID=${PERT_ID:-0}
TASK_ID=${TASK_ID:-0}
REPEATS=${REPEATS:-25}
MAX_STEPS=${MAX_STEPS:-800}
HORIZON=${HORIZON:-8}
ROBOT=${ROBOT:-DROID}
SIM_PRESET=${SIM_PRESET:-physx}   # = realm.sim.presets.DEFAULT_PRESET (pinned by tests/test_cluster_launchers.py)
SEED=${SEED:-1234}
RENDERING_MODE=${RENDERING_MODE:-}        # empty = the preset's own
MODEL_NAME=${MODEL_NAME:-checkpoints_pi05_droid_jointpos}
EXPERIMENT=${EXPERIMENT:-vec_pi05_verify}
JOB=${SLURM_JOB_ID:-local}
RUN_ID=${RUN_ID:-run_$JOB}
# Own port per job so two of these never collide even if Slurm co-locates them.
PORT=${PORT:-$((8000 + (JOB % 1000)))}
SERVER_WAIT=${SERVER_WAIT:-300}

[ -f "$REALM_SIF" ]                       || { echo "ERROR: no SIF at $REALM_SIF" >&2; exit 1; }
[ -d "$REALM_DATA_PATH/realm_assets" ]    || { echo "ERROR: no assets under $REALM_DATA_PATH/realm_assets" >&2; exit 1; }
[ -d "$CKPT/params" ]                     || { echo "ERROR: no params/ under $CKPT" >&2; exit 1; }
[ -f "$OPENPI_ROOT/scripts/serve_policy.py" ] || { echo "ERROR: no serve_policy.py under OPENPI_ROOT=$OPENPI_ROOT" >&2; exit 1; }
grep -q "name=\"$POLICY_CONFIG\"" "$OPENPI_ROOT/src/openpi/training/config.py" \
  || { echo "ERROR: POLICY_CONFIG=$POLICY_CONFIG is not defined in $OPENPI_ROOT/src/openpi/training/config.py" >&2; exit 1; }
# /tmp is node-local (wiped when the job ends). Every artifact path must be on Lustre.
case "$REALM_ROOT$REALM_LOG_DIR" in /tmp/*) echo "ERROR: refusing to write artifacts under /tmp" >&2; exit 1;; esac

export REALM_TMP_DIR="$REALM_ROOT/tmp/$JOB"
mkdir -p "$REALM_TMP_DIR" "$REALM_LOG_DIR/$EXPERIMENT"

echo "=================================================================="
echo " pi0.5 eval  num_envs=$VEC  pert_id=$PERT_ID  task=$TASK_ID  preset=$SIM_PRESET"
echo " repeats=$REPEATS  max_steps=$MAX_STEPS  horizon=$HORIZON  robot=$ROBOT  seed=$SEED"
echo " policy_config=$POLICY_CONFIG  openpi_root=$OPENPI_ROOT"
echo " ckpt=$CKPT"
echo " run_id=$RUN_ID  port=$PORT  node=$(hostname)"
echo " sif=$(readlink -f "$REALM_SIF")  version=$(cat "$REALM_ROOT/VERSION")  commit=$(git -C "$REALM_ROOT" rev-parse --short HEAD 2>/dev/null)"
echo "=================================================================="

#--- own policy server -----------------------------------------------------------------------------
SERVER_LOG="$REALM_LOG_DIR/pi05_server_${JOB}.log"
(
  cd "$OPENPI_ROOT" || exit 1
  export CUDA_VISIBLE_DEVICES=0
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
  export HF_HUB_OFFLINE=1
  exec uv run scripts/serve_policy.py --port="$PORT" policy:checkpoint \
      --policy.config="$POLICY_CONFIG" --policy.dir="$CKPT"
) >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[eval] server pid=$SERVER_PID port=$PORT log=$SERVER_LOG"
trap 'kill $SERVER_PID 2>/dev/null' EXIT

SERVER_UP=0
for i in $(seq 1 "$SERVER_WAIT"); do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[eval] server died:" >&2; tail -30 "$SERVER_LOG" >&2; exit 1; }
  python3 -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" 2>/dev/null && { echo "[eval] server up after ${i}s"; SERVER_UP=1; break; }
  sleep 1
done
[ "$SERVER_UP" -eq 1 ] || {
  echo "[eval] FATAL: policy server did not accept connections on port $PORT within ${SERVER_WAIT}s" >&2
  tail -40 "$SERVER_LOG" >&2
  exit 1
}

#--- eval, inside the container --------------------------------------------------------------------
ENTRY=(python -u /app/examples/02_evaluate.py)
[ "$VEC" -ge 2 ] && ENTRY=(python -u /app/examples/04_vector_evaluate.py)
RM_FLAG=()
[ -n "$RENDERING_MODE" ] && RM_FLAG=(--rendering_mode "$RENDERING_MODE")

RESULTS="$REALM_LOG_DIR/$EXPERIMENT/$MODEL_NAME/$RUN_ID"
EVAL_LOG="$REALM_LOG_DIR/pi05_evalout_${JOB}_${RUN_ID}.log"
# Taken BEFORE the eval so the gate can tell this run's artifacts from ones an earlier run with the
# same RUN_ID left in $RESULTS.
START_EPOCH=$(date +%s)

cd "$REALM_ROOT" || exit 1
./scripts/run_apptainer.sh "${ENTRY[@]}" \
    --viz none --num_envs "$VEC" \
    --task_id "$TASK_ID" --perturbation_id "$PERT_ID" \
    --repeats "$REPEATS" --max_steps "$MAX_STEPS" --horizon "$HORIZON" \
    --model_type openpi --model_name "$MODEL_NAME" \
    --port "$PORT" --host 127.0.0.1 \
    --experiment_name "$EXPERIMENT" --run_id "$RUN_ID" --log_dir /logs \
    --robot "$ROBOT" --sim_preset "$SIM_PRESET" --seed "$SEED" "${RM_FLAG[@]}" \
  2>&1 | tee "$EVAL_LOG"
# ${PIPESTATUS[0]}, not $?: $? is the exit of `tee`.
EXIT=${PIPESTATUS[0]}

echo "[eval] exited $EXIT  (NOT a success signal -- see the gate below)"
printf '### EXIT_CODE=%s\n' "$EXIT" >> "$EVAL_LOG"
echo "[eval] artifacts: $RESULTS"
ls "$RESULTS" 2>/dev/null

#--- eval gate: did this run actually produce a complete set of results? ----------------------------
python3 "$REALM_ROOT/scripts/clara/interactive/check_run.py" \
    "$RESULTS" "$EVAL_LOG" --repeats "$REPEATS" --newer-than "$START_EPOCH"
GATE=$?

if [ "$GATE" -ne 0 ]; then
  echo "==================================================================" >&2
  echo " EVAL FAILED -- $RUN_ID did NOT produce a complete, verified set of results" >&2
  echo "   job=$JOB  run_id=$RUN_ID  num_envs=$VEC  pert_id=$PERT_ID  task=$TASK_ID  repeats=$REPEATS" >&2
  echo "   reported exit code was $EXIT, which proves nothing. The gate above is the real verdict." >&2
  echo "   eval log:  $EVAL_LOG" >&2
  echo "   artifacts: $RESULTS" >&2
  echo "   DO NOT report numbers from this run. Keeping $REALM_TMP_DIR for debugging." >&2
  echo "==================================================================" >&2
  exit 1
fi

echo "=================================================================="
echo " EVAL OK -- $RUN_ID: $REPEATS rollouts, all artifacts present, clean log"
echo " artifacts: $RESULTS"
echo "=================================================================="
rm -rf "$REALM_TMP_DIR"
exit 0
