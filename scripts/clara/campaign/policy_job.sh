#!/bin/bash
# Shared setup for the openpi and UnifoLM batch jobs; sourced by their sbatch entrypoints.
set -euo pipefail
CHECKOUT=${BIMAN_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}
source "$CHECKOUT/scripts/clara/lib/paths.sh"
ROOT=$REALM_ROOT
PORT=$((8300 + SLURM_JOB_ID % 600))
SERVER_LOG="$ROOT/logs/policy-${SLURM_JOB_ID}.log"
mkdir -p "$ROOT/logs" "$ROOT/tmp/xdg_cache"

if [[ "$POLICY" == openpi ]]; then
  cd "${OPENPI:-$HOME/projects/openpi}"
  if [[ -n "${BATCH:-}" ]]; then
    SERVER=(uv run --no-sync python "$ROOT/packages/openpi-batch-server/src/openpi_batch_server/serve_batched.py"
            --port "$PORT" --config "${CONFIG:?Set CONFIG}" --dir "${CKPT:?Set CKPT}" --batch "$BATCH")
  else
    SERVER=(uv run --no-sync scripts/serve_policy.py --port "$PORT" policy:checkpoint
            "--policy.config=${CONFIG:?Set CONFIG}" "--policy.dir=${CKPT:?Set CKPT}")
  fi
  XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.30} XDG_CACHE_HOME="$ROOT/tmp/xdg_cache" \
    PYTHONDONTWRITEBYTECODE=1 "${SERVER[@]}" > "$SERVER_LOG" 2>&1 &
else
  UF=${UF:-$HOME/projects/unifolm-vla}
  HF=${HF:-$HOME/.cache/unifolm}
  cd "$UF"
  PYTHONPATH="$UF/src" HF_HOME="$HF/.hf" "$UF/.venv/bin/python" \
    deployment/model_server/run_real_eval_server.py --port "$PORT" \
    --ckpt_path "$HF/UnifoLM-VLA-Base/checkpoints/pytorch_model.pt" \
    --vlm_pretrained_path "$HF/UnifoLM-VLM-Base" --unnorm_key "${UNNORM_KEY:-g1_stack_block}" \
    > "$SERVER_LOG" 2>&1 &
fi
SERVER_PID=$!
# node /tmp: this job's Kit cache and overlays go when it ends (an older BIMAN_ROOT snapshot may lack the helper)
if [[ -f "$CHECKOUT/scripts/slurm_job_cleanup.sh" ]]; then source "$CHECKOUT/scripts/slurm_job_cleanup.sh"; fi
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true
  if declare -F realm_job_cleanup > /dev/null; then realm_job_cleanup; fi
}
trap cleanup EXIT
READY=0
for ((i=0; i<120; i++)); do
  kill -0 "$SERVER_PID" 2>/dev/null || break
  if python3 -c "import socket; s=socket.create_connection(('127.0.0.1',$PORT),1); s.close()" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 5
done
[[ "$READY" == 1 ]] || { tail -20 "$SERVER_LOG" >&2; exit 1; }
cd "$ROOT"
run_cell() {
  "$ROOT/scripts/clara/run_watched.sh" python -m tooling.campaign.eval_policy \
    --policy "$POLICY" --port "$PORT" --tag "${TAG:?Set TAG}" --viz none "${BATCH_FLAGS[@]}" "$@"
}
BATCH_FLAGS=()
[[ -n "${BATCH:-}" ]] && BATCH_FLAGS=(--batched)
if [[ -n "${LINES_FILE:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  FIRST=$((SLURM_ARRAY_TASK_ID * ${CHUNK:-1} + 1))
  while IFS= read -r line; do
    read -r -a EXTRA <<< "$line"
    run_cell "$@" "${EXTRA[@]}"
  done < <(sed -n "${FIRST},$((FIRST + ${CHUNK:-1} - 1))p" "$LINES_FILE")
else
  run_cell "$@"
fi
