#!/bin/bash
# Policy server startup and shutdown utilities.
# Source with: source "$(dirname "${BASH_SOURCE[0]}")/lib/server.sh"
#
# start_policy_server requires these variables to be set by the caller:
#   MODEL_TYPE, port, HOST, REALM_ROOT
#   POLICY_RUN_DIR, POLICY_CONFIG, CHECKPOINT_PATH  (model-specific)
# Sets: SERVER_PID

SERVER_READY_SECONDS=300

# Wait for <host>:<port> to accept connections instead of a fixed sleep: the eval client retries
# forever against a dead port. Fails early when SERVER_PID (if set) has exited.
wait_for_policy_server() {
  local host=$1 port=$2 attempt
  for ((attempt=0; attempt<SERVER_READY_SECONDS; attempt++)); do
    if [ -n "${SERVER_PID:-}" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Policy server exited before becoming ready" >&2; return 1
    fi
    if python3 - "$host" "$port" <<'PY'
import socket, sys
try:
    with socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=1):
        pass
except OSError:
    sys.exit(1)
PY
    then return 0; fi
    sleep 1
  done
  echo "Policy server did not become ready at $host:$port" >&2
  return 1
}

start_policy_server() {
  if [ "$MODEL_TYPE" = "openpi" ]; then
    cd "$POLICY_RUN_DIR" || exit
    if [ "$BATCHED" = true ]; then
      uv run "$REALM_ROOT/packages/openpi-batch-server/src/openpi_batch_server/serve_batched.py" --port "$port" \
        --config "$POLICY_CONFIG" --dir "$CHECKPOINT_PATH" --batch "$NUM_ENVS" & SERVER_PID=$!
    else
      uv run scripts/serve_policy.py --port="$port" policy:checkpoint \
        --policy.config="$POLICY_CONFIG" --policy.dir="$CHECKPOINT_PATH" & SERVER_PID=$!
    fi
  elif [ "$MODEL_TYPE" != dreamzero ]; then
    echo "No active DROID adapter for $MODEL_TYPE; supported: openpi, dreamzero, debug" >&2
    return 1
  fi
  cd "$REALM_ROOT" || exit
  wait_for_policy_server "$HOST" "$port"
}

# Kill the policy server in SERVER_PID, if any (errexit-safe: it runs from EXIT traps).
stop_policy_server() {
  if [ -n "${SERVER_PID:-}" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
