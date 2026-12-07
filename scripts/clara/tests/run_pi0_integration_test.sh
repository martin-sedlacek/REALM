#!/bin/bash
#SBATCH --job-name realm-pi0-integration-test
#SBATCH --partition l40s
#SBATCH --gpus 1
#SBATCH --mem 120G
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-gpu 32
#SBATCH --time 00-02:00:00
# Starts a pi0.5 server on this node, then runs tests/test_pi0_integration.py (a real policy).

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/clara/lib/common.sh" ]]; then
  LIB_DIR="$SLURM_SUBMIT_DIR/scripts/clara/lib"
else
  LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)"
fi
source "$LIB_DIR/common.sh"
source "$LIB_DIR/server.sh"
source "$LIB_DIR/apptainer.sh"

PORT=${PORT:-8000}
POLICY_CONFIG=${POLICY_CONFIG:-pi05_full_droid_finetune}
CHECKPOINT_PATH=${CKPT:-/home/sedlam56/.cache/openpi/openpi-assets/checkpoints/pi05_droid_jointpos}
OPENPI_ROOT=${OPENPI_ROOT:-/home/sedlam56/projects/openpi}

#--- Start the policy server --------------------------------------------------

echo "Spinning up the pi0.5 server on port $PORT..."
cd "$OPENPI_ROOT" || exit 1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 HF_HUB_OFFLINE=1 uv run scripts/serve_policy.py \
    --port="$PORT" policy:checkpoint \
    --policy.config="$POLICY_CONFIG" --policy.dir="$CHECKPOINT_PATH" & SERVER_PID=$!
trap stop_policy_server EXIT
wait_for_policy_server 127.0.0.1 "$PORT" || true   # without a server the test reports SKIP

#--- Run the integration test -------------------------------------------------

cd "$REALM_ROOT" || exit
setup_job_dirs

echo "Running the pi0.5 integration test..."
REALM_POLICY_PORT=$PORT apptainer_exec python -u tests/test_pi0_integration.py "$@"

EXIT_CODE=$?
cleanup_job_dirs $EXIT_CODE "Integration test"
exit $EXIT_CODE
