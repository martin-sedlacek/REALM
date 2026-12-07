#!/bin/bash
# One GPU job in the container: sbatch [--array=...] scripts/clara/job.sbatch <command...>
# With an array and LINES=<file>, line N of the file is appended to the command for array task N.
#SBATCH --job-name=biman
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=64G
#SBATCH --gpu-bind=closest
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "${BIMAN_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"   # a scripts/clara/snapshot.sh copy for sweeps
mkdir -p logs
EXTRA=""
if [ -n "${LINES_FILE:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then EXTRA=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $LINES_FILE); fi
echo "node $(hostname) job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-} cmd: $* $EXTRA"
scripts/clara/run_watched.sh "$@" $EXTRA
