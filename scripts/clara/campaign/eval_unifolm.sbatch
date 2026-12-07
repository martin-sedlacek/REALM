#!/bin/bash
#SBATCH --job-name=evalunifolm
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=100G
#SBATCH --gpu-bind=closest
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
POLICY=unifolm
source "${BIMAN_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}/scripts/clara/campaign/policy_job.sh"
