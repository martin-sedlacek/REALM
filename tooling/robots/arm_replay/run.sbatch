#!/bin/bash
# G1 arm-dynamics validation against the real G1-D (numbers in wiki/Shared-Robots.md
# "Arm dynamics validation"): the thesis probe (master-thesis sim2real, mean of three real runs) replayed
# on G1D with the table out of reach, for each arm-dynamics preset, plus G1 step responses.
#
#   ENGINE=physx sbatch --partition=l40s --gres=gpu:1 --cpus-per-gpu=16 --mem-per-gpu=64G \
#       tooling/robots/arm_replay/run.sbatch [OUT_DIR]
#   python tooling/robots/arm_replay/compare.py OUT_DIR        # the wiki's table
#
# Needs REALM_SIF and REALM_DATA_PATH (scripts/run_apptainer.sh). The published numbers ran on 27dd2ae
# (G1D before main's camera payload); a rerun on a later checkout may differ by that payload.
#SBATCH --job-name=arm-replay
#SBATCH --time=03:00:00
set -u
ROOT=${BIMAN_ROOT:-${SLURM_SUBMIT_DIR:?submit from the repository root}}
cd "$ROOT"
source scripts/slurm_job_cleanup.sh; trap realm_job_cleanup EXIT
ENGINE=${ENGINE:-physx}
HERE=tooling/robots/arm_replay
OUT=$(realpath -m "${1:-logs/arm_replay}"); mkdir -p "$OUT"
export REALM_APPTAINER_ARGS="${REALM_APPTAINER_ARGS:-} --bind $OUT"
for dyn in nominal g1d_sysid g1d_sysid_all; do
  BIMAN_ARM_DYNAMICS=$dyn scripts/clara/run_watched.sh python -m tooling.robots.controller_response step \
    --robot G1 --viz none --sim_preset "$ENGINE" --out "$OUT/G1_step_${ENGINE}_$dyn.json"
done
for dyn in nominal g1d_sysid; do
  BIMAN_TABLE_Z=-1.0 BIMAN_ARM_DYNAMICS=$dyn scripts/clara/run_watched.sh python -m tooling.robots.controller_response replay \
    --robot G1D --viz none --sim_preset "$ENGINE" --actions $HERE/probe_actions.npy --states $HERE/probe_states.npy \
    --out "$OUT/G1D_replay_free_${ENGINE}_$dyn.json"
done
