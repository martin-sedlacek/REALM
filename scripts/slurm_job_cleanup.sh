#!/bin/bash
# Source at the top of a Slurm batch script and call `realm_job_cleanup` from its EXIT trap:
#
#   source scripts/slurm_job_cleanup.sh
#   trap realm_job_cleanup EXIT          # or call it inside your own EXIT handler
#
# Removes what scripts/run_apptainer.sh leaves on the node's /tmp (the root file system) for THIS
# job only: the per-job Kit cache /tmp/<user>-kitcache-<jobid> (shader and OVRTX caches, 3-9 GB;
# shared by every container the job starts, so it can only go when the job ends) and the overlay
# parent /tmp/<user>-overlay-<jobid> (a container killed with SIGKILL, e.g. by
# scripts/clara/run_watched.sh after BIMAN_DONE, cannot remove its own overlay).
realm_job_cleanup() {
  [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
  local user
  user=$(id -un)
  rm -rf "/tmp/${user}-kitcache-${SLURM_JOB_ID}" "/tmp/${user}-overlay-${SLURM_JOB_ID}"
  # a REALM_KIT_CACHE / REALM_OVERLAY_DIR the job chose under /tmp goes too
  [[ "${REALM_KIT_CACHE:-}" == /tmp/* ]] && rm -rf "$REALM_KIT_CACHE"
  [[ "${REALM_OVERLAY_DIR:-}" == /tmp/* ]] && rm -rf "$REALM_OVERLAY_DIR"
  return 0
}
