#!/bin/bash
# Release stalled Kit processes after the tool prints its completion marker.
set -uo pipefail
OUT=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *StdOut=//p')
OUT=${OUT//%a/${SLURM_ARRAY_TASK_ID:-}}
N0=$(wc -l < "$OUT" 2>/dev/null || echo 0)   # only this run's lines count (a job may run several in a row)
setsid "${BIMAN_ROOT:-$SLURM_SUBMIT_DIR}/scripts/run_apptainer.sh" "$@" < /dev/null &
PID=$!
trap 'kill -- -"$PID" 2>/dev/null' TERM INT
completed=""
while kill -0 "$PID" 2>/dev/null; do
  completed=$(tail -n +$((N0 + 1)) "$OUT" 2>/dev/null | sed -n 's/^BIMAN_DONE \([0-9][0-9]*\)$/\1/p' | head -n 1)
  if [[ -n "$completed" ]]; then
    sleep 30
    kill -9 -- -"$PID" 2>/dev/null || true
    break
  fi
  sleep 10
done
status=0
wait "$PID" 2>/dev/null || status=$?
# a SIGKILLed run_apptainer.sh cannot remove its node-local overlay (its $$ is $PID: setsid execs it)
OVERLAYS=${REALM_OVERLAY_DIR:-/tmp/$(id -un)-overlay-${SLURM_JOB_ID}}
if [[ "${REALM_OVERLAY_DIR:-}" != "tmpfs" ]]; then
  rm -rf "$OVERLAYS/$PID"
  rmdir "$OVERLAYS" 2>/dev/null || true
fi
echo "job end $(date +%T)"
if [[ -n "$completed" ]]; then exit "$completed"; fi
exit "$status"
