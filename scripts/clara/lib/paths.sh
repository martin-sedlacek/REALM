#!/bin/bash
# Every path the CLARA cluster harness needs, resolved once, from THIS FILE's own location.
#
# Source it as the first thing a launcher does, BEFORE any `cd`:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"    # from scripts/clara/interactive/*
#   source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"       # from scripts/clara/*
#
# Scripts SUBMITTED with sbatch cannot use ${BASH_SOURCE[0]} directly -- Slurm runs a copy of the
# script text out of /var/spool/slurmd -- and carry the short locator sbatch_eval_pi05.sh has.
#
# Sets and exports what scripts/run_apptainer.sh reads:
#   REALM_ROOT        this checkout's root, derived from this file's location
#   REALM_SHARED      shared, NOT-in-repo asset store: image, assets, log tree
#   REALM_SIF         the REALM 2.0 Apptainer image (realm.sif)
#   REALM_DATA_PATH   holds realm_assets/ (-> /data/realm_assets) and isaac-sim/ (Kit caches)
#   REALM_LOG_DIR     results and logs (-> /logs)
#
# EVERY caller must assert the canary after sourcing:
#
#   [ "${REALM_PATHS_SH:-}" = 1 ] || { echo "ERROR: failed to source .../lib/paths.sh" >&2; exit 1; }
#
# WHY NOTHING BELOW READS AN EXISTING $REALM_* VALUE. The shell profile on this machine exports
# REALM_ROOT / REALM_SIF / REALM_DATA_PATH / REALM_LOGS from a block setup.sh once wrote, naming
# whatever checkout and image were current then -- possibly a 1.x OmniGibson image. A
# `${REALM_SIF:-<default>}` here would never reach its default and could silently evaluate the
# wrong stack. So every name is ASSIGNED; overrides exist only under the *_V2 suffix.

#--- this checkout -------------------------------------------------------------------------------

REALM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)

#--- the shared asset store ----------------------------------------------------------------------

# The image, the SimReady mirror and the log tree every REALM eval writes into. Stated here ONCE.
REALM_SHARED=${REALM_SHARED_V2:-/mnt/home_lustre/sedlam56/projects/REALM_v2_shared}

# First candidate that exists, else the first candidate unchanged so the CALLER's own existence
# check reports the path a reader would expect.
_realm_pick() {
  local flag=$1; shift
  local c
  for c in "$@"; do
    if [ -n "$c" ] && [ "$flag" "$c" ]; then printf '%s\n' "$c"; return 0; fi
  done
  printf '%s\n' "$1"
}

REALM_SIF=${REALM_SIF_V2:-$(_realm_pick -f "$REALM_ROOT/realm.sif" "$REALM_SHARED/realm.sif")}
REALM_DATA_PATH=${REALM_DATA_PATH_V2:-$(_realm_pick -d "$REALM_ROOT/data" "$REALM_SHARED/data")}
REALM_LOG_DIR=${REALM_LOG_DIR_V2:-$(_realm_pick -d "$REALM_ROOT/logs" "$REALM_SHARED/logs")}

export REALM_ROOT REALM_SHARED REALM_SIF REALM_DATA_PATH REALM_LOG_DIR

#--- debugging -----------------------------------------------------------------------------------

realm_paths_show() {
  local v p
  printf '%-18s %s\n' "(cwd)" "$PWD"
  for v in REALM_ROOT REALM_SHARED REALM_SIF REALM_DATA_PATH REALM_LOG_DIR; do
    p=${!v}
    printf '%-18s %-64s %s\n' "$v" "$p" "$([ -e "$p" ] && echo ok || echo MISSING)"
  done
  printf '%-18s %-64s %s\n' "(assets)" "$REALM_DATA_PATH/realm_assets" \
    "$([ -d "$REALM_DATA_PATH/realm_assets" ] && echo ok || echo MISSING)"
}

# The canary every caller checks. Set LAST, and deliberately NOT exported.
REALM_PATHS_SH=1
