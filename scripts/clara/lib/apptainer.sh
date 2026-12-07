#!/bin/bash
# Apptainer execution wrapper for REALM evaluation on CLARA.
# Source with: source "$(dirname "${BASH_SOURCE[0]}")/lib/apptainer.sh"
#
# Delegates to scripts/run_apptainer.sh, which owns the bind list (repo -> /app,
# assets -> /data/realm_assets, logs -> /logs, Kit caches, per-job /tmp). Variables it reads:
#   REALM_SIF, REALM_DATA_PATH   required (set by lib/paths.sh or the profile)
#   REALM_LOG_DIR, REALM_TMP_DIR, REALM_ASSET_ROOT   optional host-path overrides
#   REALM_APPTAINER_ARGS         extra flags (EXTRA_APPTAINER_ARGS feeds it)
# No runtime pip installs: every dependency is baked into the image (.docker/realm.def).

# Run a command inside the REALM container.
#   apptainer_exec python -u tests/test_single_task.py --task_id 0
apptainer_exec() {
  REALM_APPTAINER_ARGS="$EXTRA_APPTAINER_ARGS" "$REALM_ROOT/scripts/run_apptainer.sh" "$@"
}
