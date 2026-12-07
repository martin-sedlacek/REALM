#!/bin/bash
# Ordered protocol; --list previews commands without executing them.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source scripts/clara/lib/paths.sh
MODE=${1:-cpu}
OUT=${REALM_VERIFY_OUT:-tmp/verification}
LIST=${2:-}
if [[ "$MODE" != host && "$MODE" != cpu && "$MODE" != gpu ]] || [[ -n "$LIST" && "$LIST" != --list ]] || (( $# > 2 )); then
  echo "usage: $0 host|cpu|gpu [--list]" >&2
  exit 2
fi
if [[ "$LIST" != --list ]]; then mkdir -p "$OUT"; fi

run() {
  if [[ "$LIST" == --list ]]; then printf '%q ' "$@"; printf '\n'; else "$@"; fi
}

capture() {
  local destination=$1; shift
  if [[ "$LIST" == --list ]]; then run "$@"; else "$@" > "$destination"; fi
}

host_checks() {
  run uv run ruff check realm examples tests scripts tooling/policies
  run uv run python tests/run_suite.py --only local --strict --out "$OUT/host.json" --junit-xml "$OUT/host.xml"
  capture "$OUT/audit.log" uv run python -m realm audit --out "$OUT/audit.json"
  capture "$OUT/matrix.log" uv run python -m realm validate --matrix --out "$OUT/matrix.json"
}

if [[ "$MODE" == host ]]; then
  host_checks
elif [[ "$MODE" == cpu ]]; then
  host_checks
  run uv run python -m realm.assets.fetch --catalog --root "$REALM_DATA_PATH/realm_assets" --verify-only
  run scripts/prepare_assets.sh --data-path "$REALM_DATA_PATH" --verify-only
  run scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus --verify-only
  run uv run python tests/run_suite.py --level preflight --strict --out "$OUT/preflight.json" --junit-xml "$OUT/preflight.xml"
elif [[ "$MODE" == gpu ]]; then
  if [[ "$LIST" == --list ]]; then ALLOC=${ALLOC:-<RUNNING_ALLOC>}; else : "${ALLOC:?Set ALLOC to a RUNNING Slurm allocation}"; fi
  run uv run python tests/run_suite.py --only local --report --strict --out "$OUT/host.json" --junit-xml "$OUT/host.xml"
  run uv run python tests/run_suite.py --level preflight --report --strict --out "$OUT/preflight.json" --junit-xml "$OUT/preflight.xml"
  for level in controls bimanual yam unitree determinism e2e; do
    run uv run python tests/run_suite.py --jobid "$ALLOC" --level "$level" --strict \
      --out "$OUT/$level.json" --junit-xml "$OUT/$level.xml"
  done
fi
