#!/bin/bash
# Stage the shipped asset wrappers/robots and fetch their external dependencies.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA=${REALM_DATA_PATH:-$ROOT/data}
if [[ "${1:-}" == "--data-path" ]]; then
  DATA=$2
  shift 2
fi
export REALM_BIMANUAL_ROOT="$DATA/realm_assets/bimanual"
mkdir -p "$REALM_BIMANUAL_ROOT"
rsync -a --exclude=tmp/ --exclude='assets/third_party/hf/' \
  --exclude='assets/third_party/isaac/' --exclude='assets/third_party/polyhaven/' \
  "$ROOT/custom_assets/bimanual/" "$REALM_BIMANUAL_ROOT/"
cd "$ROOT"
uv run --locked python -m realm.assets.registry_fetch "$@"
