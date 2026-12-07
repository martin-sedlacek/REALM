#!/bin/bash
# A frozen copy of the repo at HEAD for long sweeps (edits made while jobs run cannot leak into them): a detached
# git worktree under tmp/snap/<sha>, sharing the untracked asset packs, container, caches and outputs by symlink.
# Prints its path:  BIMAN_ROOT=$(scripts/clara/snapshot.sh) sbatch --export=ALL,BIMAN_ROOT ... scripts/clara/job.sbatch ...
set -e
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first: the snapshot is HEAD" >&2; exit 1; }
SHA=$(git rev-parse --short HEAD)
D=$ROOT/tmp/snap/$SHA
if [ ! -d "$D" ]; then
  git worktree add --detach --quiet "$D" HEAD
  for p in data tmp outputs logs; do ln -sfn "$ROOT/$p" "$D/$p"; done
fi
echo "$D"
