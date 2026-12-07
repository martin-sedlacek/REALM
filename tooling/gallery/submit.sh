#!/bin/bash
# Submit the perturbation gallery of one commit: all twin tasks x all perturbation kinds, 5 examples each.
#
#   COMMIT=<sha> NAME=<output name> tooling/gallery/submit.sh
#
# Makes the frozen worktree $WT_ROOT/REALM_v2_wt_$COMMIT when it is missing, then submits JOBS (default 2)
# L40S jobs of tooling/gallery/job.sh FROM THAT WORKTREE; both write $GALLERY_ROOT/$NAME. Submitting again
# with the same NAME resumes: finished cells are skipped, crashed and missing ones rendered.
# Optional: TASKS / KINDS (space separated subsets), JOBS, SEED, EXAMPLES, RETRIES, MULTI_VIEW=1,
# ASSET_ROOT (empty: the shared root), GALLERY_ROOT, WT_ROOT. No commas in any value: sbatch --export splits
# on them, so everything travels through the environment (--export=ALL).
set -eu
: "${COMMIT:?COMMIT=<sha>}" "${NAME:?NAME=<output name>}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export WT_ROOT=${WT_ROOT:-/mnt/home_lustre/sedlam56/projects}
GALLERY_ROOT=${GALLERY_ROOT:-/mnt/home_lustre/sedlam56/projects/REALM_v2/tmp/gallery}
JOBS=${JOBS:-2}
W=$WT_ROOT/REALM_v2_wt_$COMMIT
[ -d "$W" ] || git -C "$HERE" worktree add -q --detach "$W" "$COMMIT"
[ -f "$W/tooling/gallery/job.sh" ] || { echo "$W has no tooling/gallery/job.sh: $COMMIT predates the gallery tool"; exit 1; }
export COMMIT OUT=$GALLERY_ROOT/$NAME SHARDS=$JOBS
mkdir -p "$OUT/jobs"
for shard in $(seq 0 $((JOBS - 1))); do
  SHARD=$shard sbatch --export=ALL --output="$OUT/jobs/job_%j.log" "$W/tooling/gallery/job.sh"
done
echo "gallery: $OUT (index.html once a job has started; job logs in $OUT/jobs/)"
echo "view:    rsync -a --exclude jobs $(hostname -f):$OUT/ ./$NAME/ && open ./$NAME/index.html"
