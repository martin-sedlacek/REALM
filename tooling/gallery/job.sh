#!/bin/bash
#SBATCH --job-name=realm-verify
#SBATCH --partition=l40s
#SBATCH --gres=gpu:L40S:1
#SBATCH --exclude=l40s-02,l40s-03
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
# Perturbation gallery: render every cell of this job's share, one process per cell, then write the pages.
# Submit with tooling/gallery/submit.sh (it sets --output and the variables below). PhysX + Kit, the twin
# suite as registered; PhysX spawns the shipped SimReady packages itself (realm/assets/shipped.py), REALM_COLLIDER_RULES=auto.
#
#   COMMIT   frozen worktree under test: $WT_ROOT/REALM_v2_wt_$COMMIT (must contain tooling/gallery)
#   OUT      gallery directory (bound at /logs); cells/, img/, logs/, *.html
#   TASKS / KINDS   space separated subsets; empty: every task that is not parked / every kind
#   SHARD / SHARDS  this job's share (0-based). V-BG cells all go to shard 0 and run last, so a sweep has
#                   one cold room compile, in one job; the other kinds are split by task.
#   SIM_PRESET (physx | newton) SEED EXAMPLES RETRIES MULTI_VIEW ASSET_ROOT SHARED   see the defaults below
#
# Resumable per cell: a cell whose file says ok or refused is skipped, anything else is rendered again
# (RETRIES extra attempts in this job). A cell that dies without a verdict keeps its .attempt marker and
# shows as crashed in the index until a later run gives it a result.
set -u
: "${COMMIT:?COMMIT=<sha of the frozen worktree>}" "${OUT:?OUT=<gallery directory>}"
WT_ROOT=${WT_ROOT:-/mnt/home_lustre/sedlam56/projects}
SHARED=${SHARED:-/mnt/home_lustre/sedlam56/projects/REALM_v2_shared}
ASSET_ROOT=${ASSET_ROOT-/mnt/home_lustre/sedlam56/projects/REALM_v2/.claude/worktrees/agent-a618d98b64304308a/tmp/round_support/asset_root/realm_assets}
SIM_PRESET=${SIM_PRESET:-physx}; SEED=${SEED:-1234}; EXAMPLES=${EXAMPLES:-5}; RETRIES=${RETRIES:-1}; SHARD=${SHARD:-0}; SHARDS=${SHARDS:-1}
TASKS=${TASKS:-}; KINDS=${KINDS:-}; MULTI_VIEW=${MULTI_VIEW:-}
JOB=${SLURM_JOB_ID:-local$$}
W=$WT_ROOT/REALM_v2_wt_$COMMIT
cd "$W" || { echo "no frozen worktree $W"; exit 1; }
[ -f tooling/gallery/render.py ] || { echo "$W has no tooling/gallery (commit predates the gallery tool)"; exit 1; }

# Node-local scratch of this job only (Kit cache copy ~9 GB, container overlay, /tmp bind), removed on exit.
free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
N=/tmp; [ "$free_gb" -lt 40 ] && N=/dev/shm
N=$N/$(id -un)-gallery-$JOB
trap 'rm -rf $N' EXIT
mkdir -p "$OUT/cells" "$OUT/logs" "$OUT/jobs" "$N/tmp"
export REALM_SIF=$SHARED/realm.sif REALM_DATA_PATH=$SHARED/data REALM_LOG_DIR=$OUT REALM_TMP_DIR=$N/tmp \
       REALM_KIT_CACHE=$N/kitcache REALM_OVERLAY_DIR=$N/overlay REALM_COLLIDER_RULES=auto
if [ -n "$ASSET_ROOT" ]; then export REALM_ASSET_ROOT=$ASSET_ROOT; else unset REALM_ASSET_ROOT; fi
now() { date -u +%FT%TZ; }
echo "$(now) START job=$JOB commit=$COMMIT out=$OUT shard=$SHARD/$SHARDS node=$(hostname) asset_root=${ASSET_ROOT:-shared} scratch=$N (/tmp free ${free_gb}G)"

META="{\"name\": \"$(basename "$OUT")\", \"commit\": \"$COMMIT\", \"seed\": $SEED, \"engine\": \"$SIM_PRESET (--sim_preset $SIM_PRESET)\", \"suite\": \"REALM_DROID10_TWIN (registered plans), shipped packages\", \"collider_rules\": \"auto\", \"asset_root\": \"${ASSET_ROOT:-shared}\", \"cameras\": \"${MULTI_VIEW:+external_1, }external_0, wrist\", \"parked_reason\": \"DROID drawer execution is parked (NotImplementedError)\"}"
timeout 600 scripts/run_apptainer.sh python tooling/gallery/cells.py manifest --out /logs --meta "$META" > "$OUT/logs/manifest_$JOB.log" 2>&1 < /dev/null
timeout 600 scripts/run_apptainer.sh python tooling/gallery/cells.py list --tasks "$TASKS" --kinds "$KINDS" > "$OUT/jobs/cells_$JOB.txt" 2> "$OUT/logs/list_$JOB.log" < /dev/null
[ -s "$OUT/jobs/cells_$JOB.txt" ] || { echo "$(now) no cell list, see $OUT/logs/list_$JOB.log"; exit 1; }

# This job's share: V-BG in shard 0 (last), the rest by task (shard 0 takes about 3/8 of the tasks).
mapfile -t ALL < "$OUT/jobs/cells_$JOB.txt"
declare -A TASK_INDEX=(); n_tasks=0
for cell in "${ALL[@]}"; do t=${cell%%:*}; [ -n "${TASK_INDEX[$t]+x}" ] || { TASK_INDEX[$t]=$n_tasks; n_tasks=$((n_tasks + 1)); }; done
cut=$(( (n_tasks * 3 + 4) / 8 ))
MINE=(); MINE_BG=()
for cell in "${ALL[@]}"; do
  t=${cell%%:*}; k=${cell##*:}
  if [ "$SHARDS" -le 1 ]; then shard=0
  elif [ "$k" = V-BG ]; then shard=0
  elif [ "${TASK_INDEX[$t]}" -lt "$cut" ]; then shard=0
  else shard=$(( 1 + (TASK_INDEX[$t] - cut) % (SHARDS - 1) )); fi
  [ "$shard" = "$SHARD" ] || continue
  if [ "$k" = V-BG ]; then MINE_BG+=("$cell"); else MINE+=("$cell"); fi
done
MINE+=(${MINE_BG[@]+"${MINE_BG[@]}"})
echo "$(now) ${#ALL[@]} cells in the sweep, ${#MINE[@]} in this job"

verdict() { grep -o '"status": "[a-z]*"' "$1" 2>/dev/null | head -1 | cut -d'"' -f4; }
pages() { timeout 600 scripts/run_apptainer.sh python tooling/gallery/build_html.py /logs 2>&1 < /dev/null | grep '^GALLERY ' | tail -1; }
echo "$(now) $(pages)"
done_cells=0
for cell in ${MINE[@]+"${MINE[@]}"}; do
  t=${cell%%:*}; k=${cell##*:}; stem=$OUT/cells/${t}__$k; log=$OUT/logs/${t}__$k.log
  status=$(verdict "$stem.json")
  if [ "$status" = ok ] || [ "$status" = refused ]; then echo "$(now) SKIP $cell ($status)"; continue; fi
  limit=1500; [ "$k" = V-BG ] && limit=3600
  for attempt in $(seq 1 $((1 + RETRIES))); do
    rm -f "$stem.json"; [ -f "$log" ] && mv "$log" "$log.prev"
    timeout --signal=TERM --kill-after=60s $limit scripts/run_apptainer.sh python -u tooling/gallery/render.py \
      --sim_preset "$SIM_PRESET" --viz none --cell "$cell" --out /logs --seed "$SEED" --examples "$EXAMPLES" \
      ${MULTI_VIEW:+--multi_view} > "$log" 2>&1 < /dev/null
    rc=$?
    status=$(verdict "$stem.json"); [ -n "$status" ] || status="crashed (no verdict)"
    echo "$(now) CELL $cell attempt $attempt rc=$rc $status $(grep -h '^GALLERY_CELL ' "$log" | tail -1 | cut -c14-300)"
    [ "$status" = ok ] || [ "$status" = refused ] && break
  done
  done_cells=$((done_cells + 1)); [ $((done_cells % 10)) -eq 0 ] && echo "$(now) $(pages)"
done
echo "$(now) $(pages)"
echo "$(now) ALL DONE"
