#!/bin/bash
# Site-neutral helpers of the evaluation launchers: shared flags, the task/perturbation tables,
# cell gates and the per-cell eval command. Resolves no paths and sets no defaults (lib/common.sh
# does both on Clara); the scripts/karolina and scripts/cluster_evals launchers source it directly.

# Expand comma-separated IDs and ranges: "0,2-4,7" -> 0 2 3 4 7, one per line.
expand_ids() {
  local r ranges
  IFS=',' read -ra ranges <<< "$1"
  for r in "${ranges[@]}"; do
    if [[ "$r" =~ - ]]; then
      seq "${r%-*}" "${r#*-}"
    else
      echo "$r"
    fi
  done
}

# Parse one flag every evaluation launcher shares. Sets EVAL_SHIFT to the number of arguments it
# consumed; returns 1 for any other flag.
parse_eval_flag() {
  EVAL_SHIFT=2
  case $1 in
    --policy_config)         POLICY_CONFIG="$2" ;;
    --checkpoint_path)       CHECKPOINT_PATH="$2" ;;
    --policy_run_dir)        POLICY_RUN_DIR="$2" ;;
    --base_port|--base-port) BASE_PORT="$2" ;;
    --max_steps)             MAX_STEPS="$2" ;;
    --horizon)               HORIZON="$2" ;;
    --repeats)               REPEATS="$2" ;;
    --num_envs)              NUM_ENVS="$2" ;;
    --seed)                  SEED="$2" ;;
    --sim_preset)            SIM_PRESET="$2" ;;
    --experiment_name)       EXPERIMENT_NAME="$2" ;;
    --task_cfg_path)         TASK_CFG_PATH="$2" ;;
    --run_id)                RUN_ID="$2" ;;
    --model_type)            MODEL_TYPE="$2" ;;
    --rendering_mode)        RENDERING_MODE_FLAG="--rendering_mode $2" ;;
    --robot)                 ROBOT_FLAG="--robot $2" ;;
    --control)               CONTROL_FLAG="--control $2" ;;
    --perf|--background)     PERF_ARGS+=("$1" "$2") ;;
    --debug)                 DEBUG=true;                          EVAL_SHIFT=1 ;;
    --multi-view)            MULTI_VIEW_FLAG="--multi-view";      EVAL_SHIFT=1 ;;
    --resume)                RESUME=true; RESUME_FLAG="--resume"; EVAL_SHIFT=1 ;;
    --no_render)             NO_RENDER_FLAG="--no_render";        EVAL_SHIFT=1 ;;
    --no_record)             NO_RECORD_FLAG="--no_record";        EVAL_SHIFT=1 ;;
    --batched_inference)     BATCHED=true; PERF_ARGS+=("$1");     EVAL_SHIFT=1 ;;
    *) EVAL_SHIFT=0; return 1 ;;
  esac
}

# Parse the ID lists of a sweep launcher (T_RAW/P_RAW keep the spelling for the experiment name),
# like parse_eval_flag.
parse_sweep_flag() {
  EVAL_SHIFT=2
  case $1 in
    --task_ids)         T_RAW="$2"; mapfile -t TASK_IDS < <(expand_ids "$2") ;;
    --perturbation_ids) P_RAW="$2"; mapfile -t PERT_IDS < <(expand_ids "$2") ;;
    *) EVAL_SHIFT=0; return 1 ;;
  esac
}

# A sweep without ID lists covers every task and perturbation.
default_sweep_ids() {
  # Tasks 8-9 (the drawer twins) are parked: execution raises NotImplementedError.
  [ ${#TASK_IDS[@]} -gt 0 ] || { T_RAW="0-7";  mapfile -t TASK_IDS < <(expand_ids "$T_RAW"); }
  [ ${#PERT_IDS[@]} -gt 0 ] || { P_RAW="0-15"; mapfile -t PERT_IDS < <(expand_ids "$P_RAW"); }
}

# Read SUPPORTED_TASKS / SUPPORTED_PERTURBATIONS (realm/eval.py) and the declared gates
# (realm/config/shared.py) by AST, without importing the simulator stack.
# Sets ALL_TASKS, ALL_PERTS and GATED_PAIRS (" i:j i:j ").
extract_task_pert_names() {
  local pyout
  pyout=$(python3 << 'PYEOF'
import ast, sys
try:
    with open('realm/eval.py', 'r') as f:
        tree = ast.parse(f.read())
    tasks, perts = [], []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == 'SUPPORTED_TASKS':
                    tasks = ast.literal_eval(node.value)
                if isinstance(target, ast.Name) and target.id == 'SUPPORTED_PERTURBATIONS':
                    perts = ast.literal_eval(node.value)
    print('ALL_TASKS=(' + ' '.join([f'"{t}"' for t in tasks]) + ')')
    print('ALL_PERTS=(' + ' '.join([f'"{p}"' for p in perts]) + ')')
    shared = ast.parse(open('realm/config/shared.py').read())
    gates = next(ast.literal_eval(n.value) for n in shared.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'UNSUPPORTED_BY_PERTURBATION' for t in n.targets))
    pairs = [f'{i}:{j}' for i, task in enumerate(tasks) for j, kind in enumerate(perts)
             if any(task == t or task.startswith(t + '_') for t in gates.get(kind, ()))]
    print('GATED_PAIRS=" ' + ' '.join(pairs) + ' "')
except Exception as e:
    print(f"Error parsing realm/eval.py: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
)
  if [ $? -ne 0 ]; then
    echo "Error: Failed to extract task/perturbation names from realm/eval.py. Aborting."
    exit 1
  fi
  eval "$pyout"
}

# MODEL_NAME (the results directory level) from DEBUG / MODEL_TYPE / CHECKPOINT_PATH.
compute_model_name() {
  if [ "$DEBUG" = "true" ]; then
    MODEL_TYPE="debug"
    MODEL_NAME="debug"
  elif [ "$MODEL_TYPE" = "dreamzero" ]; then
    MODEL_NAME="dreamzero"
  else
    local clean="${CHECKPOINT_PATH%/}"
    MODEL_NAME=$(basename "$(dirname "${clean%/}")")_$(basename "${clean%/}")
  fi
}

# Refused cells remain explicit and never count as successful rollouts.
cell_supported() {
  local i=$1 j=$2
  [[ "$i" =~ ^[0-9]+$ && "$j" =~ ^[0-9]+$ && "$i" -lt "${#ALL_TASKS[@]}" && "$j" -lt "${#ALL_PERTS[@]}" ]] || {
    echo "Invalid task/perturbation ID: $i/$j" >&2; exit 2;
  }
  if [ -z "$TASK_CFG_PATH" ] && [[ "$GATED_PAIRS" == *" $i:$j "* ]]; then
    echo "Refused Task $i Pert $j: declared benchmark gate"
    return 1
  fi
}

# The results CSV of one cell of this run, and its rollout row count.
report_csv() {
  echo "${REALM_LOG_DIR:-logs}/$EXPERIMENT_NAME/$MODEL_NAME/$RUN_ID/reports/${1}_${2}.csv"
}
report_rows() {
  local report
  report=$(report_csv "$1" "$2")
  [ -f "$report" ] && tail -n +2 "$report" | grep -c . || echo 0
}

# The flags a sweep launcher hands each per-cell job, in JOB_FLAGS (IDs and port excluded).
job_flags() {
  local flags=()
  read -ra flags <<< "$RENDERING_MODE_FLAG $MULTI_VIEW_FLAG $RESUME_FLAG $NO_RENDER_FLAG $NO_RECORD_FLAG $ROBOT_FLAG $CONTROL_FLAG"
  JOB_FLAGS=(--repeats "$REPEATS" --max_steps "$MAX_STEPS" --horizon "$HORIZON" --num_envs "$NUM_ENVS"
             --seed "$SEED" --sim_preset "$SIM_PRESET" --policy_config "$POLICY_CONFIG"
             --checkpoint_path "$CHECKPOINT_PATH" --policy_run_dir "$POLICY_RUN_DIR"
             --experiment_name "$EXPERIMENT_NAME" --run_id "$RUN_ID" --model_type "$MODEL_TYPE")
  [ -z "$TASK_CFG_PATH" ] || JOB_FLAGS+=(--task_cfg_path "$TASK_CFG_PATH")
  [ "$DEBUG" != "true" ] || JOB_FLAGS+=(--debug)
  JOB_FLAGS+=("${flags[@]}" "${PERF_ARGS[@]}")
}

# The container command of one (task, perturbation) cell writing into run id $3, in EVAL_COMMAND.
eval_cell_command() {
  local i=$1 j=$2 run_id=$3 entry=examples/02_evaluate.py optional=() flags=()
  [ "$NUM_ENVS" -le 1 ] || entry=examples/04_vector_evaluate.py
  [ -z "$TASK_CFG_PATH" ] || optional+=(--task_cfg_path "$TASK_CFG_PATH")
  read -ra flags <<< "$RENDERING_MODE_FLAG $MULTI_VIEW_FLAG $RESUME_FLAG $NO_RENDER_FLAG $NO_RECORD_FLAG $ROBOT_FLAG $CONTROL_FLAG"
  EVAL_COMMAND=(python -u "$entry" --viz none --num_envs "$NUM_ENVS"
    --perturbation_id "$j" --task_id "$i" --repeats "$REPEATS" --max_steps "$MAX_STEPS"
    --horizon "$HORIZON" --model_name "$MODEL_NAME" --model_type "$MODEL_TYPE"
    --port "$port" --host "$HOST" --run_id "$run_id" --experiment_name "$EXPERIMENT_NAME"
    --log_dir /logs --sim_preset "$SIM_PRESET" --seed "$SEED"
    "${optional[@]}" "${flags[@]}" "${PERF_ARGS[@]}")
}

# One cell in its own run directory, then `realm check-run` on it: Kit can exit 0 after an
# exception, so complete report, plan and trajectory rows are the verdict. Needs apptainer_exec.
run_eval_cell() {
  local i=$1 j=$2 cell_id="$RUN_ID/t${1}_p${2}" video=()
  eval_cell_command "$i" "$j" "$cell_id"
  apptainer_exec "${EVAL_COMMAND[@]}" || return $?
  [ -n "$NO_RECORD_FLAG$NO_RENDER_FLAG" ] || video=(--video)
  apptainer_exec python -m realm check-run "/logs/$EXPERIMENT_NAME/$MODEL_NAME/$cell_id" \
    --repeats "$REPEATS" "${video[@]}"
}

# Write <directory>/metadata.json (default: the experiment's log directory) for the viewer.
write_sweep_metadata() {
  local directory="${1:-${REALM_LOG_DIR:-$REALM_ROOT/logs}/$EXPERIMENT_NAME}"
  mkdir -p "$directory"
  python3 - "$directory/metadata.json" "$MAX_STEPS" "$HORIZON" "$REPEATS" "$NUM_ENVS" "$SIM_PRESET" "$SEED" \
    "${TASK_IDS[*]}" "${PERT_IDS[*]}" <<'PY'
import json, pathlib, sys
path, steps, horizon, repeats, envs, preset, seed, tasks, perts = sys.argv[1:]
pathlib.Path(path).write_text(json.dumps(dict(max_steps=int(steps), horizon=int(horizon),
    repeats=int(repeats), num_envs=int(envs), sim_preset=preset, seed=int(seed),
    task_ids=list(map(int, tasks.split())), perturbation_ids=list(map(int, perts.split()))), indent=2) + "\n")
PY
}

# HuggingFace / XDG caches under REALM_ROOT and the JAX memory share of a co-located policy server.
setup_hf_cache() {
  export HF_HOME=$REALM_ROOT/hf_cache
  export HUGGINGFACE_HUB_CACHE=$REALM_ROOT/hf_cache
  [[ -d "$HF_HOME" ]] || mkdir -p "$HF_HOME"
  export XDG_CACHE_HOME=$REALM_ROOT/python_cache
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
}
