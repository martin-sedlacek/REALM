# Evaluating policies

This page covers running a policy on REALM: the entry points, the policy adapters, full-benchmark budgets,
batching and resume. Every flag is listed in [Command line](CLI-Reference.md); run inside the container
([Quickstart](Quick-Start.md)) with `--viz none` on headless nodes.

## Run one cell

```sh
python -u examples/02_evaluate.py --viz none \
  --task_id 4 --perturbation_id 13 --repeats 25 --max_steps 800 --seed 1234 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name my_eval --run_id ckpt_5k --log_dir /logs
```

| Entry point | Defaults | Use |
|---|---|---|
| `examples/02_evaluate.py` | 1 env, 5 rollouts, logs under `/app/logs` unless `--log_dir` | One environment at a time |
| `examples/04_vector_evaluate.py` | 4 envs, 25 rollouts, logs under `/logs`; run ID `vec` when none is given | Several environments per simulator ([waves](Simulation-101.md#waves)) |
| `examples/01_pi0_eval.py` | - | The Python API (`realm.eval.evaluate`) |

Required: `--model_type`, `--model_name`, `--port`, `--experiment_name`. Output goes to
`<log_dir>/<experiment_name>/<model_name>[/<run_id>]` ([Results and artifacts](Logging.md)). `--model_name` only
labels the output; the server decides the checkpoint. Pass an explicit `--log_dir` and `--run_id` for experiments.

Select cells with `--task_id` / `--perturbation_id`; `--robot` picks the embodiment and `--task SUITE/name` a shared
robot's native task ([Scenes and perturbations](Tasks-and-Perturbations.md#select-a-cell)). A shared robot given only
`--task_id` runs the same twin as DROID (`REALM_DROID10_TWIN/<task>`, its stage's `hdri:twin__<task>` background, one
env per wave; the drawers 8 and 9 are refused). Unless given, the seed is 1234 on every entry and `--max_steps` /
`--horizon` are the robot's: DROID 500 / 8, shared robots 1200 / 15 ([defaults](CLI-Reference.md#defaults-per-entry-point)).

## Policy adapters
<a id="policy-adapters"></a>

An adapter turns REALM observations into one server's request and its answer into actions.

| `--model_type` | Robots | Server and contract |
|---|---|---|
| `debug` | all | No server: holds the current joints with open grippers (`--port` still required) |
| `openpi` | DROID | openpi websocket; 224 x 224 padded images, DROID gripper convention |
| `dreamzero` | DROID | DreamZero server; 320 x 180 images; requires `--multi-view` |
| `openpi`, `openpi_g1` | G1D, G1, G1_unitree | openpi websocket with the G1 contract (three image keys) |
| `lbm` | G1D, G1 | LBM server, four views; refuses the official Unitree profiles |
| `unifolm` | G1D, G1 | UnifoLM over HTTP with REALM-side IK; refuses the official Unitree profiles |
| `openpi`, `openpi_yam` | YAM | openpi websocket, `yam_pi05` contract: 14-value normalised state, 16:9 crops, 224 x 224 letterboxed images |
| `yamlab` | YAM | LeRobot keys, finger positions in metres |
| `airoa0` | `YAM_crank_bimanual_yubi` | AIRoA-0 client (work in progress; [Grippers](Grippers.md)) |

DROID adapters are registered in `realm/inference/client.py` (`ADAPTERS`), shared-engine ones in
`realm/inference/policy.py` (`POLICIES`); an unsupported pair is refused with a reason. Trained checkpoints are
specific to one robot profile and control mode.

Websocket clients wait up to 300 s for the connection and metadata and 1800 s for each inference (constructor
arguments, not CLI flags). Check that the server answers before allocating a long run.

## Full-benchmark budget

The paper's budget is 25 rollouts of 800 steps per cell, chunk length 8. One DROID sweep is every task 0-7 x
settings 0-16 minus the three refused cells (133 cells); submit it as one Slurm job per cell with
`scripts/cluster_evals/run_evals_for_ckpt.sh` ([Cluster runs](Cluster-and-Parallel-Runs.md)).

Keep runs with different versions, robots, control modes, presets, backgrounds or camera sizes separate; they are
different conditions. 2.x results are not comparable with the paper's 1.x numbers ([Reproducibility](Reproducibility.md)).

## Batching and parallel calls

By default each environment slot has its own client and action queue, and calls are serial.

| Option | Effect |
|---|---|
| `--perf parallel_inference` | One connection per slot, called concurrently; slot order kept |
| `--batched_inference` | One request with the whole wave's observations. Needs REALM's batch server, `packages/openpi-batch-server/src/openpi_batch_server/serve_batched.py --batch N` (run in the policy environment), whose batch covers `--num_envs`; DROID `openpi` and the shared `openpi`, `openpi_g1`, `openpi_yam`, `yamlab`, `lbm` adapters |

A stock openpi server does not batch. Both options change server scheduling and randomness, so they are recorded
in the plan metadata. DreamZero does not support batching.

## Resume

Rerun the original command with `--resume`. Run ID, configuration, seed, repeats, wave size, source and catalogue
identity must be unchanged; completed rollouts with complete artifacts are kept and the rest rerun from their
start (interrupted physics and policy state are not restored). Details: [Results and artifacts](Logging.md#commit-boundary-and-resume).

## Chiral-parity G1 policy evals

These settings reproduce Chiral's G1 policy evaluation (`isaaclab_biman_sim` b468879, the setup the LBM and pi05
G1 numbers were reported with), on PhysX + Kit RTX, through `tooling/campaign/eval_policy.py` (its own flags:
`--episodes`, `--policy`, `--batched`). Newton does not reproduce them yet.

| Setting | Value |
|---|---|
| Robot, engine | `--robot G1 --sim_preset physx` |
| Episodes, chunk, step limit | `--episodes 50 --horizon 30 --max_steps 1200` |
| Scene | `--background room:simple_room --perturbation VB-POSE --seed 0` (explicit: the parity runs used seed 0; the default is 1234) |
| Per task | One line of `scripts/clara/campaign/chiral_g1_tasks.txt`: the task with its torso pitch, table height, egg scale, block size and head intrinsics |
| Environment | `BIMAN_LOOK=real`, `BIMAN_ARM_DYNAMICS=g1d_sysid` ([Chiral's arm fit](Shared-Robots.md#chiral-provenance-and-dynamics-gap-2026-11-12)), `REALM_COLLIDER_RULES=off`, `REALM_FULL_RES=1` (640 x 480) |

pi05 runs one task per array element of `scripts/clara/campaign/eval_ckpt.sbatch`. `BATCH` is the server's batch and
must match the environments per wave; `room:` backgrounds run one per wave, so `BATCH=1`:

```sh
BIMAN_LOOK=real BIMAN_ARM_DYNAMICS=g1d_sysid REALM_COLLIDER_RULES=off REALM_FULL_RES=1 \
CONFIG=<openpi config> CKPT=<checkpoint dir> BATCH=1 TAG=<tag> \
LINES_FILE=scripts/clara/campaign/chiral_g1_tasks.txt CHUNK=1 \
sbatch --export=ALL --array=0-11 scripts/clara/campaign/eval_ckpt.sbatch --robot G1 --episodes 50 \
  --horizon 30 --max_steps 1200 --background room:simple_room --perturbation VB-POSE --seed 0 --no_record \
  --sim_preset physx
```

Reproduction (2026-11-13, `48b6910`, 12 tasks x 50 episodes): mean success LBM @40k 15.3 against Chiral's 15.8,
pi05 @5k 71.8 against 73.2, both within noise (about ±4 points on the 12-task mean). A 12-task checkpoint costs
about 14 L40S GPU-hours. `--background studio --num_envs 50` (`BATCH=50 MEMFRAC=0.45`) costs about 0.84 GPU-hours
and ranks checkpoints within one recipe, but moves individual checkpoints by up to about 8 points. LBM uses the same
arguments with `--policy lbm --batched` against the lbm repository's server. Per-task tables:
[archive](archive/Running-Evaluations-2026.md).

Remaining differences from Chiral: object placements come from other random streams (same distribution); ROTATED
is the table-plane heading change, not the full rotation angle; the Dex1 finger speed limit is 0.14 m/s (Chiral
0.1875 m/s); Chiral rendered rooms in 25-env waves (25 dome lights) and 3 frames per query (here 2); small
differences in the placement checks.
