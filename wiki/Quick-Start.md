# Quickstart

This page runs one headless rollout on a GPU, shows the files it writes, and connects a policy server.
Complete [Installation](Installation.md) first.

## Open the container

```sh
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh                                   # Docker
# or: export REALM_SIF=/path/to/realm.sif; ./scripts/run_apptainer.sh
```

The checkout is mounted at `/app`, assets at `/data/realm_assets` and results at `/logs`
([Docker and Apptainer](Containers.md)). On a cluster, run this on an allocated GPU node.

## Run a debug rollout

Inside the container:

```sh
python -u examples/02_evaluate.py --viz none --sim_preset smoke \
  --task_id 0 --perturbation_id 0 --repeats 1 --max_steps 20 \
  --model_type debug --model_name debug --port 8000 \
  --experiment_name smoke --run_id first --log_dir /logs
python -m realm check-run /logs/smoke/debug/first --repeats 1 --video
```

- `--model_type debug` is a holding policy (current joints, open gripper) that needs no server; `--port` is
  still required.
- `--sim_preset smoke` is Newton with the Warp rasterizer, the fastest preset; its images are for plumbing
  tests only.
- `--viz none` runs headless.

`check-run` prints `PASSED -- complete cell artifacts`. The run wrote:

```text
/logs/smoke/debug/first/
  reports/put_green_block_into_bowl_Default.csv           one row per rollout: score, stage, metrics
  reports/put_green_block_into_bowl_Default.summary.json  success rate and credible interval
  plans/put_green_block_into_bowl_Default.jsonl           the sampled scene, written before execution
  qpos/, actions/, videos/                                trajectories and the MP4, as Parquet
```

Extract the video with `python tooling/realm_viewer/videos_parquet_to_mp4.py /logs/smoke/debug/first`. The holding policy makes
no task progress; a complete artifact set only shows that the run finished.

## Use the default engine and another robot

Drop `--sim_preset smoke` to run the default engine, Isaac Sim PhysX with Kit RTX rendering
([Engines and presets](Engines.md)). Shared-engine robots take a task by `SUITE/name` from the
[catalogue](Tasks.md):

```sh
python -u examples/02_evaluate.py --viz none --robot G1D --task G1/put_fruit_on_plate \
  --model_type debug --model_name debug --port 0 --repeats 1 --max_steps 20 \
  --experiment_name g1_smoke --log_dir /logs
```

## Connect a policy

Start a policy server outside the container, for example an [openpi](https://github.com/Physical-Intelligence/openpi)
DROID checkpoint:

```sh
git clone https://github.com/Physical-Intelligence/openpi.git && cd openpi && uv sync
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_full_droid_finetune --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
```

Then, inside the container:

```sh
python -u examples/02_evaluate.py --viz none \
  --task_id 0 --perturbation_id 0 --repeats 25 --max_steps 800 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name evaluation --run_id single --log_dir /logs
```

`--model_name` labels the output directory; the checkpoint is whatever the server loaded.

## View the results

On the host:

```sh
REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py
```

Open the experiment and press "Unpack All Parquet Videos" to watch the rollouts ([Results and artifacts](Logging.md)).

## Next

- [Evaluating policies](Running-Evaluations.md): adapters, full-benchmark runs, resume.
- [How an episode runs](Simulation-101.md): what the rollout did, step by step.
- [Cluster runs](Cluster-and-Parallel-Runs.md): one Slurm job per cell.
