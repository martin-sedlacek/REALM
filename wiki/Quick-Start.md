# Quickstart

Before continuing, please make sure to complete [Installation](Installation.md) first.

## 1. Open the container

```sh
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh                                   # Docker
# or: export REALM_SIF=/path/to/realm.sif; ./scripts/run_apptainer.sh
```

The checkout is mounted at `/app`, assets at `/data/realm_assets` and results at `/logs`
([Installation](Installation.md#2-building-a-container)). Always launch through the wrappers with plain
`python` or `bash -c` (never `bash -lc`). Make sure to run this with an available GPU that meets the requirements.

> [!WARNING]
> **First runs are slow while caches build.** The first render of a scene compiles Kit/OVRTX shaders and the first Newton run
> decomposes non-pre-fitted CoACD colliders (~4–7 min). Subsequent runs reuse these and are substantially faster.

## 2. Trial run without a policy

Run inside the container:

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

`check-run` prints `PASSED -- complete cell artifacts`. 

<!-- The run wrote:
```text
/logs/smoke/debug/first/
  reports/put_green_block_into_bowl_Default.csv           one row per rollout: score, stage, metrics
  reports/put_green_block_into_bowl_Default.summary.json  success rate and credible interval
  plans/put_green_block_into_bowl_Default.jsonl           the sampled scene, written before execution
  qpos/, actions/, videos/                                trajectories and the MP4, as Parquet
``` -->

You can extract the video with `python tooling/realm_viewer/videos_parquet_to_mp4.py /logs/smoke/debug/first`. The video should show a robot in a stationary position.

## 3. Connect a policy

Start a policy server outside the container, for example a [pi05](https://github.com/Physical-Intelligence/openpi)
DROID checkpoint:

```sh
git clone https://github.com/Physical-Intelligence/openpi.git && cd openpi && uv sync
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_full_droid_finetune --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
```

Then, inside the container:

```sh
python -u examples/04_vector_evaluate.py --viz none \
  --num_envs 16 --repeats 25 --max_steps 800 \
  --task_id 0 --perturbation_id 0 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name evaluation --run_id vec --log_dir /logs
```

The run writes its outputs to `/logs/evaluation/pi05/vec/`.

To unpack the videos into playable `.mp4` files from the command line:

```sh
uv run python tooling/realm_viewer/videos_parquet_to_mp4.py /path/to/logs/evaluation/pi05/vec
```

*(optional)* For a more pleasant experience browsing metrics, plots, and rollout videos together, use the interactive
[results viewer](Tools.md#results-viewer). 

## 4. Next

- Check out the available [Tasks](Tasks.md) and [Perturbations](Perturbations.md).
- See [evaluating policies](Evaluating-Policies.md) for details on action spaces, control modes, running full-benchmark sweeps and more.

