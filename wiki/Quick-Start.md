# Quickstart

This page runs one headless rollout on a GPU, shows the files it writes, and connects a policy server.
Complete [Installation](Installation.md) first.

## 1. Open the container

```sh
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh                                   # Docker
# or: export REALM_SIF=/path/to/realm.sif; ./scripts/run_apptainer.sh
```

The checkout is mounted at `/app`, assets at `/data/realm_assets` and results at `/logs`
([Installation](Installation.md#container-image)). Always launch through the wrappers with plain
`python` or `bash -c` (never `bash -lc`). On a cluster, run this on an allocated GPU node.

> [!WARNING]
> **First runs are slow while caches build.** The first render of a scene compiles Kit/OVRTX shaders and the first Newton run
> decomposes non-pre-fitted CoACD colliders (~4–7 min). Subsequent runs reuse the cached shaders and colliders. See [Known issues](Known-Issues.md#caches-and-first-run-compile-times) for tips on cache management on clusters.

## 2. Trial run without a policy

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

The run writes its outputs to `/logs/evaluation/pi05/vec/` (`--model_name` labels the model subdirectory; the
checkpoint is whatever the server loaded): per-rollout scores and summary metrics in `reports/`, sampled scene
plans in `plans/`, joint/action trajectories in `qpos/` and `actions/`, and recorded rollout videos packed as
Parquet files in `videos/`.

To unpack the videos into playable `.mp4` files from the command line (on the host or inside the container):

```sh
uv run python tooling/realm_viewer/videos_parquet_to_mp4.py /path/to/logs/evaluation/pi05/vec
```

*(optional) For a more pleasant experience browsing metrics, plots, and rollout videos together, use the interactive
[Streamlit results viewer](Tools.md#results-viewer). For single-environment debugging, you can run
`examples/02_evaluate.py` with the same flags.*

## 4. Next

- [Tools](Tools.md): launch the Streamlit results viewer, extract rollout videos, and author custom tasks.
- [Evaluating policies](Evaluating-Policies.md): observation & action space, control modes, presets (`physx`/`newton`/`smoke`), CLI flags, custom adapters, and full-benchmark sweeps.
- [Task catalogue](Tasks.md) and [Perturbations](Perturbations.md): all 10 tasks and 17 settings.
