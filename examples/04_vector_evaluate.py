"""Run a REALM evaluation with N rollouts in flight at once (waves of `--num_envs`).

Same artifacts as examples/02_evaluate.py -- reports/*.csv, plans/*.jsonl plus qpos/, actions/,
videos/ parquets -- so anything that reads a single-env run reads this too.

    python examples/04_vector_evaluate.py --num_envs 4 --repeats 25 --max_steps 500 \
        --task_id 0 --perturbation_id 0 --model_type openpi --model_name pi05 --port 8000 \
        --experiment_name demo

Inference defaults to sequential calls; --perf parallel_inference or --batched_inference enables
the corresponding server/client path described in wiki/Performance.md.
"""
from realm.evaluation_cli import run_evaluation_cli

if __name__ == "__main__":
    run_evaluation_cli(vectorized=True)
