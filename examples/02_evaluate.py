"""REALM evaluation, one environment per wave (`--num_envs 1`).

    python -u examples/02_evaluate.py --task_id 0 --perturbation_id 0 --repeats 5 \
        --model_type openpi --model_name pi05 --port 8000 --experiment_name demo

Same engine and artifacts as examples/04_vector_evaluate.py; only the defaults differ.
See `--help` and wiki/Running-Evaluations.md.
"""
from realm.evaluation_cli import run_evaluation_cli

if __name__ == "__main__":
    run_evaluation_cli()
