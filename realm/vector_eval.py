"""``evaluate_vectorized``: an alias of ``realm.eval.evaluate(num_envs=N)``; Isaac Lab tiles envs natively."""
from __future__ import annotations

from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS, evaluate  # noqa: F401


def evaluate_vectorized(num_envs=4, **kwargs):
    """Alias for `realm.eval.evaluate(num_envs=num_envs, **kwargs)`."""
    return evaluate(num_envs=num_envs, **kwargs)
