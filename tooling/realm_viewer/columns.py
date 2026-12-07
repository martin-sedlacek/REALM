"""Report CSV column conventions shared by the dashboard, the PDF report, the plots and the analytics."""

from __future__ import annotations

import ast

# Stage-completion step lists, newest name first (the last is a typo older reports carry).
TIMESTEP_COLUMNS = ("task_progression_timesteps", "task_progression_timestamps", "task_progression_timstamps")


def clean_perturbation(value) -> str:
    """Older reports store the perturbation as a one-element list literal, ``"['V-AUG']"``."""
    return value.replace("['", "").replace("']", "") if isinstance(value, str) else str(value)


def timestep_column(df):
    """The stage-timestep column ``df`` carries, or ``None``."""
    return next((column for column in TIMESTEP_COLUMNS if column in df.columns), None)


def parse_list(value):
    """A CSV cell holding a list literal, parsed; other values pass through. A ``{stage: first step}`` dict (both
    engines' stage timestamps) gives its steps in stage order."""
    value = ast.literal_eval(value) if isinstance(value, str) else value
    return list(value.values()) if isinstance(value, dict) else value
