"""Host-side helpers for the environment package: the loader of the one stage table, both engines' ladders."""
from __future__ import annotations

import os
from collections import OrderedDict

from realm.config.io import load_yaml

TASK_PROGRESSIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "../config/tasks/task_progressions.yaml")


def load_task_progressions(path: str | None = None) -> dict:
    """task_type -> OrderedDict(stage -> False), one fresh ladder per call."""
    with open(path or TASK_PROGRESSIONS_PATH) as f:
        data = load_yaml(f)
    return {task: OrderedDict((stage, False) for stage in stages) for task, stages in data.items()}
