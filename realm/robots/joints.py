"""The action check every robot applies before its targets."""

from __future__ import annotations

import numpy as np


def finite_actions(actions) -> np.ndarray:
    """``actions`` as a float64 array; a NaN or infinite entry is refused (ValueError) on every robot."""
    actions = np.asarray(actions, dtype=np.float64)
    if not np.isfinite(actions).all():
        rows = sorted({int(r) for r in np.argwhere(~np.isfinite(actions))[:, 0]}) if actions.ndim > 1 else [0]
        raise ValueError(f"non-finite action (NaN or inf) in row(s) {rows}")
    return actions
