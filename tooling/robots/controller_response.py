"""Controller response metrics (host): a joint's normalised step response and a trajectory's tracking error and command
lag. The R3.1 synthetic replay (``tooling/robots/arm_replay/synthetic.py``) reads :func:`step_metrics`. Everything is
reported, nothing is a sys-ID claim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def step_metrics(q, start, target, hz, band=0.02):
    """Normalised response of one joint to a step from ``start`` to ``target``, sampled at ``hz``: the mean of the
    last fifth, 90 % rise time, settling time into ``band`` (None if it never settles), overshoot and final error."""
    y = (np.asarray(q, float) - start) / (target - start)
    rise = np.flatnonzero(y >= 0.9)
    outside = np.flatnonzero(np.abs(y - 1) > band)
    return dict(
        reached=float(y[-max(len(y) // 5, 1) :].mean()),
        rise_s=(int(rise[0]) + 1) / hz if len(rise) else None,
        settle_s=0.0 if not len(outside) else None if outside[-1] == len(y) - 1 else (int(outside[-1]) + 1) / hz,
        overshoot=float(max(y.max() - 1, 0)),
        error=float(abs(q[-1] - target)),
    )


def tracking_metrics(commands, states, max_lag=5):
    "Per-column tracking error of ``states`` against ``commands`` and the lag (control steps) that fits best."
    commands, states = np.asarray(commands, float), np.asarray(states, float)
    err = np.abs(states - commands)
    lagged = [float(np.abs(states[k:] - commands[: len(commands) - k]).mean()) for k in range(max_lag + 1)]
    return dict(
        p50=np.percentile(err, 50, axis=0).round(4).tolist(),
        p95=np.percentile(err, 95, axis=0).round(4).tolist(),
        max=err.max(axis=0).round(4).tolist(),
        lag_steps=int(np.argmin(lagged)),
        lag_error=[round(v, 4) for v in lagged],
    )


def load_trajectory(path, row=0):
    """A ``[T, dim]`` trajectory from a .npy or from row ``row`` of a REALM actions/*.parquet."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    import pandas as pd

    return np.stack(list(pd.read_parquet(path).iloc[row]["data"])).astype(float)
