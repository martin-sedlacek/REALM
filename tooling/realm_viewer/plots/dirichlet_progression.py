import numpy as np
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from ._common import (
    MEAN_TICK_HALF_WIDTH,
    VIOLIN_DENSITY_FLOOR,
    VIOLIN_HALF_WIDTH,
    group_label,
    group_separator,
    model_marker,
)

_RNG = np.random.default_rng(42)
_N_SAMPLES = 2000
# Width of the stand-in density when every posterior sample is the same value.
_SPIKE_SIGMA = 0.015
_DEFAULT_COLOR = '#1f77b4'


def _infer_modes(values):
    """Sorted distinct task_progression values (3 dp) seen at least max(1, N // 50) times.

    The adaptive floor drops rare floating-point artefacts of mixed staging schemes without
    discarding real modes of small datasets (N=15: floor 1, N=400: floor 8).
    """
    arr = np.round(np.asarray(values, dtype=float), 3)
    arr = arr[~np.isnan(arr)]
    unique, counts = np.unique(arr, return_counts=True)
    min_count = max(1, len(arr) // 50)
    return np.sort(unique[counts >= min_count])


def _add_violin(fig, x, cell_values, modes, group_html, model, color, marker):
    """The posterior violin, mean tick and model marker of one (group, model) cell at ``x``."""
    cell_values = np.round(cell_values, 3)
    n = len(cell_values)
    if n == 0:
        return
    alpha = 1.0 + np.array([int(np.sum(cell_values == m)) for m in modes], dtype=float)
    posterior_mean = float(modes @ (alpha / alpha.sum()))
    expected_tp = _RNG.dirichlet(alpha, _N_SAMPLES) @ modes

    y = np.linspace(0.0, 1.0, 300)
    try:
        density = gaussian_kde(expected_tp, bw_method='scott')(y)
    except np.linalg.LinAlgError:
        # gaussian_kde rejects samples without variance (one mode): draw a narrow spike instead.
        density = np.exp(-0.5 * ((y - posterior_mean) / _SPIKE_SIGMA) ** 2)
    if density.max() == 0:
        return

    mask = density >= density.max() * VIOLIN_DENSITY_FLOOR
    y_c = y[mask]
    x_half = density[mask] / density.max() * VIOLIN_HALF_WIDTH
    hover = (f'<b>{group_html}</b><br>Model: {model}<br>N: {n} trials, {len(modes)} modes<br>'
             f'Mean E[TP]: {posterior_mean:.3f}<extra></extra>')
    fig.add_trace(go.Scatter(
        x=np.concatenate([x - x_half, (x + x_half)[::-1]]).tolist(),
        y=np.concatenate([y_c, y_c[::-1]]).tolist(),
        fill='toself',
        fillcolor=color,
        line=dict(color=color, width=0),
        mode='lines',
        showlegend=False,
        hoveron='fills',
        hovertemplate=hover,
    ))
    fig.add_trace(go.Scatter(
        x=[x - MEAN_TICK_HALF_WIDTH, x + MEAN_TICK_HALF_WIDTH],
        y=[posterior_mean, posterior_mean],
        mode='lines',
        line=dict(color='black', width=2),
        showlegend=False,
        hovertemplate=hover,
    ))
    if marker:
        fig.add_trace(model_marker(float(x), float(y_c.max()) + 0.05 if len(y_c) > 0 else 1.05, str(marker)))


def plot_dirichlet_progression_violin(
    df,
    group_col,
    model_to_color=None,
    model_to_marker=None,
    title=None,
    fontsize=12,
    show_average=False,
):
    """One violin per (group, model): the posterior of the expected task progression.

    Task progression takes K discrete values (modes) inferred per group, e.g. {0, 1/3, 2/3, 1}
    for a 3-stage task, and each trial is a categorical outcome. Under the uniform prior
    Dir(1, ..., 1) the posterior is Dir(1 + n_0, ..., 1 + n_{K-1}); the y axis shows
    E[TP | theta] = sum_k mode_k * theta_k for theta drawn from it (Monte Carlo, KDE violin).
    With modes {0, 1} this is the success rate, comparable to the Beta success-rate violins.
    ``show_average`` appends one more group over all rows.
    """
    if 'task_progression' not in df.columns or group_col not in df.columns:
        return go.Figure()

    model_to_color = model_to_color or {}
    model_to_marker = model_to_marker or {}
    has_models = 'model' in df.columns
    unique_models = sorted(df['model'].unique()) if has_models else ['Unknown']

    fig = go.Figure(layout=dict(title=dict(text='')))
    x_cursor = 0
    shapes = []
    annotations = []

    def add_group(rows, label, group_html, separate):
        nonlocal x_cursor
        values = rows['task_progression'].dropna().values
        if len(values) == 0:
            return
        # One mode set per group, shared by its models.
        modes = _infer_modes(values)
        if len(modes) == 0:
            return
        if separate:
            shapes.append(group_separator(x_cursor - 0.5, top=1.15, yref='y'))
        start = x_cursor
        for model in unique_models:
            cell = rows[rows['model'] == model] if has_models else rows
            _add_violin(fig, x_cursor, cell['task_progression'].dropna().values, modes, group_html, model,
                        model_to_color.get(model, _DEFAULT_COLOR), model_to_marker.get(model))
            x_cursor += 1
        annotations.append(group_label((start + x_cursor - 1) / 2, label, -0.1, fontsize))

    for g_idx, group in enumerate(sorted(df[group_col].unique())):
        add_group(df[df[group_col] == group], str(group), group, separate=g_idx > 0)
    if show_average:
        add_group(df, 'Average', 'Average (all tasks)', separate=True)

    fig.update_layout(
        shapes=shapes,
        annotations=annotations,
        yaxis=dict(
            range=[0, 1.15],
            title='Expected Task Progression — Dirichlet posterior',
            title_font=dict(size=fontsize),
            gridcolor='lightgray',
        ),
        xaxis=dict(
            range=[-0.5, x_cursor - 0.5],
            showticklabels=False,
            showgrid=False,
        ),
        title=dict(
            text=title or 'Task Progression (Uniform Dirichlet Prior)',
            font=dict(size=fontsize + 2),
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(b=150, t=60, l=60, r=20),
        height=420,
    )
    return fig
