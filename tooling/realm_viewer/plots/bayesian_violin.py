import numpy as np
import plotly.graph_objects as go
from scipy.stats import beta

from ._common import (
    MEAN_TICK_HALF_WIDTH,
    VIOLIN_DENSITY_FLOOR,
    VIOLIN_HALF_WIDTH,
    group_decorations,
    label_group,
    model_marker,
)


def success_counts(df, group_col='task'):
    """``sum`` (successes) and ``count`` of ``binary_SR`` per (group, model), sorted by group then model."""
    stats = df.groupby([group_col, 'model'])['binary_SR'].agg(['sum', 'count']).reset_index()
    return stats.sort_values([group_col, 'model'])


def plot_bayesian_violin(labels, successes, failures, colors, symbols=None, model_names=None, model_colors=None, title=None, fontsize=12):
    """One Beta(S + 1, F + 1) posterior violin per ``"<task> - <model>"`` label, grouped by task."""
    fig = go.Figure(layout=dict(title=dict(text='')))
    successes_arr = np.array(successes, dtype=float).flatten()
    failures_arr = np.array(failures, dtype=float).flatten()
    colors_arr = np.array(colors).flatten()
    symbols_arr = np.array(symbols).flatten() if symbols is not None else None
    first_of_task = {}
    y = np.linspace(0.001, 0.999, 300)

    for data_idx, (S_raw, F_raw, color) in enumerate(zip(successes_arr, failures_arr, colors_arr)):
        if np.isnan(S_raw) or np.isnan(F_raw) or int(S_raw) + int(F_raw) == 0:
            continue
        S, F = int(S_raw), int(F_raw)
        first_of_task.setdefault(label_group(labels[data_idx]), data_idx)

        density = beta.pdf(y, S + 1, F + 1)
        if density.max() == 0:
            continue
        mask = density >= (density.max() * VIOLIN_DENSITY_FLOOR)
        y_clipped = y[mask]
        x = density[mask] / density.max() * VIOLIN_HALF_WIDTH

        posterior_mean = (S + 1) / (S + F + 2)
        label = labels[data_idx]
        hover = f'{label}<br>Mean: {posterior_mean:.3f}<br>N: {S + F}<extra></extra>'
        fig.add_trace(go.Scatter(
            x=np.concatenate([data_idx - x, (data_idx + x)[::-1]]).tolist(),
            y=np.concatenate([y_clipped, y_clipped[::-1]]).tolist(),
            fill='toself',
            fillcolor=str(color),
            line=dict(color=str(color), width=0),
            mode='lines',
            showlegend=False,
            hoveron='fills',
            hovertemplate=hover,
            name=label,
        ))
        fig.add_trace(go.Scatter(
            x=[data_idx - MEAN_TICK_HALF_WIDTH, data_idx + MEAN_TICK_HALF_WIDTH],
            y=[posterior_mean, posterior_mean],
            mode='lines',
            line=dict(color='black', width=2),
            showlegend=False,
            hovertemplate=hover,
            name=label,
        ))
        if symbols_arr is not None and data_idx < len(symbols_arr) and symbols_arr[data_idx]:
            y_top = float(y_clipped.max()) + 0.05 if len(y_clipped) > 0 else 1.05
            fig.add_trace(model_marker(float(data_idx), y_top, str(symbols_arr[data_idx])))

    shapes, annotations = group_decorations(list(first_of_task), list(first_of_task.values()), len(labels),
                                            fontsize, label_y=-0.1, top=1.15, yref='y')
    fig.update_layout(
        shapes=shapes,
        annotations=annotations,
        yaxis=dict(
            range=[0, 1.15],
            title='Success Rate',
            title_font=dict(size=fontsize),
            gridcolor='lightgray',
        ),
        xaxis=dict(
            range=[-0.5, len(labels) - 0.5],
            showticklabels=False,
            showgrid=False,
        ),
        title=dict(
            text=title or 'Binary Success Rate (Bayesian Posterior)',
            font=dict(size=fontsize + 2),
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(b=150, t=60, l=60, r=20),
        height=420,
    )
    return fig
