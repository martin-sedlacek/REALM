from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..columns import parse_list, timestep_column
from ._common import group_decorations, model_marker
from .stage_analysis import without_per_task_excluded


def _stage_durations(timesteps, n_stages):
    """Steps spent in each stage from cumulative stage-completion steps, NaN-padded to ``n_stages``."""
    durations = list(np.diff(timesteps, prepend=0)) if isinstance(timesteps, list) and timesteps else []
    return durations + [np.nan] * (n_stages - len(durations))


def plot_task_progression_timesteps_per_task(df, model_to_marker=None, model_to_color=None, title=None, fontsize=12):
    """One bar per (task, model), stacked by the mean number of steps spent in each stage."""
    col_name = timestep_column(df)
    if col_name is None or 'task' not in df.columns:
        return go.Figure()
    df_plot = without_per_task_excluded(df)
    if df_plot.empty:
        return go.Figure()

    unique_models = sorted(df_plot['model'].unique()) if 'model' in df_plot.columns else ['Unknown']
    unique_tasks = sorted(df_plot['task'].unique())
    try:
        df_plot['parsed_ts'] = df_plot[col_name].apply(parse_list)
        max_stages = df_plot['parsed_ts'].apply(lambda x: len(x) if isinstance(x, list) else 0).max()
        if max_stages == 0:
            return go.Figure()
        cmap = plt.get_cmap('viridis')
        stage_colors = [mcolors.to_hex(cmap(i / max_stages)) for i in range(max_stages)]

        # (model, stage) -> mean steps in that stage, per task
        mean_durations = {}
        for model in unique_models:
            model_df = df_plot[df_plot['model'] == model]
            durations = pd.DataFrame([_stage_durations(ts, max_stages) for ts in model_df['parsed_ts']],
                                     index=model_df.index)
            durations['task'] = model_df['task']
            task_means = durations.groupby('task').mean().reindex(unique_tasks).fillna(0)
            for s in range(max_stages):
                mean_durations[(model, s)] = task_means[s].values.tolist() if s in task_means.columns else [0.0] * len(unique_tasks)

        task_model_pairs = [(t_idx, task, model) for t_idx, task in enumerate(unique_tasks) for model in unique_models]
        n_bars = len(task_model_pairs)
        fig = go.Figure(layout=dict(title=dict(text='')))
        for stage_idx in range(max_stages):
            y_vals = [mean_durations[(model, stage_idx)][t_idx] for t_idx, _, model in task_model_pairs]
            fig.add_trace(go.Bar(
                x=list(range(n_bars)),
                y=y_vals,
                name=f'Stage {stage_idx + 1}',
                marker_color=stage_colors[stage_idx],
                marker_line_width=0,
                opacity=0.8,
                hovertemplate=[f'{task} / {model}<br>Stage {stage_idx + 1}: {y:.1f} steps<extra></extra>'
                               for (_, task, model), y in zip(task_model_pairs, y_vals)],
            ))

        if model_to_marker:
            bar_totals = [sum(mean_durations[(model, s)][t_idx] for s in range(max_stages))
                          for t_idx, _, model in task_model_pairs]
            for j, (_, _, model) in enumerate(task_model_pairs):
                if model in model_to_marker and bar_totals[j] > 0:
                    fig.add_trace(model_marker(j, bar_totals[j] + max(bar_totals) * 0.02 + 1,
                                               model_to_marker[model], size=7))

        shapes, annotations = group_decorations(unique_tasks, range(0, n_bars, len(unique_models)), n_bars, fontsize)
        fig.update_layout(
            barmode='stack',
            shapes=shapes,
            annotations=annotations,
            xaxis=dict(
                range=[-0.5, n_bars - 0.5],
                showticklabels=False,
                showgrid=False,
            ),
            yaxis=dict(title='Average Timesteps', gridcolor='lightgray'),
            legend=dict(title='Stage Step', orientation='h', y=-0.55, x=0.5, xanchor='center'),
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(b=220, t=50, l=60, r=20),
            height=500,
        )
        if title:
            fig.update_layout(title=dict(text=title, font=dict(size=fontsize + 2)))
        return fig
    except Exception as e:
        import streamlit as st
        st.error(f"Error plotting average timesteps: {e}")
        return go.Figure()
