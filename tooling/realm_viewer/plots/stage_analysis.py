from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from ._common import group_decorations, model_marker

# Excluded from the per-task stage plots; the dashboard captions say so.
PER_TASK_EXCLUDED_PERTURBATION = 'SB-VRB'


def simplify_stage(stage):
    """``"Success"`` or the capitalised first word of the failure stage (``"grasp_large|x"`` -> ``"Grasp"``)."""
    stage = str(stage)
    return 'Success' if stage.lower() == 'success' else stage.split('|')[0].strip().split('_')[0].capitalize()


def without_per_task_excluded(df):
    if 'perturbation' not in df.columns:
        return df.copy()
    return df[~df['perturbation'].astype(str).str.contains(PER_TASK_EXCLUDED_PERTURBATION)].copy()


def get_stage_progression_and_colors(df_plot):
    """Mean task progression per stage, stages ordered by it (Success last), and stage colors:
    failure stages on a red scale by progression, Success light green."""
    stage_progression = df_plot.groupby('simplified_stage')['task_progression'].mean().sort_values()
    ordered_labels = [l for l in stage_progression.index if l != 'Success']
    if 'Success' in stage_progression.index:
        ordered_labels.append('Success')

    success_tp = stage_progression.get('Success', 1.0)
    failure_tps = [tp for tp in sorted(stage_progression.unique()) if tp != success_tp]
    cmap = plt.get_cmap('Reds')
    tp_to_color = {tp: mcolors.to_hex(cmap((i + 1) / (len(failure_tps) + 1))) for i, tp in enumerate(failure_tps)}

    color_dict = {'Success': 'lightgreen'}
    for stage in ordered_labels:
        if stage != 'Success':
            color_dict[stage] = tp_to_color.get(stage_progression[stage], 'darkred')
    return stage_progression, ordered_labels, color_dict


def _stage_shares(rows, stages):
    counts = rows['simplified_stage'].value_counts()
    return [counts.get(stage, 0) / len(rows) for stage in stages]


def plot_stage_frequency(df, model_to_marker=None, model_to_color=None, title=None, fontsize=12):
    """Per model, the share of rollouts ending in each stage, averaged over tasks with equal weight."""
    if df is None or df.empty or 'stage' not in df.columns or 'task_progression' not in df.columns:
        return go.Figure()

    df_plot = df.copy()
    df_plot['simplified_stage'] = df_plot['stage'].apply(simplify_stage)
    _, ordered_labels, color_dict = get_stage_progression_and_colors(df_plot)
    # Always show a "Reach" column, even when no reach failures are present in this data.
    if 'Reach' not in ordered_labels:
        ordered_labels.insert(0, 'Reach')
        color_dict['Reach'] = mcolors.to_hex(plt.get_cmap('Reds')(0.25))

    unique_models = sorted(df_plot['model'].unique()) if 'model' in df_plot.columns else ['Unknown']
    n_models = len(unique_models)
    bar_width = 0.8 / n_models
    x_base = np.arange(len(ordered_labels))
    unique_tasks = sorted(df_plot['task'].unique()) if 'task' in df_plot.columns else []

    fig = go.Figure(layout=dict(title=dict(text='')))
    for i, model in enumerate(unique_models):
        model_df = df_plot[df_plot['model'] == model]
        pooled = _stage_shares(model_df, ordered_labels) if len(model_df) else [0] * len(ordered_labels)
        if unique_tasks:
            per_task = [_stage_shares(cell, ordered_labels)
                        for cell in (model_df[model_df['task'] == task] for task in unique_tasks) if len(cell)]
            proportions = list(np.mean(per_task, axis=0)) if per_task else [0.0] * len(ordered_labels)
        else:
            proportions = pooled

        # Sanity-check printout: macro-averaged vs pooled proportions.
        print(f"\n[stage_frequency] model={model}  tasks_averaged={len(per_task) if unique_tasks else 'N/A'}")
        print(f"  {'Stage':<16}  {'Macro-avg':>10}  {'Pooled':>10}  {'Δ':>8}")
        for l, m_p, p_p in zip(ordered_labels, proportions, pooled):
            print(f"  {l:<16}  {m_p:>10.4f}  {p_p:>10.4f}  {m_p - p_p:>+8.4f}")

        x_pos = (x_base + (i - (n_models - 1) / 2) * bar_width).tolist()
        fig.add_trace(go.Bar(
            x=x_pos,
            y=proportions,
            name=model,
            marker_color=[color_dict[label] for label in ordered_labels],
            marker_line_width=0,
            width=bar_width,
            showlegend=False,
            opacity=0.8,
            hovertemplate=[f'{model} / {label}<br>Macro-avg proportion: {p:.3f}<extra></extra>'
                           for label, p in zip(ordered_labels, proportions)],
        ))
        if model_to_marker and model in model_to_marker:
            for x, p in zip(x_pos, proportions):
                if p > 0:
                    fig.add_trace(model_marker(x, p + 0.025, model_to_marker[model], size=7))

    fig.update_layout(
        barmode='group',
        xaxis=dict(
            tickvals=x_base.tolist(),
            ticktext=ordered_labels,
            tickangle=-45,
            showgrid=False,
        ),
        yaxis=dict(range=[0, 1.1], title='Frequency (Proportion)', gridcolor='lightgray'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(b=120, t=50, l=60, r=20),
        height=420,
        annotations=[dict(
            x=0.5, y=-0.28,
            xref='paper', yref='paper',
            text='Each task is weighted equally. Bar heights are the mean of per-task stage proportions, '
                 'not a pooled proportion across all trials.',
            showarrow=False,
            font=dict(size=10, color='gray'),
            xanchor='center',
            yanchor='top',
        )],
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=fontsize + 2)))
    return fig


def plot_stage_frequency_per_task(df, model_to_marker=None, model_to_color=None, title=None, fontsize=12):
    """One bar per (task, model), stacked by the share of rollouts ending in each stage."""
    if df is None or df.empty or 'stage' not in df.columns or 'task' not in df.columns or 'task_progression' not in df.columns:
        return go.Figure()
    df_plot = without_per_task_excluded(df)
    if df_plot.empty:
        return go.Figure()

    df_plot['simplified_stage'] = df_plot['stage'].apply(simplify_stage)
    _, ordered_stages, color_dict = get_stage_progression_and_colors(df_plot)
    unique_models = sorted(df_plot['model'].unique()) if 'model' in df_plot.columns else ['Unknown']
    unique_tasks = sorted(df_plot['task'].unique())
    task_model_pairs = [(task, model) for task in unique_tasks for model in unique_models]
    n_bars = len(task_model_pairs)

    cells = [df_plot[(df_plot['model'] == model) & (df_plot['task'] == task)] for task, model in task_model_pairs]
    shares = [_stage_shares(cell, ordered_stages) if len(cell) else [0.0] * len(ordered_stages) for cell in cells]
    proportions_by_stage = {stage: [bar[s] for bar in shares] for s, stage in enumerate(ordered_stages)}

    fig = go.Figure(layout=dict(title=dict(text='')))
    for stage in ordered_stages:
        fig.add_trace(go.Bar(
            x=list(range(n_bars)),
            y=proportions_by_stage[stage],
            name=stage,
            marker_color=color_dict[stage],
            marker_line_width=0,
            opacity=0.8,
            hovertemplate=[f'{task} / {model}<br>{stage}: {p:.3f}<extra></extra>'
                           for (task, model), p in zip(task_model_pairs, proportions_by_stage[stage])],
        ))
    if model_to_marker:
        for j, (_task, model) in enumerate(task_model_pairs):
            total = sum(proportions_by_stage[s][j] for s in ordered_stages)
            if model in model_to_marker and total > 0:
                fig.add_trace(model_marker(j, total + 0.025, model_to_marker[model], size=7))

    n_models = len(unique_models)
    shapes, annotations = group_decorations(unique_tasks, range(0, n_bars, n_models), n_bars, fontsize)
    fig.update_layout(
        barmode='stack',
        shapes=shapes,
        annotations=annotations,
        xaxis=dict(
            range=[-0.5, n_bars - 0.5],
            showticklabels=False,
            showgrid=False,
        ),
        yaxis=dict(range=[0, 1.15], title='Frequency', gridcolor='lightgray'),
        legend=dict(title='Stage', orientation='h', y=-0.55, x=0.5, xanchor='center'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(b=220, t=50, l=60, r=20),
        height=500,
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=fontsize + 2)))
    return fig
