"""Export experiment reports."""

from __future__ import annotations

import io
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from tooling.realm_viewer.columns import clean_perturbation, parse_list, timestep_column
from tooling.realm_viewer.plots.bar_charts import (
    mean_by_task_and_model,
    model_series,
    plot_grouped_bars_with_symbols,
)
from tooling.realm_viewer.plots.bayesian_violin import plot_bayesian_violin, success_counts
from tooling.realm_viewer.plots.legend import plot_model_legend
from tooling.realm_viewer.plots.stage_analysis import (
    plot_stage_frequency,
    plot_stage_frequency_per_task,
)
from tooling.realm_viewer.plots.timeline import plot_task_progression_timesteps_per_task


class ReportMetric(NamedTuple):
    column: str
    title: str
    ylabel: str
    bayesian: bool = False  # success-rate violins instead of mean bars


METRICS = (
    ReportMetric('binary_SR', 'Success Rate', 'Success Rate', bayesian=True),
    ReportMetric('task_progression', 'Task Progression', 'Task Progression'),
    ReportMetric('completion_time', 'Time to Completion', 'Average Completion Time'),
    ReportMetric('joint_vel_var', 'Joint Velocity Variance', 'Mean Variance'),
    ReportMetric('joint_acc_var', 'Joint Acceleration Variance', 'Mean Variance'),
    ReportMetric('joint_jerk', 'Joint Jerk', 'Mean Jerk'),
    ReportMetric('cart_jerk', 'Cartesian Jerk', 'Mean Jerk'),
    ReportMetric('joint_path_length', 'Joint Path Length', 'Mean Path Length'),
    ReportMetric('cart_path_length', 'Cartesian Path Length', 'Mean Path Length'),
    ReportMetric('collisions_env', 'Environment Collisions', 'Count'),
    ReportMetric('object_drops', 'Object Drops', 'Count'),
)
STAGE_PLOTS = (
    (plot_stage_frequency, 'Failure Stage Frequency'),
    (plot_stage_frequency_per_task, 'Failure Stage Frequency per Task'),
    (plot_task_progression_timesteps_per_task, 'Stage Timesteps per Task'),
)


def _completion_time(row, column):
    """The last stage-completion step of a successful rollout, else NaN."""
    if row.get('task_progression') != 1:
        return np.nan
    try:
        timesteps = parse_list(row[column])
        return timesteps[-1] if isinstance(timesteps, list) and len(timesteps) > 0 else np.nan
    except Exception:
        return np.nan


def prepare_report_data(df):
    df = df.copy()
    column = timestep_column(df)
    if column:
        df['completion_time'] = df.apply(_completion_time, axis=1, column=column)
    if 'perturbation' in df.columns:
        df['clean_pert'] = df['perturbation'].apply(clean_perturbation)
    return df


def _draw_metric(ax, rows, metric, title, model_to_marker, model_to_color):
    if metric.bayesian:
        stats = success_counts(rows)
        if not stats.empty:
            labels, colors, symbols, model_names = model_series(stats, 'task', model_to_color, model_to_marker)
            plot_bayesian_violin(ax, labels, stats['sum'].tolist(), (stats['count'] - stats['sum']).tolist(), colors, symbols=symbols, model_names=model_names, model_colors=model_to_color, title=title, fontsize=14)
        return
    if rows[metric.column].notna().any():
        stats = mean_by_task_and_model(rows, metric.column)
        labels, colors, symbols, model_names = model_series(stats, 'task', model_to_color, model_to_marker)
        plot_grouped_bars_with_symbols(ax, labels, stats[metric.column].tolist(), colors, symbols, model_names, model_colors=model_to_color, ylabel=metric.ylabel, title=title, fontsize=10)


def generate_comprehensive_report(df_full, model_to_marker, model_to_color):
    df_report = prepare_report_data(df_full)
    available_perts = sorted(df_report['clean_pert'].unique()) if 'clean_pert' in df_report.columns else []

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:

        def page(draw, require_data=False):
            """One plot over the model legend; with ``require_data`` only saved when the plot drew something."""
            fig, (ax, ax_leg) = plt.subplots(2, 1, figsize=(12, 8.5), gridspec_kw={'height_ratios': [7, 1]})
            draw(ax)
            if not require_data or ax.has_data():
                plot_model_legend(ax_leg, model_to_marker, model_to_color)
                pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

        fig = plt.figure(figsize=(11, 8.5))
        plt.axis('off')
        plt.text(0.5, 0.6, "REALM Toolkit: Comprehensive Experiment Report", ha='center', va='center', fontsize=24, fontweight='bold')
        plt.text(0.5, 0.4, f"Generated for {len(df_report)} trials across {len(available_perts)} perturbations", ha='center', va='center', fontsize=16)
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 2))
        plot_model_legend(ax, model_to_marker, model_to_color)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        for metric in METRICS:
            if metric.column not in df_report.columns and not metric.bayesian:
                continue
            page(lambda ax: _draw_metric(ax, df_report, metric, f"{metric.title} (All Perturbations)",
                                         model_to_marker, model_to_color))
            for pert in available_perts:
                page(lambda ax: _draw_metric(ax, df_report[df_report['clean_pert'] == pert], metric,
                                             f"{metric.title} - {pert}", model_to_marker, model_to_color),
                     require_data=True)

        for plot, title in STAGE_PLOTS:
            page(lambda ax: plot(df_report, ax, model_to_marker=model_to_marker, model_to_color=model_to_color,
                                 title=f"{title} (All Perturbations)"))
            for pert in available_perts:
                pert_df = df_report[df_report['clean_pert'] == pert]
                if not pert_df.empty:
                    page(lambda ax: plot(pert_df, ax, model_to_marker=model_to_marker,
                                         model_to_color=model_to_color, title=f"{title} - {pert}"))

    buffer.seek(0)
    return buffer
