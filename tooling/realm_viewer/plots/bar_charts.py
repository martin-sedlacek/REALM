import plotly.graph_objects as go
import streamlit as st

from ._common import first_indices, group_decorations, label_group, model_marker


def model_series(stats, group_col, model_to_color, model_to_marker):
    """``"<group> - <model>"`` labels, colors, markers and model names of per-(group, model) rows."""
    models = stats['model'].tolist()
    labels = [f"{group} - {model}" for group, model in zip(stats[group_col], models)]
    return labels, [model_to_color[m] for m in models], [model_to_marker[m] for m in models], models


def mean_by_task_and_model(df, metric_col):
    """Mean of ``metric_col`` per (task, model) over rows that have it, sorted by task then model."""
    rows = df[df[metric_col].notna()]
    return rows.groupby(['task', 'model'])[metric_col].mean().reset_index().sort_values(['task', 'model'])


def plot_grouped_bars_with_symbols(labels, values, colors, symbols=None, model_names=None, model_colors=None, title=None, ylabel=None, fontsize=12, hline=None, hline_label=None):
    fig = go.Figure(layout=dict(title=dict(text='')))
    fig.add_trace(go.Bar(
        x=list(range(len(labels))),
        y=values,
        marker_color=colors,
        marker_line_width=0,
        showlegend=False,
        hovertemplate=[f'{label}<br>{ylabel or "Value"}: {value:.3f}<extra></extra>'
                       for label, value in zip(labels, values)],
    ))

    max_val = max(values) if values else 1.0
    if symbols:
        offset = max_val * 0.04 if max_val > 0 else 0.05
        for i, (val, sym) in enumerate(zip(values, symbols)):
            if sym:
                fig.add_trace(model_marker(i, val + offset, sym))

    groups, starts = first_indices([label_group(label) for label in labels])
    shapes, annotations = group_decorations(groups, starts, len(labels), fontsize)
    if hline is not None:
        shapes.insert(0, dict(type='line', x0=-0.5, x1=len(labels) - 0.5, y0=hline, y1=hline,
                              line=dict(color='gray', dash='dash', width=1.5), xref='x', yref='y'))
        if hline_label:
            annotations.insert(0, dict(x=len(labels) - 0.6, y=hline, xref='x', yref='y', text=hline_label,
                                       showarrow=False, xanchor='right', font=dict(size=max(8, fontsize - 4))))
        max_val = max(max_val, hline)

    layout = dict(
        yaxis=dict(title=ylabel, title_font=dict(size=fontsize), gridcolor='lightgray', range=[0, max(1.1, max_val + 0.15)]),
        xaxis=dict(showticklabels=False, showgrid=False, range=[-0.5, len(labels) - 0.5]),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(b=150, t=50, l=60, r=20),
        height=420,
        shapes=shapes,
        annotations=annotations,
    )
    if title:
        layout['title'] = dict(text=title, font=dict(size=fontsize + 2))
    fig.update_layout(**layout)
    return fig


def render_metric_bar_chart(df, metric_col, title, ylabel, model_to_marker, model_to_color, color=None, hline=None, hline_label=None):
    if metric_col not in df.columns:
        st.info(f"Column '{metric_col}' not found in data.")
        return
    try:
        if df[metric_col].notna().sum() == 0:
            st.info(f"No data available for metric '{metric_col}'.")
            return
        stats = mean_by_task_and_model(df, metric_col)
        colors = model_to_color or {model: color or 'gold' for model in stats['model']}
        labels, colors, symbols, model_names = model_series(stats, 'task', colors, model_to_marker)
        fig = plot_grouped_bars_with_symbols(labels, stats[metric_col].tolist(), colors, symbols, model_names, model_colors=model_to_color, ylabel=ylabel, title=title, hline=hline, hline_label=hline_label)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error plotting {title}: {e}")
