"""Plotly pieces shared by the plots: model markers and the grouped x-axis (one group per task or perturbation)."""

from __future__ import annotations

import plotly.graph_objects as go

# Matplotlib marker codes (the dashboard's model markers) to Plotly symbols.
_MARKER_MAP = {
    'o': 'circle',
    's': 'square',
    '^': 'triangle-up',
    'v': 'triangle-down',
    '<': 'triangle-left',
    '>': 'triangle-right',
    'D': 'diamond',
    'P': 'cross',
    'X': 'x',
    '*': 'star',
}
VIOLIN_HALF_WIDTH = 0.325
MEAN_TICK_HALF_WIDTH = 0.105
# Density below this fraction of the peak is cut from a violin's outline.
VIOLIN_DENSITY_FLOOR = 0.0001


def mpl_marker_to_plotly(marker):
    return _MARKER_MAP.get(marker, 'circle')


def model_marker(x, y, marker, size=8):
    """A black model marker above a bar or violin."""
    return go.Scatter(x=[x], y=[y], mode='markers',
                      marker=dict(symbol=mpl_marker_to_plotly(marker), color='black', size=size),
                      showlegend=False, hoverinfo='skip')


def group_separator(x, top=1, yref='paper'):
    return dict(type='line', x0=x, x1=x, y0=0, y1=top, line=dict(color='gray', width=0.8, dash='dash'),
                xref='x', yref=yref)


def group_label(x, text, y, fontsize):
    """A group name below the x axis, rotated like a tick label."""
    return dict(x=x, y=y, xref='x', yref='paper', text=text, showarrow=False, textangle=-45,
                font=dict(size=max(8, fontsize - 2)), xanchor='right', yanchor='top')


def group_decorations(names, starts, total, fontsize, label_y=-0.12, top=1, yref='paper'):
    """Separators between consecutive groups and centred group labels.

    Group ``i`` spans x positions ``starts[i]`` up to the next start (the last one up to ``total``).
    """
    shapes, annotations = [], []
    for i, (name, start) in enumerate(zip(names, starts)):
        end = starts[i + 1] if i + 1 < len(starts) else total
        if i > 0:
            shapes.append(group_separator(float(start) - 0.5, top, yref))
        annotations.append(group_label(float(start + (end - start - 1) / 2), name, label_y, fontsize))
    return shapes, annotations


def first_indices(names):
    """Distinct ``names`` in order of appearance and the index of each first appearance."""
    seen = {}
    for index, name in enumerate(names):
        seen.setdefault(name, index)
    return list(seen), list(seen.values())


def label_group(label):
    """The group part of a ``"<group> - <model>"`` label."""
    return label.split(' - ')[0]
