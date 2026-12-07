"""Shared figure style for the campaign plots (curves.py)."""

from __future__ import annotations

TITLE_SIZE = 16
DPI = 180


def se_proportion(successes, count):
    """Wilson score interval (one standard error) of ``successes``/``count``, in percent: ``(low, high)``."""
    p = successes / count
    centre = (p + 0.5 / count) / (1 + 1 / count)
    radius = ((p * (1 - p) / count + 0.25 / count**2) ** 0.5) / (1 + 1 / count)
    return 100 * (centre - radius), 100 * (centre + radius)


def style_axes(ax, **labels):
    ax.set(**labels)
    ax.spines[["top", "right"]].set_visible(False)


def shared_legend(fig, ax, y=0, **kwargs):
    """One legend for the whole figure, from ``ax``'s lines, centred below the axes at height ``y``."""
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, y), **kwargs)


def save_fig(fig, path):
    """``path``.png and ``path``.pdf."""
    for suffix in ("png", "pdf"):
        fig.savefig(f"{path}.{suffix}", dpi=DPI, bbox_inches="tight")
