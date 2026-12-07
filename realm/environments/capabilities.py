"""Explicit task/embodiment compatibility; unavailable cells never run as inevitable failures."""

from __future__ import annotations


class UnsupportedCell(NotImplementedError):
    """A physically inapplicable cell, with a stable, reviewable reason."""
