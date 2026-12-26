"""The simulation presets this tree carries (``realm/config/engines.yaml``); Isaac Lab builds each one's physics."""
from __future__ import annotations

from pathlib import Path

from realm.config.io import load_yaml

ENGINES = Path(__file__).resolve().parents[1] / "config" / "engines.yaml"


def presets() -> dict:
    "``name -> None`` of every carried preset, in registry order."
    data = load_yaml(ENGINES.read_text()) or {}
    listed = data.get("presets")
    if not isinstance(listed, dict) or not listed or any(entry is not None for entry in listed.values()):
        raise ValueError(f"{ENGINES}: presets maps each carried preset to null")
    return dict(listed)
