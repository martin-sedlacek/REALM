"""The generated reference tables (wiki/CLI-Reference.md, Environment-Variables.md, Result-Columns.md) match the code.

When this fails, run ``uv run python tooling/docs/reference_tables.py`` and commit the pages; a new CLI flag or
report column also needs a description in that script (``FLAG_HELP`` / ``COLUMN_HELP``) when the code has none.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tables():
    spec = importlib.util.spec_from_file_location("reference_tables", ROOT / "tooling/docs/reference_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_flag_has_a_description():
    assert _tables().missing_flag_help() == []


def test_every_result_column_has_a_description():
    assert _tables().missing_column_help() == []


def test_reference_pages_are_current():
    stale = _tables().stale_pages(ROOT / "wiki")
    assert stale == [], f"stale generated tables in {stale}: run tooling/docs/reference_tables.py"


def test_update_replaces_only_the_named_block():
    tables = _tables()
    text = "intro\n<!-- BEGIN GENERATED: perf-switches -->\nSTALE-BODY\n<!-- END GENERATED: perf-switches -->\noutro\n"
    out = tables.update(text, ["perf-switches"])
    assert out.startswith("intro\n<!-- BEGIN GENERATED: perf-switches -->\n| Switch |")
    assert out.endswith("<!-- END GENERATED: perf-switches -->\noutro\n")
    assert "STALE-BODY" not in out
