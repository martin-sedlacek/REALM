"""Every relative link and anchor in README.md, AGENTS.md, CLAUDE.md, CONTRIBUTING.md and wiki/ resolves.

Run ``uv run python tooling/docs/check_links.py`` for the list of broken links.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location("check_links", ROOT / "tooling/docs/check_links.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_broken_links():
    problems = _checker().broken_links(ROOT)
    assert problems == [], "\n".join(f"{p}:{n}: {t} ({why})" for p, n, t, why in problems)


def test_slug_follows_github():
    slug = _checker().slug
    assert slug("Newton + OVRTX twin matrix (2026-11-15, `1f5bc21`)") == "newton--ovrtx-twin-matrix-2026-11-15-1f5bc21"
    assert slug("Parallel waves (`--num_envs > 1`)") == "parallel-waves---num_envs--1"
    assert slug("Fixed sensor resolutions (2.5.4)") == "fixed-sensor-resolutions-254"


def test_detects_a_broken_anchor(tmp_path):
    checker = _checker()
    (tmp_path / "wiki").mkdir()
    (tmp_path / "wiki" / "A.md").write_text("# A\n\n## Real heading\n\n[ok](#real-heading) [bad](B.md#x) [gone](C.md)\n"
                                            "```\n[ignored](D.md)\n```\n")
    (tmp_path / "wiki" / "B.md").write_text("# B\n<a id=\"y\"></a>\n")
    problems = checker.broken_links(tmp_path)
    assert [(t, why) for _, _, t, why in problems] == [("B.md#x", "missing anchor"), ("C.md", "missing file")]
