"""Check the relative links and anchors of the Markdown docs (README.md, AGENTS.md, CLAUDE.md, wiki/).

    uv run python tooling/docs/check_links.py            # prints every broken link; exit 1 if any

A link is broken when its file does not exist, or when it names an anchor that the target page does not
define. Anchors follow GitHub's rule (lowercase; punctuation other than ``-`` and ``_`` dropped; spaces become
``-``; a repeated heading gets ``-1``, ``-2``) plus explicit ``<a id="...">`` / ``<a name="...">``. External
links (``http``, ``https``, ``mailto``) are not fetched. Fenced code blocks and inline code are ignored.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = ("README.md", "AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md")
DOC_DIRS = ("wiki",)

_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_MD_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_HTML_LINK = re.compile(r"<(?:a|img)\s[^>]*?(?:href|src)=\"([^\"]+)\"", re.IGNORECASE)
_HTML_ANCHOR = re.compile(r"<a\s[^>]*?(?:id|name)=\"([^\"]+)\"", re.IGNORECASE)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def doc_files(root: Path = ROOT):
    "The Markdown files the check covers, sorted."
    files = [root / p for p in PAGES if (root / p).exists()]
    for d in DOC_DIRS:
        files += sorted((root / d).rglob("*.md"))
    return files


def _prose_lines(text: str):
    "(line number, line) outside fenced code blocks."
    fenced = False
    for number, line in enumerate(text.splitlines(), 1):
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            yield number, line


def slug(heading: str) -> str:
    "GitHub's anchor for a heading's text (before de-duplication)."
    text = re.sub(r"<[^>]+>", "", heading)                     # inline HTML
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)    # links keep their text
    text = text.replace("`", "").strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(path: Path) -> set:
    "Every anchor a page defines: heading slugs (de-duplicated as GitHub does) and explicit HTML ids."
    seen: dict = {}
    out = set()
    for _, line in _prose_lines(path.read_text(encoding="utf-8")):
        for name in _HTML_ANCHOR.findall(line):
            out.add(name)
        m = _HEADING.match(line)
        if m:
            base = slug(m.group(2))
            n = seen.get(base, 0)
            seen[base] = n + 1
            out.add(base if n == 0 else f"{base}-{n}")
    return out


def links(path: Path):
    "(line number, target) of every relative link in a page."
    for number, line in _prose_lines(path.read_text(encoding="utf-8")):
        line = _INLINE_CODE.sub("", line)
        for target in _MD_LINK.findall(line) + _HTML_LINK.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
                continue
            yield number, target


def broken_links(root: Path = ROOT):
    "``[(page, line, target, reason)]`` for every broken relative link or anchor."
    cache: dict = {}
    problems = []
    for page in doc_files(root):
        for number, target in links(page):
            file_part, _, anchor = target.partition("#")
            dest = page if not file_part else (page.parent / file_part).resolve()
            if not dest.exists():
                problems.append((page.relative_to(root), number, target, "missing file"))
                continue
            if anchor and dest.suffix == ".md":
                if dest not in cache:
                    cache[dest] = anchors(dest)
                if anchor not in cache[dest]:
                    problems.append((page.relative_to(root), number, target, "missing anchor"))
    return problems


def main() -> int:
    problems = broken_links()
    for page, number, target, reason in problems:
        print(f"{page}:{number}: {target} ({reason})")
    pages = len(doc_files())
    print(f"{len(problems)} broken link(s) in {pages} page(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
