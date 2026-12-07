"""Write the static pages of a perturbation gallery from its cell files. Standard library only.

    python3 tooling/gallery/build_html.py tmp/gallery/<name>

Reads ``<dir>/gallery.json`` (tasks, parked tasks, kinds: ``cells.py manifest``) and ``<dir>/cells/*.json``
(``render.py``), writes ``<dir>/index.html`` (tasks x kinds, a thumbnail and a status per cell) and
``<dir>/<task>.html`` (per kind: the Default reference, then the examples with instruction, change lines
and reproduction ids). Plain HTML and inline CSS with relative links only: the directory can be copied
anywhere and opened from disk. Safe to run while jobs are still writing cells; run it again afterwards.

Cell status: ``ok`` (rendered), ``refused`` (the planner refused the cell; reason shown), ``crashed`` (an
attempt left a crash record, or no record at all), ``pending`` (never attempted), ``parked`` (task not
rendered in this configuration).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path

MANIFEST = "gallery.json"
STATUS_ORDER = ("ok", "refused", "crashed", "pending", "parked")

CSS = """
:root { --bg:#f6f6f4; --card:#fff; --ink:#1c1c1c; --dim:#666; --line:#d8d8d4; --ok:#2d7d46; --refused:#8a6d1a;
        --crashed:#b3261e; --pending:#777; --parked:#777; --flag:#b3261e; --hl:#fff3c4; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161616; --card:#222; --ink:#e8e8e6; --dim:#a0a0a0; --line:#3a3a3a; --ok:#6cc487; --refused:#d9b752;
          --crashed:#ff8a80; --pending:#999; --parked:#999; --flag:#ff8a80; --hl:#4a4014; } }
* { box-sizing: border-box; }
body { margin: 0; padding: 16px 20px 60px; background: var(--bg); color: var(--ink);
       font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size: 20px; margin: 0 0 6px; } h2 { font-size: 17px; margin: 28px 0 4px; padding-top: 10px; border-top: 2px solid var(--line); }
a { color: inherit; } code, .mono { font: 12px/1.35 ui-monospace, Menlo, Consolas, monospace; }
.meta { color: var(--dim); margin: 2px 0; } .meta b { color: var(--ink); font-weight: 600; }
.badge { display: inline-block; padding: 0 6px; border-radius: 3px; font-size: 12px; font-weight: 600; border: 1px solid currentColor; }
.ok { color: var(--ok); } .refused { color: var(--refused); } .crashed { color: var(--crashed); }
.pending { color: var(--pending); } .parked { color: var(--parked); } .flag { color: var(--flag); font-weight: 600; }
.wrap { overflow-x: auto; }
table.grid { border-collapse: collapse; margin-top: 12px; }
table.grid th, table.grid td { border: 1px solid var(--line); padding: 4px; vertical-align: top; text-align: center; background: var(--card); }
table.grid th { font-size: 12px; position: sticky; top: 0; z-index: 1; } table.grid th.task { text-align: left; min-width: 150px; position: sticky; left: 0; }
table.grid td { width: 124px; min-width: 124px; font-size: 11px; } table.grid td img { width: 114px; height: 64px; object-fit: cover; display: block; margin: 0 auto 2px; }
table.grid td .why { color: var(--dim); display: block; max-height: 4.2em; overflow: hidden; text-align: left; }
.nav { margin: 8px 0; } .nav a { margin-right: 10px; white-space: nowrap; }
.row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 4px; padding: 6px; width: 330px; }
.card.ref { border-style: dashed; } .card img { width: 100%; height: auto; display: block; margin-bottom: 3px; background: #000; }
.card .t { font-weight: 600; font-size: 12px; color: var(--dim); margin-bottom: 3px; }
.card .ins { font-weight: 600; margin: 4px 0 1px; } .card .ins.changed { background: var(--hl); padding: 1px 3px; }
.card .def { color: var(--dim); font-size: 12px; } .card ul { margin: 4px 0; padding-left: 16px; font-size: 12px; }
.card .notes { color: var(--dim); font-size: 11px; } .card .repro { color: var(--dim); margin-top: 4px; word-break: break-all; }
.box { background: var(--card); border: 1px solid var(--line); border-left: 4px solid currentColor; padding: 8px 10px; margin-top: 8px; max-width: 1000px; }
.box pre { white-space: pre-wrap; margin: 4px 0 0; color: var(--ink); }
"""


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def load(directory: Path) -> tuple:
    "(manifest, {(task, kind): cell record}) with the status every cell is shown under."
    manifest = json.loads((directory / MANIFEST).read_text())
    cells = {}
    for task in manifest["tasks"]:
        for kind in manifest["kinds"]:
            stem = directory / "cells" / f"{task}__{kind}"
            cell = None
            if stem.with_suffix(".json").exists():
                try:
                    cell = json.loads(stem.with_suffix(".json").read_text())
                except ValueError:
                    cell = dict(status="crashed", reason="unreadable cell file")
                if cell.get("status") not in ("ok", "refused", "crashed"):
                    cell = dict(cell, status="crashed", reason=f"cell file ends in status {cell.get('status')!r}")
            elif stem.with_suffix(".attempt").exists():
                cell = dict(status="crashed", reason="the render process left no verdict (killed, timed out or died in the "
                            "simulator)", log=f"logs/{task}__{kind}.log")
            cells[task, kind] = cell or dict(status="pending", reason="not run yet")
    for task in manifest.get("parked", []):
        for kind in manifest["kinds"]:
            cells[task, kind] = dict(status="parked", reason=manifest.get("parked_reason", "task parked"))
    return manifest, cells


def page(title: str, body: str) -> str:
    return (f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{esc(title)}</title>"
            f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n")


def badge(status: str) -> str:
    return f"<span class=\"badge {status}\">{status}</span>"


def flag_count(cell: dict) -> int:
    return sum(len(e.get("flags", [])) for e in cell.get("examples", []))


def status_counts(cells: dict) -> dict:
    return {s: sum(c["status"] == s for c in cells.values()) for s in STATUS_ORDER}


def flagged_cells(cells: dict) -> int:
    return sum(flag_count(c) > 0 for c in cells.values())


def header(manifest: dict) -> str:
    keys = ("name", "commit", "version", "suite", "engine", "collider_rules", "asset_root", "seed", "cameras")
    meta = " · ".join(f"{k.replace('_', ' ')} <b>{esc(manifest[k])}</b>" for k in keys if manifest.get(k) not in (None, ""))
    return (f"<p class=\"meta\">{meta}</p><p class=\"meta\">Every example is one rollout of "
            f"<code>--seed {esc(manifest.get('seed', '?'))} --num_envs {manifest.get('wave', 8)}</code>: the first "
            f"{manifest.get('examples', 5)} rollouts whose plans differ (looking at most {manifest.get('window', 32)} ahead); "
            f"a kind with fewer outcomes repeats, and says so. Images are the step-0 observation, after reset and warm-up. "
            f"Change lines are a field-by-field diff of the plan against the task's Default plan.</p>")


def index_page(manifest: dict, cells: dict, size_note: str) -> str:
    kinds = manifest["kinds"]
    counts = status_counts(cells)
    rows = []
    for task in manifest["tasks"] + manifest.get("parked", []):
        parked = task in manifest.get("parked", [])
        name = esc(task) if parked else f"<a href=\"{esc(task)}.html\">{esc(task)}</a>"
        tds = []
        for kind in kinds:
            cell = cells[task, kind]
            status = cell["status"]
            inner = badge(status)
            if status == "ok":
                thumb = f"<img src=\"{esc(cell['thumb'])}\" alt=\"\" loading=\"lazy\">" if cell.get("thumb") else ""
                extra = f"{cell.get('distinct', '?')} distinct"
                n = flag_count(cell)
                if n:
                    extra += f" · <span class=\"flag\">{n} flag{'s' if n > 1 else ''}</span>"
                inner = f"<a href=\"{esc(task)}.html#{esc(kind)}\">{thumb}</a>{inner}<br>{extra}"
            elif status != "parked":
                inner = (f"<a href=\"{esc(task)}.html#{esc(kind)}\">{inner}</a>"
                         f"<span class=\"why\" title=\"{esc(cell.get('reason', ''))}\">{esc(cell.get('reason', ''))}</span>")
            tds.append(f"<td>{inner}</td>")
        rows.append(f"<tr><th class=\"task\">{name}</th>{''.join(tds)}</tr>")
    head = "".join(f"<th>{i} {esc(k)}</th>" for i, k in enumerate(kinds))
    summary = " · ".join(f"{badge(s)} {counts[s]}" for s in STATUS_ORDER if counts[s])
    body = (f"<h1>REALM perturbation gallery</h1>{header(manifest)}"
            f"<p class=\"meta\">{len(cells)} cells: {summary} · cells with an automatic flag (blank image, object off its "
            f"support or moved more than 3 cm in the settle): <b>{flagged_cells(cells)}</b></p>"
            f"<div class=\"wrap\"><table class=\"grid\"><tr><th class=\"task\">task</th>{head}</tr>{''.join(rows)}</table></div>"
            f"<p class=\"meta\">{esc(size_note)} · pages written {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}</p>")
    return page("REALM perturbation gallery", body)


def images_html(images: dict) -> str:
    out = []
    for camera in ("external_0", "external_1", "wrist"):
        if camera in images:
            src = esc(images[camera])
            out.append(f"<a href=\"{src}\"><img src=\"{src}\" alt=\"{camera}\" title=\"{camera}\" loading=\"lazy\"></a>")
    return "".join(out)


def example_card(example: dict, default: dict, seed) -> str:
    title = f"example {example['index']}"
    if example.get("repeat_of") is not None:
        title += f" · same plan as example {example['repeat_of']} (no further outcome)"
    changed = example.get("instruction_changed")
    lines = "".join(f"<li>{esc(c)}</li>" for c in example.get("changes", []))
    flags = "".join(f"<li class=\"flag\">{esc(f)}</li>" for f in example.get("flags", []))
    notes = "".join(f"<div class=\"notes\">plan note: {esc(n)}</div>" for n in example.get("notes", []))
    task_type = (f" · scored as <b>{esc(example['task_type'])}</b>" if example.get("task_type") != default.get("task_type") else "")
    return (f"<div class=\"card\"><div class=\"t\">{esc(title)}</div>{images_html(example.get('images', {}))}"
            f"<div class=\"ins{' changed' if changed else ''}\">{esc(example['instruction'])}</div>"
            f"<div class=\"def\">Default: {esc(default['instruction'])}{'' if changed else ' (unchanged)'}{task_type}</div>"
            f"<ul>{lines}{flags}</ul>{notes}"
            f"<div class=\"repro mono\">seed {esc(seed)} · rollout {example['run_id']} (wave {example['wave']}, env {example['env']}) "
            f"· plan {esc(example['plan_hash'])}</div></div>")


def reference_card(reference, default: dict) -> str:
    if reference is None:
        return "<div class=\"card ref\"><div class=\"t\">Default reference</div><div class=\"def\">Default is not rendered yet.</div></div>"
    example = reference["examples"][0]
    return (f"<div class=\"card ref\"><div class=\"t\">Default reference</div>{images_html(example.get('images', {}))}"
            f"<div class=\"ins\">{esc(default.get('instruction', example['instruction']))}</div>"
            f"<div class=\"repro mono\">plan {esc(example['plan_hash'])}</div></div>")


def task_page(task: str, manifest: dict, cells: dict) -> str:
    kinds = manifest["kinds"]
    default_cell = cells.get((task, "Default"))
    reference = default_cell if default_cell and default_cell["status"] == "ok" else None
    nav = "".join(f"<a href=\"#{esc(k)}\">{esc(k)} <span class=\"{cells[task, k]['status']}\">●</span></a>" for k in kinds)
    sections = []
    for i, kind in enumerate(kinds):
        cell = cells[task, kind]
        status = cell["status"]
        head = f"<h2 id=\"{esc(kind)}\">{i} {esc(kind)} {badge(status)}</h2>"
        if status == "ok":
            default = cell["default"]
            info = (f"{cell.get('distinct', '?')} distinct plan(s) in the first {cell.get('planned', '?')} rollouts · "
                    f"{esc(cell.get('mode', ''))} · {flag_count(cell)} flag(s) · rendered in {cell.get('wall_s', '?')} s on "
                    f"{esc(cell.get('node', '?'))} (job {esc(cell.get('job', '?'))}) · <a href=\"{esc(cell.get('log', ''))}\">log</a>")
            cards = reference_card(reference, default) + "".join(
                example_card(e, default, cell.get("seed", manifest.get("seed"))) for e in cell["examples"])
            sections.append(f"{head}<p class=\"meta\">{info}</p><div class=\"row\">{cards}</div>")
        else:
            log = f" · <a href=\"{esc(cell['log'])}\">log</a>" if cell.get("log") and status == "crashed" else ""
            plans = ""
            if status == "crashed" and cell.get("examples"):   # the plan exists even though the render died
                plans = "<pre>" + esc("\n".join(
                    f"example {e['index']} (rollout {e['run_id']}, plan {e['plan_hash']}): {e['instruction']}\n    "
                    + "\n    ".join(e.get("changes", [])) for e in cell["examples"])) + "</pre>"
            sections.append(f"{head}<div class=\"box {status}\"><b>{status}</b>: <span class=\"mono\">{esc(cell.get('reason', ''))}</span>{log}{plans}</div>")
    body = (f"<p class=\"meta\"><a href=\"index.html\">← index</a></p><h1>{esc(task)}</h1>{header(manifest)}"
            f"<div class=\"nav\">{nav}</div>{''.join(sections)}")
    return page(f"{task} · REALM perturbation gallery", body)


def directory_size(directory: Path, skip=("jobs",)) -> tuple:
    "(bytes, files) of what a viewer needs: everything but the job logs and the generated suite copies."
    total = files = 0
    for root, dirs, names in os.walk(directory):
        if Path(root) == directory:
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith("suite_")]
        for name in names:
            total += (Path(root) / name).stat().st_size
            files += 1
    return total, files


def write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build(directory: Path) -> dict:
    manifest, cells = load(directory)
    for task in manifest["tasks"]:
        write(directory / f"{task}.html", task_page(task, manifest, cells))
    size, files = directory_size(directory)
    write(directory / "index.html", index_page(manifest, cells, f"gallery size {size / 1e6:.1f} MB in {files} files (without jobs/ and suite_*/)"))
    return dict(directory=str(directory), cells=len(cells), **status_counts(cells), flagged=flagged_cells(cells),
                size_mb=round(size / 1e6, 1), files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print("GALLERY " + json.dumps(build(args.directory)), flush=True)


if __name__ == "__main__":
    main()
