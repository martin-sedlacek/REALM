"""Perturbation gallery (tooling/gallery): every cell listed, examples are evaluation rollouts, plan diffs, pages."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tooling" / "gallery"))

import build_html  # noqa: E402
import cells  # noqa: E402

from realm.config.shared import DROID_SUITE  # noqa: E402
from realm.environments.planner import build_plan, default_background  # noqa: E402
from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS  # noqa: E402
from tests._sweeps import cases  # noqa: E402

SEED = 1234


def cfg(task):
    return f"{DROID_SUITE}/{task}/default.yaml"


def test_every_kind_and_task_is_a_cell_or_parked():
    assert cells.kinds() == SUPPORTED_PERTURBATIONS and len(cells.kinds()) == 17
    render, parked = cells.tasks()
    assert sorted(render + parked) == sorted(SUPPORTED_TASKS) and parked == []      # DROID runs the drawers (R1.7)
    manifest = cells.manifest(commit="abc")
    assert len(manifest["tasks"]) * len(manifest["kinds"]) == 170 and manifest["commit"] == "abc"


def test_examples_are_the_evaluations_rollouts(catalog):
    "Example k is rollout run_id of the 8-env waves evaluate() plans from one seeded generator."
    sel = cells.select_examples(cfg("rotate_mug"), "V-SC", seed=SEED, catalog=catalog)
    assert [e["run_id"] for e in sel["examples"]] == [0, 1, 2, 3, 4] and sel["distinct"] >= 5
    plan = build_plan(cfg("rotate_mug"), "V-SC", 8, np.random.default_rng(SEED), run_ids=list(range(8)),
                      catalog=catalog, robot="DROID", seed=SEED)
    for spec in plan.env_specs:
        spec.extras.setdefault("background", default_background(cfg("rotate_mug")))
    for example in sel["examples"]:
        assert cells.spec_dict(example["spec"]) == cells.spec_dict(plan.env_specs[example["run_id"]])
    hashes = {cells.plan_hash(cells.spec_dict(e["spec"])) for e in sel["examples"]}
    assert len(hashes) == 5


def test_few_outcomes_repeat_and_say_so(catalog):
    sel = cells.select_examples(cfg("rotate_mug"), "Default", seed=SEED, catalog=catalog)
    assert sel["distinct"] == 1 and [e["repeat_of"] for e in sel["examples"]] == [None, 0, 0, 0, 0]
    sel = cells.select_examples(cfg("rotate_mug"), "S-PROP", seed=SEED, catalog=catalog)
    picked = [e for e in sel["examples"] if e["repeat_of"] is None]
    assert len(picked) == 3 and len({e["spec"].instruction for e in picked}) == 3
    assert len(sel["examples"]) == 5 and sum(e["repeat_of"] is not None for e in sel["examples"]) == 2
    assert all(e["repeat_of"] is None or e["repeat_of"] < e["index"]
               for e in sel["examples"] if "index" in e)


def test_refusal_is_a_verdict_with_its_reason(catalog):
    record, selection = cells.plan_cell(cfg("push_switch"), "SB-NOUN", seed=SEED, catalog=catalog)
    assert selection is None and record["status"] == "refused" and record["declared"]
    assert "SB-NOUN" in record["reason"]
    record, selection = cells.plan_cell(cfg("no_such_task"), "Default", seed=SEED, catalog=catalog)
    assert record["status"] == "refused" and not record["declared"] and "FileNotFoundError" in record["reason"]


@pytest.mark.parametrize("kind, expect, language", [
    ("Default", r"no change against Default", False),
    ("V-AUG", r"image filter: sigma=", False),
    ("V-VIEW", r"camera external_0: moved [\d.]+ cm, turned", False),
    ("V-SC", r"added 3: distractor_3 = ", False),
    ("V-LIGHT", r"light \w+ \(dome\): intensity .* colour", False),
    ("S-PROP", r"instruction only", True),
    ("B-HOBJ", r"mug: hidden physics mass_scale=", False),
    ("SB-NOUN", r"mug: role main -> distractor", True),
    ("SB-VRB", r"task type: rotate -> ", True),
    ("VB-POSE", r"mug: moved dx=", False),
    ("VB-MOBJ", r"mug: size x", False),
    ("VSB-NOBJ", r"mug: model .* -> ", True),
    ("V-BG", r"background: hdri:twin__rotate_mug -> room:", False),
])
@pytest.mark.sweep(*cases(kind=["Default", "V-AUG", "S-PROP", "B-HOBJ", "SB-NOUN", "VB-POSE", "VSB-NOBJ"]))
def test_change_lines_come_from_the_plan(catalog, kind, expect, language):
    record, _ = cells.plan_cell(cfg("rotate_mug"), kind, seed=SEED, catalog=catalog)
    example = record["examples"][0]
    assert re.search(expect, "\n".join(example["changes"])), example["changes"]
    assert example["instruction_changed"] == language
    assert len(example["plan_hash"]) == 16 and example["wave"] * 8 + example["env"] == example["run_id"]


@pytest.mark.slow
def test_every_cell_plans_or_refuses(catalog):
    "The whole matrix on the host: 161 planned cells with 5 examples each and the 9 declared refusals."
    statuses = {}
    for task in cells.tasks()[0]:
        for kind in cells.kinds():
            record, _ = cells.plan_cell(cfg(task), kind, seed=SEED, catalog=catalog)
            statuses[task, kind] = record["status"]
            if record["status"] == "planned":
                assert len(record["examples"]) == 5 and all(e["changes"] for e in record["examples"])
    refused = sorted(k for k, s in statuses.items() if s == "refused")
    drawers = [(t, k) for t in ("close_drawer", "open_drawer") for k in ("SB-VRB", "VB-MOBJ", "VSB-NOBJ")]
    assert refused == sorted(drawers + [("push_switch", "SB-NOUN"), ("push_switch", "SB-VRB"),
                                        ("push_switch", "VSB-NOBJ")]) and len(statuses) == 170


def test_unknown_field_is_still_reported():
    base = dict(task="t", task_type="pick", stage="s", init_joint_openness=None, objects=[], cameras=[], lights=[],
                image_aug=None, extras={}, robot={}, spawn_bbox={}, instruction="i", notes=[])
    assert cells.describe_changes(base, dict(base, new_field=3)) == ["new_field: None -> 3"]


def test_pages_show_every_cell_with_relative_links(tmp_path, catalog):
    manifest = cells.manifest(commit="abc1234", seed=SEED, name="t")
    cells.write_json(tmp_path / cells.MANIFEST, manifest)
    ok, _ = cells.plan_cell(cfg("rotate_mug"), "S-PROP", seed=SEED, catalog=catalog)
    for example in ok["examples"]:
        example["images"] = {c: f"img/rotate_mug/S-PROP/ex{example['index']}_{c}.jpg" for c in ("external_0", "wrist")}
        example["flags"] = ["off the support after the settle: mug (main)"] if example["index"] == 2 else []
    cells.write_json(tmp_path / "cells/rotate_mug__S-PROP.json", dict(ok, status="ok", task="rotate_mug", kind="S-PROP",
                                                                         thumb="img/rotate_mug/S-PROP/thumb.jpg", seed=SEED))
    refused, _ = cells.plan_cell(cfg("push_switch"), "SB-NOUN", seed=SEED, catalog=catalog)
    cells.write_json(tmp_path / "cells/push_switch__SB-NOUN.json", refused)
    cells.write_json(tmp_path / "cells/rotate_mug__V-SC.attempt", {})                       # died without a verdict
    cells.write_json(tmp_path / "cells/rotate_mug__V-BG.json", dict(status="crashed", reason="RuntimeError: <boom>"))
    cells.write_json(tmp_path / "cells/rotate_mug__V-AUG.json", dict(status="planned"))    # never finished

    summary = build_html.build(tmp_path)
    assert (summary["cells"], summary["ok"], summary["refused"], summary["crashed"], summary["parked"]) == (170, 1, 1, 3, 0)
    assert summary["pending"] == 170 - 5 and summary["flagged"] == 1
    index = (tmp_path / "index.html").read_text()
    for task in SUPPORTED_TASKS:
        assert task in index
    for kind in SUPPORTED_PERTURBATIONS:
        assert f"{kind}</th>" in index
    # one badge per cell plus one in the summary line
    assert index.count("badge parked") == 0 and index.count("badge crashed") == 4 and "1 flag" in index
    page = (tmp_path / "rotate_mug.html").read_text()
    assert page.count("<h2 id=") == 17 and "RuntimeError: &lt;boom&gt;" in page and "left no verdict" in page
    assert build_html.esc(ok["examples"][0]["instruction"]) in page and "Default: rotate the mug" in page
    assert "rollout 0 (wave 0, env 0)" in page and ok["examples"][0]["plan_hash"] in page
    for text in [index, page]:   # opens from a copied folder: no absolute or remote reference
        refs = re.findall(r"(?:href|src)=\"([^\"]*)\"", text)
        assert refs and not [r for r in refs if r.startswith(("/", "http", "file:")) or ".." in r]
    assert json.loads((tmp_path / cells.MANIFEST).read_text())["kinds"] == SUPPORTED_PERTURBATIONS
