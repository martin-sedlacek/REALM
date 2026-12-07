"""R7.2 / R7.3 host tests: the robot registry, the DROID cut tool (tooling/release/cut_droid.py) and its gates
(tooling/release/cut_gates.py) on a tree it writes under tmp/ (the plan golden is not re-pinned here)."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
import subprocess
import sys

import pytest

from realm.robots import registry
from tooling.release import cut_droid as C
from tooling.release import cut_gates as G

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/test_cut_droid"


# ------------------------------------------------------------------------------------------------
# the robot registry
# ------------------------------------------------------------------------------------------------
def test_this_tree_carries_the_shared_engine():
    from realm.robots.manipulators import ROBOTS

    assert registry.has_shared_engine() and registry.shared_profiles() is ROBOTS
    assert registry.is_shared_robot("G1D") and not registry.is_shared_robot("DROID")
    assert registry.shared_driver().__name__ == "realm.shared_eval"
    from realm.run_config import engine_of

    assert engine_of("YAM") == "shared" and engine_of("DROID_ee_control") == "droid"


def test_a_tree_without_the_shared_engine_runs_every_robot_on_droids(monkeypatch, tmp_path):
    engines = tmp_path / "engines.yaml"
    engines.write_text(C.ENGINES_CUT)
    monkeypatch.setattr(registry, "ENGINES", engines)
    registry._shared.cache_clear()
    try:
        assert not registry.has_shared_engine() and registry.shared_profiles() == {}
        assert not registry.is_shared_robot("G1D") and registry.shared_embodiments() == ((), ())
        with pytest.raises(ValueError, match="no shared engine"):
            registry.shared_driver()
    finally:
        registry._shared.cache_clear()


def test_presets_reach_a_solver_only_through_the_registry():
    "realm.sim.presets imports no solver module by name: Steel's preset is the registry's ``presets`` entry."
    from realm.sim import presets, solvers

    for node in ast.walk(ast.parse((ROOT / "realm/sim/presets.py").read_text())):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        assert not any("steel" in name for name in names), node.lineno
    assert "steel" not in (ROOT / "realm/sim/presets.py").read_text().lower()
    steel = dict(physics="newton_steel", renderer="ovrtx", solver="realm.sim.newton_steel",
                 settings="realm.sim.steel_settings", builder="realm.sim.steel_manager")
    assert registry.presets() == dict(newton=None, physx=None, smoke=None, steel=steel)
    assert registry.solver_presets() == dict(steel=steel) and solvers.physics() == ("newton_steel",)
    assert presets.PRESETS == presets.carried(registry.presets()) == presets.DEFINED_PRESETS
    assert presets.PRESET_NAMES == ("newton", "physx", "smoke", "steel")
    assert presets.NEWTON_PHYSICS == ("newton_mjwarp", "newton_vbd", "newton_steel")
    assert dict(presets.SHARED_PHYSICS_ALIASES, steel=None) == dict(
        physx="isaacsim_physx", isaacsim_physx="isaacsim_physx", newton="newton_mjwarp", newton_mjwarp="newton_mjwarp",
        steel=None, newton_steel="newton_steel")


def test_a_tree_whose_registry_lists_no_steel_carries_no_steel_preset(monkeypatch, tmp_path):
    import sys

    from realm.sim import presets, solvers

    engines = tmp_path / "engines.yaml"
    engines.write_text(C.ENGINES_CUT)
    monkeypatch.setattr(registry, "ENGINES", engines)
    monkeypatch.delitem(sys.modules, "realm.sim.steel_manager", raising=False)
    solvers.entries.cache_clear()
    try:
        assert registry.presets() == dict(newton=None, physx=None, smoke=None) and registry.solver_presets() == {}
        assert tuple(presets.carried(registry.presets())) == ("newton", "physx", "smoke")
        assert solvers.physics() == () and solvers.module("newton_steel") is None and solvers.settings({}) == ()
        with pytest.raises(ValueError, match="carries no 'steel' preset"):
            registry.preset_builder("steel")
        assert "realm.sim.steel_manager" not in sys.modules
    finally:
        solvers.entries.cache_clear()


@pytest.mark.parametrize("module", ["realm/eval.py", "realm/evaluation_cli.py", "realm/run_config.py",
                                    "realm/validate.py", "realm/sim/shared_scene.py", "tests/run_suite.py",
                                    "tooling/common.py", "tooling/physics/twin_matrix.py"])
def test_droid_modules_reach_the_shared_engine_only_through_the_registry(module):
    shared = {"realm.robots.manipulators", "realm.shared_eval"}
    for node in ast.walk(ast.parse((ROOT / module).read_text())):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module, *(f"{node.module}.{a.name}" for a in node.names)] if isinstance(node, ast.ImportFrom)
                 else [])
        assert not shared & set(names), (module, node.lineno)


def test_the_source_tree_has_no_cut_manifest():
    assert not (ROOT / "CUT_MANIFEST.json").exists()
    assert (ROOT / "VERSION").read_text().strip() != C.RELEASE_VERSION


# ------------------------------------------------------------------------------------------------
# documents
# ------------------------------------------------------------------------------------------------
PAGE = """# Guide

Intro for DROID. See [Tasks](Tasks.md) and [Robots](Robots.md#yam).

## DROID

| Robot | Rate | Shared-engine note |
|---|---|---|
| DROID | 15 Hz | - |
| YAM | 30 Hz | - |

- DROID runs `ee_delta`.
- G1D runs joint targets.

A paragraph about the YAM arm
that spans two lines.

```sh
python -m realm validate
```

## Shared robots

Everything about G1D.

### Sub

More G1D.

## Back to DROID

Kept, with a [link](../realm/eval.py) and one to [notes](../tmp/code-quality/x.md).

Data lives in /mnt/home_lustre/someone on the cluster.
"""


def test_droid_markdown_drops_shared_sections_rows_columns_and_dangling_links():
    text = C.droid_markdown(PAGE, {"wiki/Tasks.md"}, {"realm/eval.py"})
    assert "[Tasks](Tasks.md)" in text and "Robots" in text and "](Robots.md" not in text
    assert "| Robot | Rate |" in text and "| DROID | 15 Hz |" in text and "Shared-engine" not in text
    assert "YAM" not in text and "G1D" not in text and "## Shared robots" not in text and "### Sub" not in text
    assert "- DROID runs `ee_delta`." in text and "python -m realm validate" in text
    assert "## Back to DROID" in text and "[link](../realm/eval.py) and one to notes." in text
    assert "/mnt/" not in text and "code-quality" not in text


def test_droid_markdown_drops_a_heading_whose_section_the_cut_emptied():
    page = ("# Page\n\n## Kept\n\nDROID text.\n\n## Use another robot\n\nRun G1D here.\n\n"
            "### Nested\n\nMore YAM.\n\n## Code\n\n```sh\n# a comment, not a heading\n```\n\n## Last\n\nYAM only.\n")
    text = C.droid_markdown(page, set(), set())
    assert "## Kept" in text and "## Code" in text and "# a comment, not a heading" in text
    assert "## Use another robot" not in text and "### Nested" not in text and "## Last" not in text


LEDGER = """| Gate | What it proves | Commit | Command | Evidence | Verdict | Date |
|---|---|---|---|---|---|---|
| R0.1 matrix | every cell ready or refused; G1D / YAM keep eight. 162 ready | abc | cmd | ev | pass | 2026-11-26 |
| R1 guard | plan hashes unchanged | d315ea3 | golden | `tmp/code-quality/r15/laneA/guard/` | host half pass; GPU half open | 2026-11-27 |
| R6 policy | trained policy | | | | out | 2026-11-27 |
| R7.4 clean room | fresh clone | | | | open | |
"""


def test_release_notes_state_the_validation_and_the_1x_behaviour():
    notes = C.release_notes(LEDGER, "1.5.0")
    assert ("validated with scripted probes and references only; no trained policy was evaluated on this version"
            in " ".join(notes.split()))
    assert "`SB-NOUN` on `put_banana_into_box` and `stack_cubes` draws one layout" in notes
    assert "pinned 1.x camera pair" in notes and notes.count("This is 1.x") == 2
    assert "| R0.1 matrix | every cell ready or refused; 162 ready | pass | 2026-11-26 |" in notes
    assert "R6 policy" not in notes and "G1D" not in notes and "tmp/code-quality" not in notes
    assert notes.rstrip().endswith("`R7.4 clean room`")


CHANGES = """
## 1.x to 1.5 change list (lines collected for the release notes)

- B-HOBJ: 1.x drew the factors and never applied them; 1.5 applies all
  six factors, the velocity cap included.
- Plans move in z only. G1D keeps its own list.

## Later section

- not a change.
"""


def test_release_notes_carry_the_ledgers_1x_change_list():
    notes = C.release_notes(LEDGER + CHANGES, "1.5.0")
    head, gates = notes.split("## Gates", 1)
    changes = head.split("## Changes from 1.x\n\n", 1)[1]
    assert changes.splitlines()[:2] == [
        "- B-HOBJ: 1.x drew the factors and never applied them; 1.5 applies all six factors, the velocity cap included.",
        "- Plans move in z only."]
    assert "G1D" not in notes and "not a change" not in notes and "## Robot model" in head
    assert "## Changes from 1.x" not in C.release_notes(LEDGER, "1.5.0")


def test_the_release_notes_carry_every_item_of_the_real_ledgers_change_list():
    ledger = (ROOT / C.LEDGER).read_text()
    items = C.change_list(ledger)
    assert len(items) == ledger.split(C.CHANGE_LIST_HEADING, 1)[1].count("\n- ") >= 4
    notes = C.release_notes(ledger, "1.5.0")
    assert all(f"- {item}\n" in notes for item in items)
    assert notes.index("## Changes from 1.x") < notes.index("## Gates")


@pytest.mark.parametrize("verdict, closed", [
    ("pass", True), ("**pass** (reviewed 2026-11-28)", True), ("pass (host)", True), ("**PhysX pass**: 10/10", True),
    ("done (static ast)", True), ("**measured** (accepted on review); one finding stated", True), ("stated", True),
    ("mechanism stated (reviewed)", True), ("below bar, stated: 6/16", True), ("retraction recorded", True),
    ("not_applicable", True), ("refused", True), ("skipped for 1.5 by the maintainer (no policy)", True),
    ("**lifted** (2026-11-28) by the fix row", True), ("pass; cause open on Newton", True),
    ("", False), ("open", False), ("host half pass; GPU half open", False), ("**host half pass**", False),
    ("**measured**; suite cells owed", False), ("**suspended (B1)**: release blocker", False),
    ("pending: the rerun is not read", False), ("**pass** on PhysX. Newton: from R8", False),
    ("pass except licences (maintainer)", False), ("missing: R8 output", False), ("to write", False),
    ("**open**", False), ("*open*", False), ("__open__", False), ("**open** (GPU)", False),
    ("*pass*", True), ("closed or stated, all four", True),
    ("stated: darker on every channel, except the wrist", True), ("__not_applicable__", True), ("not_applicable: drawer pair", True),
])
def test_a_ledger_verdict_is_closed_only_in_a_closed_state_and_without_an_open_marker(verdict, closed):
    assert C.verdict_closed(verdict) is closed


STALE = """| Gate | What it proves | Commit | Command | Evidence | Verdict | Date |
|---|---|---|---|---|---|---|
| R0.1 matrix | cells | abc | cmd | ev | pass | 2026-11-26 |
| R3.1 control | steps | abc | cmd | ev | **measured**; suite cells owed | 2026-11-28 |
| B1 suspension | touch | abc | cmd | ev | **suspended (B1)**: release blocker | 2026-11-27 |
| R3.4 timing | 15 Hz | | | | | |
| R4.1 settings | applied | | | | **open** | |
| R5.3 pick_spoon | ref | abc | cmd | ev | **pass** on PhysX: 16/16. Newton: from R8 | 2026-11-30 |
| R6 policy | trained policy | | | | skipped for 1.5 by the maintainer | 2026-11-28 |
"""


def test_release_notes_list_every_row_not_in_a_closed_state_as_open_at_the_cut():
    notes = C.release_notes(STALE, "1.5.0")
    tail = notes.split("## Open at the cut\n\n", 1)[1]
    assert tail.strip() == "`R3.1 control`, `B1 suspension`, `R3.4 timing`, `R4.1 settings`, `R5.3 pick_spoon`"


def test_release_notes_state_the_newton_and_ovrtx_limitations_with_their_gate_rows():
    notes = C.release_notes(LEDGER, "1.5.0")
    head = notes.split("## Gates", 1)[0]
    section = head.split("## Known limitations on Newton + OVRTX\n", 1)[1]
    for row in ("R2.4", "R1.6", "R3.3", "R2.6", "R3.6"):
        assert f"gate {row}" in section, row
    assert "R5.3 task rows" in section
    assert "OVRTX 0.7" in section and "ambient term" in section and "darker than Kit RTX" in section
    assert not G.PROCESS.search(notes) and not C.SHARED_WORDS.search(section)
    assert not G.BARE_NUMBER.search(section)


def test_the_ledger_gate_is_informative_until_final_and_needs_the_gallery_and_release_rows():
    report = G.gate_ledger(STALE)
    assert report["ok"] and not report["complete"] and report["open_rows"] == 5
    assert [r["gate"] for r in report["open"]] == ["R3.1 control", "B1 suspension", "R3.4 timing", "R4.1 settings",
                                                   "R5.3 pick_spoon"]
    assert report["missing_rows"] == ["R4.6", "R8"]
    assert not G.gate_ledger(STALE, final=True)["ok"]
    done = ("| Gate | What it proves | Commit | Command | Evidence | Verdict | Date |\n|---|---|---|---|---|---|---|\n"
            "| R4.6 gallery | frames | abc | cmd | ev | pass | 2026-12-06 |\n"
            "| R8 release run | table | abc | cmd | ev | pass | 2026-12-06 |\n")
    assert G.gate_ledger(done, final=True) == dict(ok=True, final=True, complete=True, rows=2, open_rows=0, open=[],
                                                   missing_rows=[])
    assert not G.gate_ledger(done.replace("| pass | 2026-12-06 |\n| R8", "| open | |\n| R8"), final=True)["ok"]


def test_the_real_ledgers_corrected_verdicts_are_closed():
    rows = {r["gate"]: r for r in C.ledger_rows((ROOT / C.LEDGER).read_text())}
    for gate in ("B1 suspension", "R1 guard", "R3.1 control response", "R7.3 cut gates"):
        assert C.verdict_closed(rows[gate]["verdict"]), gate
    # one row per twin; the host row and the stack-rule row are not task rows
    task_rows = [g for g in rows if g.startswith("R5.3 ") and g not in ("R5.3 positive reference, host", "R5.3 stack rule")]
    assert len(task_rows) == 10, task_rows


def test_the_docs_only_gate_fails_on_a_code_path_since_f(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (tmp_path / "wiki").mkdir()
    (tmp_path / "realm").mkdir()
    (tmp_path / "wiki/Page.md").write_text("a\n")
    (tmp_path / "realm/mod.py").write_text("a = 1\n")
    git("add", "-A")
    git("commit", "-qm", "F")
    f = C.git("rev-parse", "HEAD", root=tmp_path).strip()
    (tmp_path / "wiki/Page.md").write_text("b\n")
    (tmp_path / "README.md").write_text("r\n")
    git("add", "-A")
    git("commit", "-qm", "docs")
    report = G.gate_docs_only(f, root=tmp_path)
    assert report["ok"] and report["docs"] == ["README.md", "wiki/Page.md"] and report["code"] == []
    for path in ("realm/mod.py", "tooling/x.py", "tests/t.py", ".docker/realm.def", "scripts/s.sh"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("changed\n")
    git("add", "-A")
    git("commit", "-qm", "code")
    report = G.gate_docs_only(f, root=tmp_path)
    assert not report["ok"] and report["code"] == [".docker/realm.def", "realm/mod.py", "scripts/s.sh",
                                                   "tests/t.py", "tooling/x.py"]


HEADER = "asset,path,source,url_or_commit,license,modifications,used_by\n"


def test_the_asset_manifest_keeps_the_rows_the_droid_cut_ships_or_fetches():
    text = (HEADER
            + "g1d robot,assets/robots/g1/g1d.usd,REALM,x,BSD,none,G1D\n"
              "hdri lythwood_room,assets/third_party/polyhaven/lythwood_room_2k.hdr,Poly Haven,https://x,CC0-1.0,none,"
              "background/lighting (all tasks)\n"
              "hdri garage_2k,assets/third_party/robolab_hdri/garage_2k.hdr,RoboLab,/mnt/home_lustre/u/x.hdr,CC0-1.0,"
              "none,background/lighting\n"
              "hdri art_studio_2k,assets/third_party/robolab_hdri/art_studio_2k.hdr,Poly Haven art_studio 2k,"
              "https://dl.polyhaven.org/x.hdr,CC0-1.0,none,background/lighting\n"
              "hdri twin__rotate_mug,assets/third_party/droid_hdri/twin__rotate_mug.jpg,Poly Haven,https://x,CC0-1.0,"
              "resized,twin_rotate_mug panorama\n"
              "room proxy rotate_mug,twins/rotate_mug/room_proxy.usda,REALM,generated,CC-BY-4.0,none,room\n"
              "twin furniture,twins/*/*.usda (except room_proxy.usda) + textures/,REALM,generated,CC-BY-4.0,none,"
              "stages\n"
              "env Isaac/Environments/Office/office.usd,assets/third_party/isaac/Isaac/Environments/Office/office.usd,"
              "NVIDIA,https://x,NVIDIA (fetch-only),none,backgrounds\n"
              "env Environments/Office/office.usd,assets/third_party/isaac/Environments/Office/office.usd,NVIDIA,"
              "https://x,NVIDIA (fetch-only),none,backgrounds\n"
              "realm switch,custom_assets/realm_switch/switch.usda,REALM,repository,CC-BY-4.0,none,push_switch\n"
              "yam robot usd,realm/robots/yam/yam.usd,REALM,x,CC-BY-4.0,none,z\n")
    rows = C.asset_manifest(text, {"custom_assets/realm_switch/switch.usda", "realm/eval.py"}).splitlines()
    assert rows[0] == HEADER.strip()
    from realm.assets.nucleus import closure

    names = [r.split(",")[0] for r in rows[1:]]
    nucleus = [f"nucleus {rel}" for rel in sorted(closure())]
    assert names == ["hdri lythwood_room", "hdri twin__rotate_mug", "room proxy rotate_mug", "twin furniture",
                     "env Isaac/Environments/Office/office.usd", "realm switch", *nucleus]   # + a row per Nucleus file


def test_the_source_manifest_names_a_public_source_and_a_licence_per_background():
    "The RoboLab HDRIs point at Poly Haven (home_office has no public source); the Isaac rooms state the agreement."
    import csv

    table = list(csv.DictReader((ROOT / C.ASSET_MANIFEST).open()))
    assert {len(row) for row in table} == {7} and all(None not in row for row in table)
    robolab = [row for row in table if "/robolab_hdri/" in row["path"]]
    assert len(robolab) == 14
    for row in robolab:
        if row["asset"] == "hdri home_office":
            continue
        assert row["url_or_commit"].startswith("https://dl.polyhaven.org/"), row["asset"]
        assert row["license"] == "CC0-1.0" and row["source"].startswith("Poly Haven "), row["asset"]
    isaac = [row for row in table if row["asset"].startswith("env ")]
    assert len(isaac) == 10 and {row["license"] for row in isaac} == {
        "NVIDIA Isaac Sim Additional Software and Materials License (fetch-only; not redistributed)"}
    cabinet = next(row for row in table if row["asset"] == "drawer cabinet")
    assert cabinet["license"].startswith("CC-BY-4.0") and not G._unsettled(cabinet["license"])


#: The files the licence gate reads from a tree, besides the asset manifest.
LICENCE_INPUTS = ("LICENSE", "realm/config/objects/simready_catalog.yaml", "realm/config/objects/objects.yaml")


@pytest.fixture
def licence_tree(tmp_path):
    "A tree holding what gate_licences reads, from this checkout, with the cut's asset manifest."
    import shutil

    tasks = sorted((ROOT / "realm/config/tasks/REALM_DROID10_TWIN").glob("*/default.yaml"))
    for rel in (*LICENCE_INPUTS, *(p.relative_to(ROOT) for p in tasks),
                *(f"realm/config/stages/twin_{p.parent.name}.yaml" for p in tasks)):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    manifest = tmp_path / C.ASSET_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    kept = {"custom_assets/realm_switch/switch.usda", "custom_assets/impact_drawer/usd/cabinet.usd"}
    manifest.write_text(C.asset_manifest((ROOT / C.ASSET_MANIFEST).read_text(), kept))
    # what the cut writes for the fetch scope, and the committed Nucleus closure the gate reads
    (tmp_path / C.DRAWABLE_ROWS).write_text(json.dumps(dict(rows=sorted(C.planned_object_rows()),
                                                            isaac=C.planned_isaac_assets())))
    closure = "realm/config/robots/droid_nucleus_closure.json"
    (tmp_path / closure).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / closure, tmp_path / closure)
    return tmp_path


def test_the_licence_gate_passes_on_a_tree_with_a_licence_and_every_row(licence_tree):
    gate = G.gate_licences(licence_tree)
    assert gate["ok"], gate["problems"]
    rooms = [row for row in gate["rows"] if row["asset"].startswith("V-BG room")]
    assert len(rooms) == 4 and all(row["licence"] for row in rooms)


def test_the_licence_gate_fails_without_a_licence_a_row_or_on_a_row_to_verify(licence_tree):
    (licence_tree / "LICENSE").unlink()
    manifest = licence_tree / C.ASSET_MANIFEST
    lines = [line for line in manifest.read_text().splitlines(keepends=True)
             if not line.startswith("room proxy stack_cubes,")]
    lines.append("franka ik model,realm/robots/robot_ik/franka/panda.xml,x,y,UNRECORDED -- no licence,none,IK\n")
    lines.append("extrinsics,realm/config/env/camera_extrinsics.yaml,x,y,CC-BY-4.0 -- verify,none,V-VIEW\n")
    lines.append("blank,realm/x.yaml,x,y,,none,z\n")
    manifest.write_text("".join(lines))
    problems = G.gate_licences(licence_tree)["problems"]
    assert problems[0].startswith("no LICENSE file")
    assert "MANIFEST.csv row franka ik model: licence to verify (UNRECORDED -- no licence)" in problems
    assert "MANIFEST.csv row extrinsics: licence to verify (CC-BY-4.0 -- verify)" in problems
    assert "MANIFEST.csv row blank: no licence" in problems
    assert any(p.startswith("twin stack_cubes: ") and "room_proxy.usda has no MANIFEST.csv row" in p for p in problems)


#: NonCommercial / ShareAlike licence cells: the gate fails each on any row (no allowance, maintainer 2026-11-29).
NC_SA_LICENCES = ("CC BY-NC-SA 4.0 (Copyright (c) 2026 NVIDIA Corporation)", "CC-BY-NC-4.0", "CC BY-SA 4.0",
                  "Attribution-NonCommercial 4.0", "ShareAlike terms")


def test_the_source_manifest_carries_no_nc_sa_row():
    import csv

    table = list(csv.DictReader((ROOT / C.ASSET_MANIFEST).open()))
    assert not [row["asset"] for row in table if G.NC_SA.search(row["license"] or "")]


def test_the_licence_gate_fails_any_nc_sa_row(licence_tree):
    manifest = licence_tree / C.ASSET_MANIFEST
    lines = manifest.read_text()
    for path in ("realm/x.usd", "custom_assets/realm_switch/switch.usda"):
        for licence in NC_SA_LICENCES:
            manifest.write_text(lines + ",".join(("other", path, "x", "x", licence, "none", "z")) + "\n")
            assert G.gate_licences(licence_tree)["problems"] == [
                f"MANIFEST.csv row other: NonCommercial / ShareAlike licence ({licence})"], (path, licence)
    manifest.write_text(lines)
    assert G.gate_licences(licence_tree)["ok"]


def test_a_cut_carries_no_nc_sa_row(licence_tree):
    manifest = licence_tree / C.ASSET_MANIFEST
    lines = manifest.read_text()
    (licence_tree / "CUT_MANIFEST.json").write_text("{}")
    manifest.write_text(lines + ",".join(("other", "realm/x.usd", "x", "x", NC_SA_LICENCES[0], "none", "z")) + "\n")
    assert G.gate_licences(licence_tree)["problems"] == [
        f"MANIFEST.csv row other: the DROID cut carries a NonCommercial / ShareAlike row ({NC_SA_LICENCES[0]})"]
    manifest.write_text(lines)
    assert G.gate_licences(licence_tree)["ok"]          # a cut without one passes


def test_gates_tell_a_model_id_from_a_word():
    assert G.model_id("ajzltc") and G.model_id("xhwbpp")
    assert not any(map(G.model_id, ("beaker", "banana", "marker", "ticket", "orange")))


# ------------------------------------------------------------------------------------------------
# a written tree
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tree():
    summary = C.cut(OUT / "a", allow_dirty=True, repin=False)
    return OUT / "a", summary


def test_the_cut_is_written_under_tmp_only():
    with pytest.raises(ValueError, match="under"):
        C.cut(ROOT.parent / "elsewhere", allow_dirty=True, repin=False)


def test_the_tree_is_droid_only_at_the_release_version(tree):
    path, summary = tree
    manifest = json.loads((path / "CUT_MANIFEST.json").read_text())
    assert (path / "VERSION").read_text() == "1.5.0\n" and manifest["version"] == "1.5.0"
    assert "shared: null" in (path / "realm/config/engines.yaml").read_text()
    assert not (path / "realm/shared_eval.py").exists() and not (path / "realm/robots/manipulators.py").exists()
    assert (path / "realm/robots/registry.py").is_file() and (path / "realm/config/robot_tasks.yaml").is_file()
    assert (path / "realm/eval.py").is_file() and (path / "examples/02_evaluate.py").is_file()
    assert not list(path.glob("realm/config/tasks/_legacy_1x")) and not (path / "AGENTS.md").exists()
    assert summary["files"] == len(manifest["kept"]) == len(C.tree_files(path))
    assert "tests/test_droid_manifest.py" in manifest["dropped_tests"]
    for page in C.WIKI_PAGES:
        assert (path / f"wiki/{page}.md").is_file()
    assert "no trained policy was evaluated on this version" in " ".join(
        (path / "wiki/Release-Notes.md").read_text().split())


def test_the_trees_suite_leaves_out_what_the_cut_does_not_carry(tree):
    path, _ = tree
    manifest = json.loads((path / "CUT_MANIFEST.json").read_text())
    code = ("import json, sys; sys.path.insert(0, '.'); from tests import run_suite as r; "
            "print(json.dumps(dict(suite=sorted(r.SUITE), local=r.LOCAL)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=path, env=C.cut_environment(path), capture_output=True,
                         text=True, check=True)
    listed = json.loads(out.stdout)
    assert listed["local"] and not set(manifest["dropped_suite_entries"]) & set(listed["suite"])
    assert set(listed["local"]) <= set(listed["suite"])


def test_the_cut_carries_and_runs_the_control_venv_suite(tree):
    """``test_control_cpu`` (the DM Robotics IK in its isolated venv, incl. the pinned joint-4 keep-out behaviour after
    an unreachable ``ee_absolute`` target) ships with the cut and stays in its ``preflight`` level (A-R38, NOTE 116)."""
    path, _ = tree
    manifest = json.loads((path / "CUT_MANIFEST.json").read_text())
    assert "test_control_cpu" not in manifest["dropped_suite_entries"]
    for rel in ("tests/check_control_env.py", "tests/test_droid_ik.py", "tests/test_droid_mujoco.py"):
        assert (path / rel).is_file(), rel
    code = ("import json, sys; sys.path.insert(0, '.'); from tests import run_suite as r; "
            "print(json.dumps(dict(suite='test_control_cpu' in r.SUITE, preflight=r.LEVELS['preflight'])))")
    out = subprocess.run([sys.executable, "-c", code], cwd=path, env=C.cut_environment(path), capture_output=True,
                         text=True, check=True)
    listed = json.loads(out.stdout)
    assert listed["suite"] and "test_control_cpu" in listed["preflight"]


def test_the_same_commit_gives_the_same_tree(tree):
    path, summary = tree
    again = C.cut(OUT / "b", allow_dirty=True, repin=False)
    assert again["tree_hash"] == summary["tree_hash"] == C.tree_hash(path)
    assert again["files"] == summary["files"]


def test_the_import_and_legacy_gates_pass_on_the_tree(tree):
    path, _ = tree
    imports = G.gate_imports(path)
    assert imports["ok"], imports["hits"][:10] + imports["unlisted"][:10]
    legacy = G.gate_legacy(path)
    assert legacy["ok"], legacy["hits"][:10]
    citation = G.gate_citation(path)
    assert citation["ok"] and citation["version"] == "1.5.0", citation["problems"]
    steel = G.gate_steel(path)
    assert steel["ok"], steel["hits"][:10]
    assert set(steel["material"]) <= set(G.STEEL_MATERIAL)
    commands = G.gate_commands(path)
    assert commands["ok"] and commands["references"] > 0, commands["hits"][:10]


def test_the_tree_carries_the_thin_floor_rule_and_its_test_and_not_the_drop_series_test(tree):
    path, _ = tree
    manifest = json.loads((path / "CUT_MANIFEST.json").read_text())
    assert manifest["kept"]["realm/sim/colliders/thin_floor.py"].startswith("runtime: ")
    assert (path / "realm/sim/colliders/thin_floor.py").is_file() and (path / "tests/test_thin_floor.py").is_file()
    assert manifest["dropped_tests"]["tests/test_drop_series.py"] == C.DROP_TESTS["tests/test_drop_series.py"]
    assert not (path / "tests/test_drop_series.py").exists() and "test_drop_series" in manifest["dropped_suite_entries"]
    assert (path / "realm/assets/fetch.py").is_file()                     # setup.sh --assets, Installation
    assert (path / "realm/sim/newton_worlds.py").is_file()               # by name: scene_plan.WORLD_PATCHES


KNOWN_ISSUE = ("| Thin-floor tray | 50/262 severe (drop series, `tooling/physics/drop_summary.py`); "
               "`realm/eval.py` kept |")
LEDGER_ROW = ("| R2.3 | rates | pass: `python -m tooling.physics.drop_probe --task t` + "
              "`python -m tooling.physics.drop_summary <root>`; `tooling/physics/gone_tool.py` |")
DOC = f"""{KNOWN_ISSUE}
{LEDGER_ROW}

```sh
uv run --with usd-core python -m tooling.physics.floor_read --pool
git clone https://example.org/openpi.git && cd openpi
uv run scripts/serve_policy.py policy:checkpoint
```
"""


def test_a_doc_reference_to_a_full_repository_tool_is_marked_and_only_that():
    files = {"realm/eval.py", "tooling/physics/drop_probe.py"}           # the cut carries the probe, not the rest
    text = C.mark_full_repository(DOC, files)
    lines = text.splitlines()
    mark = C.FULL_REPOSITORY_MARK
    assert lines[0] == KNOWN_ISSUE.replace("drop_summary.py`", f"drop_summary.py` {mark}")
    assert f"--task t` + `python -m tooling.physics.drop_summary <root>` {mark};" in lines[1]
    assert f"drop_probe --task t` {mark}" not in lines[1]                 # carried: no mark
    assert "gone_tool.py`;" not in lines[1] and lines[1].endswith("gone_tool.py` |")   # no rule: left for the gate
    assert lines[4].endswith(f"--pool  {C.FULL_REPOSITORY_COMMENT}")
    assert C.mark_full_repository(text, files) == text                   # idempotent
    assert C.mark_full_repository(DOC, files | set(C.FULL_REPOSITORY)) == DOC


def test_the_commands_gate_fails_on_a_doc_command_the_tree_does_not_hold_unless_marked(tmp_path):
    for rel in ("realm/eval.py", "tooling/physics/drop_probe.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("")
    (tmp_path / "wiki").mkdir()
    (tmp_path / "wiki/Known-Issues.md").write_text(DOC)
    (tmp_path / "setup.sh").write_text("uv run python -m realm.assets.fetch --catalog\nuv run python -m realm.eval\n")
    hits = G.gate_commands(tmp_path)["hits"]
    assert hits == ["setup.sh:1: realm.assets.fetch is not in the tree and not marked '(runs in the full repository)'",
                    "wiki/Known-Issues.md:1: tooling/physics/drop_summary.py is not in the tree and not marked "
                    "'(runs in the full repository)'",
                    "wiki/Known-Issues.md:2: tooling.physics.drop_summary is not in the tree and not marked "
                    "'(runs in the full repository)'",
                    "wiki/Known-Issues.md:2: tooling/physics/gone_tool.py is not in the tree and not marked "
                    "'(runs in the full repository)'",
                    "wiki/Known-Issues.md:5: tooling.physics.floor_read is not in the tree and not marked "
                    "'(runs in the full repository)'"]
    (tmp_path / "wiki/Known-Issues.md").write_text(C.mark_full_repository(DOC, {"realm/eval.py",
                                                                                 "tooling/physics/drop_probe.py"}))
    (tmp_path / "setup.sh").write_text("uv run python -m realm.eval\n")
    hits = G.gate_commands(tmp_path)["hits"]
    assert hits == ["wiki/Known-Issues.md:2: tooling/physics/gone_tool.py is not in the tree and not marked "
                    "'(runs in the full repository)'"]                  # a file in no rule is never marked


def test_the_import_gate_fails_on_a_shared_robot_import(tree, tmp_path):
    path, _ = tree
    probe = path / "realm/_probe_shared.py"
    probe.write_text("from realm.robots.manipulators import ROBOTS\n")
    try:
        hits = G.gate_imports(path)["hits"]
    finally:
        probe.unlink()
    assert any("realm/_probe_shared.py:1: import realm.robots.manipulators" in h for h in hits)


def test_the_grep_gate_finds_internal_paths_hosts_jobs_and_tokens(tmp_path):
    (tmp_path / "CUT_MANIFEST.json").write_text("{}")
    (tmp_path / "a.sh").write_text("ROOT=/mnt/home_lustre/someone/data\nsrun --jobid 1234567 x\nhost l40s-03\n"
                                   "HF_TOKEN=hf_" + "a" * 30 + "\nmail me@uni.cz\nok=${REALM_ASSET_ROOT}\n")
    kinds = [h.split(": ")[1] for h in G.gate_internal(tmp_path)["hits"]]
    assert kinds == ["internal path", "slurm job id", "cluster host", "token", "e-mail"]


def test_the_grep_gate_fails_a_bare_job_id_in_a_page_unless_allow_listed(tmp_path):
    (tmp_path / "wiki").mkdir()
    (tmp_path / "wiki/Notes.md").write_text("GPU cell on H200 322716.\nsynthetic episodes 900001-900006 ran.\n"
                                           "see job 322716\nnot bare: 0.322716, 1,322,716, abc322716, 3227160\n")
    (tmp_path / "data.json").write_text('{"seed": 322716}\n')
    hits = G.gate_internal(tmp_path)["hits"]
    assert hits == ["wiki/Notes.md:1: bare six-digit number: 322716",
                    "wiki/Notes.md:3: slurm job id: job 322716", "wiki/Notes.md:3: bare six-digit number: 322716"]


def test_the_page_number_allow_list_is_small_and_holds_only_synthetic_episodes():
    from tooling.robots.arm_replay import synthetic

    assert 0 < len(G.PAGE_NUMBERS) <= 10 and all(why.strip() for why in G.PAGE_NUMBERS.values())
    assert {int(n) for n in G.PAGE_NUMBERS} <= set(synthetic.EPISODES)


def test_the_grep_gate_finds_a_plural_job_id_anywhere(tmp_path):
    (tmp_path / "t.py").write_text('"""crashed on both engines (jobs 277812-277814)."""\n')
    assert G.gate_internal(tmp_path)["hits"] == ["t.py:1: slurm job id: jobs 277812"]


def test_the_process_gate_fails_on_planner_references_in_a_page_and_passes_plain_text(tmp_path):
    (tmp_path / "wiki").mkdir()
    (tmp_path / "wiki/Bad.md").write_text("pass (A-R32) | Q-R26 suspension | one Q-R to the maintainer\n"
                                         "(NOTE 96: stale) and lane A runs; Lane B too\n")
    (tmp_path / "wiki/Good.md").write_text("pass (reviewed 2026-11-28); B1 suspension; A-RANGE, NOTE: plain, "
                                          "laneA/r1_final, the R1 lane\n")
    (tmp_path / "code.py").write_text("# A-R32 in code is not a page\n")
    gate = G.gate_process(tmp_path)
    assert not gate["ok"]
    assert [h.split(": ", 2)[2] for h in gate["hits"]] == ["A-R", "Q-R", "Q-R", "NOTE 96", "lane A", "Lane B"]
    assert all(h.startswith("wiki/Bad.md:") for h in gate["hits"])
    (tmp_path / "wiki/Bad.md").unlink()
    assert G.gate_process(tmp_path) == dict(ok=True, hits=[])


def test_main_wiki_carries_no_planner_reference():
    "The cut's pages come from main's wiki: the bookkeeping is removed at the source, every wiki page included."
    hits = [f"{p.relative_to(ROOT)}:{n}: {m.group(0)}" for p in sorted((ROOT / "wiki").rglob("*.md"))
            for n, line in enumerate(p.read_text().splitlines(), 1) for m in G.PROCESS.finditer(line)]
    assert hits == []


def test_the_mask_names_clara_only_in_the_readme_funding_line():
    "The maintainer's allow rule (2026-11-29) keeps the funding project's name in that one text of the README only."
    keep = C.INTERNAL_ALLOWED["README.md"]
    text = f"ran on clara (l40s-03), see /mnt/data; thanks to {keep}. Clara again."
    assert C.mask_internal(text, "README.md") == f"ran on (internal) ((internal)), see (internal) thanks to {keep}. (internal) again."
    assert "CLARA" not in C.mask_internal(text, "wiki/Known-Issues.md")
    assert "CLARA" not in C.mask_internal(text)


def test_the_grep_gate_allows_clara_only_in_the_readme_funding_line(tmp_path):
    keep = C.INTERNAL_ALLOWED["README.md"]
    (tmp_path / "README.md").write_text(f"Supported by {keep}.\nBuilt on clara.\n")
    (tmp_path / "NOTES.md").write_text(f"Supported by {keep}.\n")
    hits = G.gate_internal(tmp_path)["hits"]
    assert sorted(hits) == ["NOTES.md:1: cluster host: CLARA", "README.md:2: cluster host: clara"]


def test_offline_asset_check_scopes_rows_only_without_the_shared_engine(monkeypatch, tmp_path):
    """On a release tree (no shared engine) ``verify_offline_assets`` checks the drawable rows the cut wrote: a
    drawable row with a missing source is reported, a shared-only row is not. With the shared engine (main) every row
    is checked and so are the G1 / Unitree robot files."""
    from realm.assets import registry_fetch as F
    from realm.robots import registry as R

    rows = {"drawn_row": dict(usd=str(tmp_path / "drawn.usd")), "shared_row": dict(usd=str(tmp_path / "shared.usd"))}
    (tmp_path / "rows.json").write_text(json.dumps(dict(rows=["drawn_row"])))
    (tmp_path / "assets/robots/unitree").mkdir(parents=True)
    (tmp_path / "assets/robots/unitree/SOURCE.json").write_text(json.dumps(dict(member="pkg/g1_29dof.usd", sha256="0")))
    monkeypatch.setattr(F, "registry", lambda: rows)
    monkeypatch.setattr(F, "is_built", lambda entry: False)
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "DRAWABLE_ROWS", tmp_path / "rows.json")

    monkeypatch.setattr(R, "has_shared_engine", lambda: False)
    cut = F.verify_offline_assets(check_rooms=False, check_hdri=False)
    assert any(m.startswith("drawn_row:") for m in cut) and not any(m.startswith("shared_row:") for m in cut)
    assert not any("g1" in m or "unitree" in m for m in cut)

    monkeypatch.setattr(R, "has_shared_engine", lambda: True)
    main = F.verify_offline_assets(check_rooms=False, check_hdri=False)
    assert any(m.startswith("drawn_row:") for m in main) and any(m.startswith("shared_row:") for m in main)
    assert {"assets/robots/g1/g1d.usd", "assets/robots/g1/g1s.usd", "assets/robots/unitree/g1_29dof.usd"} <= set(main)


def test_this_tree_checks_every_row_and_the_g1_files():
    "Main carries the shared engine and no drawable-rows file: its asset check is unscoped (the G1 / Unitree files too)."
    from realm.assets import registry_fetch as F

    assert registry.has_shared_engine() and not F.DRAWABLE_ROWS.exists()
    assert C.DRAWABLE_ROWS == F.DRAWABLE_ROWS.relative_to(ROOT).as_posix()


def test_the_control_check_reads_pytest_counts():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        import check_control_env as E
    finally:
        sys.path.pop(0)
    assert E.counts("x\n33 passed, 1 skipped, 302 warnings in 24.75s\n") == dict(passed=33, skipped=1)
    assert E.counts("1 failed, 32 passed, 1 skipped in 3s") == dict(failed=1, passed=32, skipped=1)
    assert E.counts("ERROR tests - ModuleNotFoundError\n1 error in 0.1s") == dict(error=1)


def test_the_steel_gate_finds_the_engine_by_path_or_content_and_allows_only_the_metal(tmp_path):
    (tmp_path / "realm/sim").mkdir(parents=True)
    (tmp_path / "realm/assets").mkdir(parents=True)
    (tmp_path / "realm/sim/newton_steel.py").write_text("x = 1\n")
    (tmp_path / "realm/sim/cli.py").write_text('CHOICES = ("newton", "physx", "Steel")\nok = 1\n')
    (tmp_path / "realm/assets/mass_rule.py").write_text('CLASSES = {"steel": 7850.0}\nfrom realm.sim import newton_steel\n')
    hits = G.gate_steel(tmp_path)["hits"]
    assert hits == ["realm/assets/mass_rule.py:2: names the engine: from realm.sim import newton_steel",
                    "realm/sim/cli.py:1: CHOICES = (\"newton\", \"physx\", \"Steel\")",
                    "realm/sim/newton_steel.py: path names steel"]
    (tmp_path / "realm/assets/mass_rule.py").write_text('CLASSES = {"steel": 7850.0}  # stainless steel 0.3\n')
    (tmp_path / "realm/sim/cli.py").unlink()
    (tmp_path / "realm/sim/newton_steel.py").unlink()
    gate = G.gate_steel(tmp_path)
    assert gate["ok"] and gate["material"] == {"realm/assets/mass_rule.py": dict(
        lines=1, why=G.STEEL_MATERIAL["realm/assets/mass_rule.py"])}


def test_the_grep_gate_finds_mnt_in_any_file_whatever_its_suffix(tmp_path):
    (tmp_path / "CUT_MANIFEST.json").write_text("{}")
    (tmp_path / "blob.npz").write_bytes(b"\0\0PK/mnt/data\0")
    (tmp_path / "clean.yaml").write_text("asset_root: null\n")
    gate = G.gate_internal(tmp_path)
    assert gate["mnt"] == ["blob.npz"] and not gate["hits"] and not gate["ok"]


def test_the_host_data_roots_are_written_null():
    text = C.host_paths("# asset_root: a comment keeps /x\nasset_root: /data/x\nsimready_mirror: /y\n")
    assert text == "# asset_root: a comment keeps /x\nasset_root: null\nsimready_mirror: null\n"


def test_every_object_row_a_droid_plan_can_draw_resolves_to_a_kept_file_or_a_fetched_source(tree):
    "rotate_marker's marker is built from a repo file (custom_assets/bimanual/...): the cut keeps that file, unedited."
    path, _ = tree
    manifest = json.loads((path / "CUT_MANIFEST.json").read_text())
    rows = C.planned_object_rows()
    assert "realm_dry_erase_marker" in rows and len(rows) >= 27
    assert C.unresolved_object_rows(set(manifest["kept"])) == {}
    for kept, why in manifest["kept"].items():
        if why.startswith("the source of object row"):
            assert (path / kept).read_bytes() == (ROOT / kept).read_bytes(), kept


def test_an_object_row_whose_repo_source_the_cut_drops_is_reported():
    assert "realm_dry_erase_marker" in C.unresolved_object_rows(set())


#: Rows of the cut's asset manifest whose licence waits for the maintainer (licences.md (d)): the licence gate fails
#: on these and on nothing else. Resolve a row on main, then drop it here.
PENDING_LICENCE_ROWS = ()


def test_the_cut_carries_the_licence_and_only_the_manifest_rows_it_ships_or_fetches(tree):
    import csv

    path, _ = tree
    assert (path / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    table = list(csv.DictReader((path / C.ASSET_MANIFEST).open()))
    assets = [row["asset"] for row in table]
    assert not [row for row in table if "/robolab_hdri/" in row["path"] or "/isaac/Environments/" in row["path"]]
    assert "realm switch" in assets and "drawer cabinet" in assets
    assert sum(a.startswith("hdri twin__") for a in assets) == sum(a.startswith("room proxy ") for a in assets) == 10
    gate = G.gate_licences(path)
    assert sorted(gate["problems"]) == sorted(
        f"MANIFEST.csv row {asset}: licence to verify ({next(r['license'] for r in table if r['asset'] == asset)})"
        for asset in PENDING_LICENCE_ROWS)


def test_the_cut_runs_the_fetched_nucleus_franka(tree):
    "The DROID robot is Isaac Sim's Nucleus franka.usd, fetched at install; the README says so, with the offline path."
    path, _ = tree
    assert "${ISAAC_NUCLEUS_DIR}" in (path / "realm/robots/definitions/droid.yaml").read_text()
    assert sorted(p.name for p in (path / "realm/robots/definitions").glob("*.yaml")) == ["droid.yaml"]
    readme = (path / "README.md").read_text()
    assert "contains no non-commercial file" in readme and "NC-SA" not in readme and "BY-NC" not in readme
    assert "droid.usd" not in readme and "no RoboLab code" in readme
    assert "not redistributed by REALM" in readme and "python -m realm.assets.nucleus --root" in readme
    assert "DROID asset mirror missing or changed" in readme


def test_container_recipes_drop_the_tests_and_imports_the_cut_leaves_out():
    text = ("RUN python - <<'PY'\n"
            "import numpy, realm_policy_clients.airoa0, realm_policy_clients.dreamzero\n"
            "import realm.robots.manipulators\n"
            "PY\n"
            "RUN python -m pytest -q \\\n"
            "    /app/tests/test_yam_usd.py /app/tests/test_unitree_usd.py \\\n"
            "    /app/tests/test_droid_torch.py  /app/tests/test_yam_usd.py \\\n"
            "    /app/tests/test_droid_mujoco.py::test_a\n")
    kept = {"packages/realm-policy-clients/src/realm_policy_clients/dreamzero.py", "tests/test_droid_torch.py",
            "tests/test_droid_mujoco.py"}
    assert C.container_recipe(text, kept) == (
        "RUN python - <<'PY'\n"
        "import numpy, realm_policy_clients.dreamzero\n"
        "PY\n"
        "RUN python -m pytest -q \\\n"
        "    /app/tests/test_droid_torch.py \\\n"
        "    /app/tests/test_droid_mujoco.py::test_a\n")


def test_the_trees_container_recipes_and_setup_name_only_what_it_carries(tree):
    "R7.4: the image builds from the cut (its build-time checks) and ``setup.sh --assets`` finds its fetch module."
    path, _ = tree
    for recipe in C.CONTAINER_RECIPES:
        text = (path / recipe).read_text()
        for rel in C.RECIPE_TEST.findall(text):
            assert (path / rel).is_file(), (recipe, rel)
        for line in text.splitlines():
            if line.strip().startswith("import "):
                for name in line.strip()[len("import "):].split(","):
                    assert C._recipe_module_kept(name.strip(), set(C.tree_files(path))), (recipe, name)
    assert "python -m realm.assets.fetch --catalog" in (path / "setup.sh").read_text()
    code = ("import sys; sys.argv = ['fetch', '--help']; import runpy; runpy.run_module('realm.assets.fetch', "
            "run_name='__main__')")
    out = subprocess.run([sys.executable, "-c", code], cwd=path, env=C.cut_environment(path), capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr[-2000:]


def test_the_trees_release_notes_link_only_pages_the_tree_carries(tree):
    "The release notes come from ledger cells, whose links may name a wiki page the cut leaves out."
    path, _ = tree
    text = (path / "wiki/Release-Notes.md").read_text()
    for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)", text):
        if ":" in target or target.startswith("#"):
            continue
        assert (path / "wiki" / target.split("#", 1)[0]).resolve().is_file(), target


def test_the_trees_quick_start_has_no_empty_heading(tree):
    "A section whose every block names a shared robot leaves with its heading (Quick-Start's other-robot section)."
    path, _ = tree
    lines, fence = [], False
    for line in (path / "wiki/Quick-Start.md").read_text().splitlines():
        if line.startswith("```"):
            fence = not fence
        elif not fence and line.strip():
            lines.append(line)
    for here, after in zip(lines, lines[1:] + [None]):
        level = C._heading_level(here)
        if level and level > 1:
            assert after is not None and not (C._heading_level(after) or 99) <= level, here


def test_the_trees_offline_asset_check_lists_only_droid_assets(tree):
    "``realm validate --assets`` on a DROID-only tree reports missing files; it does not open the G1 robot files."
    path, _ = tree
    code = ("import json; from realm.assets.registry_fetch import verify_offline_assets; "
            "print(json.dumps(verify_offline_assets(check_rooms=False, check_hdri=False)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=path, env=C.cut_environment(path), capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    missing = json.loads(out.stdout.splitlines()[-1])
    assert not [row for row in missing if "g1" in row.lower() or "unitree" in row]
    drawable = set(json.loads((path / C.DRAWABLE_ROWS).read_text())["rows"])
    assert {row.split(":")[0] for row in missing if ":" in row and not row.startswith("assets/")} <= drawable
    assert not [row for row in missing if str(path) in row], "a drawable row's repo source is missing from the cut"


def test_the_tree_names_clara_once_on_the_readme_funding_line(tree):
    path, _ = tree
    keep = C.INTERNAL_ALLOWED["README.md"]
    found = []
    for rel in C.tree_files(path):
        text = G.text_of(path / rel)
        for number, line in enumerate((text or "").splitlines(), 1):
            if re.search(r"\bclara\b", line, re.I):
                found.append((rel, line))
    assert len(found) == 1 and found[0][0] == "README.md" and keep in found[0][1], found
    assert re.findall(r"\bclara\b", found[0][1], re.I) == ["CLARA"]


def test_the_tree_writes_its_drawable_rows_and_clones_from_one_url(tree):
    path, _ = tree
    rows = json.loads((path / C.DRAWABLE_ROWS).read_text())["rows"]
    assert rows == sorted(C.planned_object_rows()) and rows
    install = (path / "wiki/Installation.md").read_text()
    assert f"git clone {C.CLONE_URL}\ncd REALM_v2\n" in install
    assert "REALM_CONTROL_PYTHON=$PWD/.control-venv/bin/python python3 tests/check_control_env.py" in install


def test_the_cut_ships_the_vendored_openpi_client_with_its_upstream_licence(tree):
    path, _ = tree
    licence = path / "packages/openpi-client/LICENSE"
    assert licence.read_bytes() == (ROOT / "packages/openpi-client/LICENSE").read_bytes()
    assert "Apache License" in licence.read_text() and "Version 2.0, January 2004" in licence.read_text()


def test_licence_gate_reads_the_fetch_list_and_fails_on_nc_sa():
    sources = [dict(kind="object", name="ok_row", url="https://huggingface.co/datasets/x/tree/main/" + "ok_row"), dict(kind="object", name="nc_row", url="https://huggingface.co/datasets/x/tree/main/" + "nc"),
               dict(kind="object", name="bare_row", url="https://huggingface.co/datasets/x/tree/main/" + "bare"),
               dict(kind="isaac", name="Isaac/Environments/Office/office.usd", url="https://x/office.usd"),
               dict(kind="hdri", name="lythwood_room", url="https://x/lythwood_room_2k.hdr")]
    objects = {"ok_row": dict(license="CC-BY-4.0"), "nc_row": dict(license="CC BY-NC-SA 4.0"), "bare_row": {}}
    table = [dict(asset="env office", path="assets/third_party/isaac/Isaac/Environments/Office/office.usd",
                  license="NVIDIA Isaac Sim Additional Software and Materials License (fetch-only; not redistributed)"),
             dict(asset="hdri lythwood_room", path="assets/third_party/polyhaven/lythwood_room_2k.hdr", license="CC BY-SA 4.0")]
    rows, problems = G.fetched_licences(sources, objects, table)
    assert len(rows) == 5
    assert [p.split(":")[0].split(" (")[0] for p in problems] == ["fetched object nc_row", "fetched object bare_row",
                                                   "fetched hdri lythwood_room"]
    assert "NonCommercial" in problems[0] and "no licence row" in problems[1] and "ShareAlike" in problems[2]
    _, clean = G.fetched_licences(sources[:1] + sources[3:4], objects, table)
    assert clean == []


def test_every_nucleus_download_needs_its_own_row():
    "One licence gate over the documented install: each file the Nucleus mirror downloads needs a row of its own."
    sources = [dict(kind="nucleus", name="Isaac/Robots/a.usd", url="ISAAC_NUCLEUS_DIR/Isaac/Robots/a.usd"),
               dict(kind="nucleus", name="Isaac/Robots/b.png", url="ISAAC_NUCLEUS_DIR/Isaac/Robots/b.png")]
    rows = [dict(asset="nucleus Isaac/Robots/a.usd", path="nucleus/Isaac/Robots/a.usd", license=C.NUCLEUS_LICENCE)]
    _, problems = G.fetched_licences(sources, {}, rows)
    assert problems == ["fetched nucleus Isaac/Robots/b.png (ISAAC_NUCLEUS_DIR/Isaac/Robots/b.png): no licence row"]
    rows.append(dict(asset="nucleus Isaac/Robots/b.png", path="nucleus/Isaac/Robots/b.png", license="CC BY-NC 4.0"))
    _, problems = G.fetched_licences(sources, {}, rows)
    assert len(problems) == 1 and "NonCommercial" in problems[0]
    rows[1]["license"] = C.NUCLEUS_LICENCE
    assert G.fetched_licences(sources, {}, rows)[1] == []


def test_the_cut_writes_a_row_per_nucleus_file_and_fetches_only_the_isaac_assets_plans_draw():
    from realm.assets.isaac import DEFAULT_ASSETS, KLT_BIN
    from realm.assets.nucleus import closure
    from realm.config.shared import BACKGROUND_ROOMS

    rows = C.nucleus_rows()
    assert [r[1] for r in rows] == [f"nucleus/{rel}" for rel in sorted(closure())]
    assert all(r[4] == C.NUCLEUS_LICENCE for r in rows)
    planned = C.planned_isaac_assets()
    assert len(planned) == len(BACKGROUND_ROOMS) and all(p.startswith("Isaac/Environments/") for p in planned)
    assert KLT_BIN not in planned and set(planned) < set(DEFAULT_ASSETS)       # by rule: no plan draws the bin
    paths, _ = C.droid_fetched_assets()
    assert f"assets/third_party/isaac/{KLT_BIN}" not in paths
