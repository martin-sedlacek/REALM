"""The run-start guard on the twins' derived files (realm.assets.twin_assets), on the host: what a plan loads, and
a stale file refused by name while one written in another order passes."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from realm.assets import twin_assets as TA
from realm.environments.planner import build_plan, default_background
from tooling.common import twin_config

REPO = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def twin_plan(task: str, kind: str = "Default", seed: int = 0):
    cfg = twin_config(task)
    plan = build_plan(cfg, kind, 1, np.random.default_rng(seed), seed=seed, run_ids=[0])
    for spec in plan.env_specs:
        spec.extras.setdefault("background", default_background(cfg))
    return plan


@pytest.fixture
def digests(monkeypatch):
    "Replace the committed digests with a test's own files and content tables."
    table = {"files": {}, "content": {}}
    monkeypatch.setattr(TA, "load_digests", lambda path=None: table)
    TA._status.cache_clear()
    yield table
    TA._status.cache_clear()


def test_a_twin_plan_loads_its_furniture_and_its_room_proxy():
    plan = twin_plan("put_green_block_into_bowl")
    assert TA.plan_twin_files(plan) == ["twins/put_green_block_into_bowl/breakfast_table_uhrsex_0.usda",
                                        "twins/put_green_block_into_bowl/room_proxy.usda",
                                        "twins/put_green_block_into_bowl/straight_chair_pmpwwi_1.usda"]
    plan.env_specs[0].extras["background"] = "studio"            # another background: the proxy is not loaded
    assert "twins/put_green_block_into_bowl/room_proxy.usda" not in TA.plan_twin_files(plan)


def test_every_twin_stage_file_has_a_recorded_digest_and_content():
    recorded = TA.load_digests()
    for path in glob.glob(str(REPO / "realm/config/stages/twin_*.yaml")):
        text = Path(path).read_text()
        for rel in sorted(set(line.split("${REALM_ASSET_ROOT}/", 1)[1].strip() for line in text.splitlines()
                              if "${REALM_ASSET_ROOT}/twins/" in line)):
            assert rel in recorded["files"] and rel in recorded["content"], rel
        assert yaml.safe_load(text)["name"].startswith("twin_")


def test_the_guard_passes_recorded_files_and_refuses_missing_or_stale_ones_by_name(tmp_path, digests):
    plan = twin_plan("rotate_marker")
    digests["files"].update(json.loads(TA.DIGESTS.read_text())["files"])
    rels = TA.plan_twin_files(plan)
    assert rels == ["twins/rotate_marker/kitchen_counter.usda", "twins/rotate_marker/room_proxy.usda"]
    for rel in rels:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(f"#usda 1.0\n# {rel}\n")
        digests["files"][rel] = sha((tmp_path / rel).read_bytes())
        digests["content"][rel] = "content of " + rel
    TA.require_current_twin_assets(plan, tmp_path)                       # recorded bytes: passes, nothing parsed
    counter = tmp_path / rels[0]
    counter.write_text("#usda 1.0\n# the same prims, written in another order\n")
    TA.require_current_twin_assets(plan, tmp_path, lambda path: "content of " + rels[0])   # order only: passes
    counter.write_text("#usda 1.0\n# a 0.75 m table\n")
    with pytest.raises(RuntimeError, match=r"kitchen_counter\.usda: its content differs from what this checkout"):
        TA.require_current_twin_assets(plan, tmp_path, lambda path: "another table")
    (tmp_path / rels[1]).unlink()
    with pytest.raises(RuntimeError, match=r"room_proxy\.usda: missing.*tooling\.twins\.prepare"):
        TA.require_current_twin_assets(plan, tmp_path)


def test_without_a_content_hash_a_byte_mismatch_is_refused(tmp_path, digests):
    rel = "twins/x/a.usda"
    (tmp_path / "twins/x").mkdir(parents=True)
    (tmp_path / rel).write_text("new")
    digests["files"][rel] = sha(b"old")
    assert TA.stale_twin_files([rel], tmp_path) == [(str(tmp_path / rel), "its bytes differ from the recorded ones")]
    digests["content"][rel] = "c"
    assert "no pxr" in TA.stale_twin_files([rel], tmp_path)[0][1]
    assert TA.stale_twin_files([rel], tmp_path, lambda path: "c") == []


def test_droid_env_calls_the_guard_before_the_scene_with_the_usd_content_hash():
    import ast

    tree = ast.parse((REPO / "realm/environments/env.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "droid_env")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    names = [c.func.id for c in sorted(calls, key=lambda c: (c.lineno, c.col_offset))]
    assert names.index("require_current_twin_assets") < names.index("build_scene")
    guard = next(c for c in calls if c.func.id == "require_current_twin_assets")
    assert [(k.arg, k.value.id) for k in guard.keywords] == [("content_hash", "content_sha256")]


def test_the_guard_reads_and_changes_no_plan(tmp_path):
    plan = twin_plan("stack_cubes")
    before = plan.to_dict()
    with pytest.raises(RuntimeError, match="stale twin assets"):          # an empty root: every file missing
        TA.require_current_twin_assets(plan, tmp_path)
    assert plan.to_dict() == before and not list(tmp_path.iterdir())
