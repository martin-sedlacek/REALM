"""R7.1 DROID dependency census (tooling/release/droid_manifest.py): the static import resolver, the closure's lazy
marks, and the committed tooling/release/droid_manifest.yaml naming files that exist, reached the way it says (host)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tooling.release import droid_manifest as M

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def manifest():
    return yaml.safe_load((ROOT / "tooling/release/droid_manifest.yaml").read_text())


def test_modules_resolve_under_the_checkout_roots():
    assert M.module_file("realm.rollout") == ROOT / "realm/rollout.py"
    assert M.module_file("realm.environments") == ROOT / "realm/environments/__init__.py"
    assert M.module_file("tooling.physics") == ROOT / "tooling/physics"                        # namespace package
    assert M.module_file("realm_policy_clients.dreamzero") == (
        ROOT / "packages/realm-policy-clients/src/realm_policy_clients/dreamzero.py")
    assert M.module_file("numpy") is None and M.module_file("isaaclab.sim") is None
    assert M.module_name(ROOT / "realm/environments/__init__.py") == "realm.environments"
    assert M.module_name(ROOT / "packages/openpi-client/src/openpi_client/image_tools.py") == "openpi_client.image_tools"


def test_imports_mark_function_scope_edges_lazy():
    rollout = dict(M.imports(ROOT / "realm/rollout.py"))
    assert rollout["realm.inference.utils"] is False
    client = M.imports(ROOT / "realm/inference/client.py")
    assert ("openpi_client", True) in client and ("realm.inference.chunks", False) in client
    assert ("realm_policy_clients.dreamzero", True) in client


def test_eager_closure_is_inside_the_full_one():
    entry = [ROOT / "realm/inference/client.py"]
    full, _ = M.closure(entry)
    eager, external = M.closure(entry, eager=True)
    assert set(eager) < set(full) and "numpy" in external
    assert ROOT / "packages/realm-policy-clients/src/realm_policy_clients/dreamzero.py" in set(full) - set(eager)
    assert M.chain(full, ROOT / "realm/inference/chunks.py") == "realm/inference/client.py -> realm/inference/chunks.py"


def test_committed_manifest_names_files_that_exist(manifest):
    paths = [*manifest["modules"], *manifest["loaded_by_path"], *manifest["droid_tests"], *manifest["repo_assets"],
             *(p for group in manifest["data"].values() for p in group)]
    missing = [p for p in paths if not (ROOT / p).exists()]
    assert missing == []
    assert all(manifest["modules"][p] == "runtime" for p in manifest["entry_points"])
    assert set(manifest["shared_modules"]) <= set(manifest["modules"])
    assert not set(manifest["droid_tests"]) & set(manifest["excluded_tests"])


def test_every_shared_module_says_why_from_a_droid_entry_point_or_test(manifest):
    starts = set(manifest["entry_points"]) | set(manifest["droid_tests"])
    for path, row in manifest["shared_modules"].items():
        hops = [h.replace(" (lazy)", "") for h in row["why"].split(" -> ")]
        assert hops[0] in starts and hops[-1] == path, (path, row["why"])
        assert row["reach"] == manifest["modules"][path]
        assert (" (lazy)" in row["why"]) is (row["reach"] == "runtime-lazy") or row["reach"] == "tests"


def test_the_data_closure_holds_the_ten_twins_and_the_droid_robot(manifest):
    from realm.eval import SUPPORTED_TASKS

    planned = set(manifest["data"]["planned"])
    for task in SUPPORTED_TASKS:
        assert f"realm/config/tasks/REALM_DROID10_TWIN/{task}/default.yaml" in planned
        assert f"realm/config/stages/twin_{task}.yaml" in planned
    assert {"realm/config/env/cameras.yaml", "realm/config/env/camera_extrinsics.yaml",
            "realm/robots/definitions/droid.yaml", "realm/config/robots/DROID.yaml"} <= planned
    assert "custom_assets/impact_drawer/usd/cabinet.usd" in manifest["repo_assets"]
    assert "tests/golden/plan_hashes.json" in manifest["data"]["test_literals"]
    pools = manifest["catalogue_pools"]
    assert pools["V-SC"]["rows"] == pools["catalogue"]["rows"] == len(pools["catalogue"]["packages"])


def test_the_execution_gates_reads_are_in_the_data_closure(manifest):
    "robot_tasks.yaml and engines.yaml are read when a run starts, never while planning: the closure traces both."
    import numpy as np

    from realm.environments.planner import build_plan
    from tooling.common import twin_config

    plan = build_plan(twin_config("open_drawer"), "Default", 1, np.random.default_rng(1234), seed=1234, run_ids=[0])
    read = {M.rel(p) for p in M.OpenTrace().collect(lambda: M.execute_all([plan]))}
    assert {"realm/config/robot_tasks.yaml", "realm/config/engines.yaml"} <= read
    assert {"realm/config/robot_tasks.yaml", "realm/config/engines.yaml"} <= set(manifest["data"]["executed"])
    assert manifest["engines"]["shared"]["driver"] == "realm.shared_eval"


#: Test files that import only modules the cut keeps yet are not in the manifest: each with why. Shared-robot names
#: (:data:`droid_manifest.SHARED_TEST_WORDS`) are excluded by the census itself and need no row here.
NOT_IN_MANIFEST = {
    "tests/test_blank_frames.py": "not a run_suite entry: make check does not run it",
    "tests/test_contact_material.py": "not a run_suite entry: make check does not run it",
    "tests/test_custom_assets_pxr.py": "not a run_suite entry: make check does not run it (script-style, needs pxr)",
    "tests/test_newton_slots.py": "not a run_suite entry: make check does not run it",
    "tests/test_ovrtx_caches.py": "not a run_suite entry: make check does not run it",
    "tests/test_render_schedule.py": "not a run_suite entry: make check does not run it",
}


def test_every_test_on_the_tree_that_the_cut_could_carry_is_in_the_manifest_or_excluded_with_a_reason(manifest):
    "Manifest drift fails here: a new DROID test (only cut-kept imports) must be in droid_tests, excluded_tests or above."
    kept = set(manifest["modules"])
    listed = set(manifest["droid_tests"]) | set(manifest["excluded_tests"])
    drift = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        name = M.rel(path)
        if name in listed or name in NOT_IN_MANIFEST or any(w in name.lower() for w in M.SHARED_TEST_WORDS):
            continue
        targets = (M.module_file(dotted, near=path) for dotted, _ in M.imports(path) if dotted)
        if all(M.rel(t) in kept for t in targets if t is not None and t.is_file()):
            drift.append(name)
    assert drift == [], f"rerun uv run python -m tooling.release.droid_manifest, or add a reason: {drift}"
    assert all(why for why in NOT_IN_MANIFEST.values()) and not set(NOT_IN_MANIFEST) & listed


@pytest.fixture(scope="module")
def static():
    return M.static_census()


def test_the_committed_manifest_is_in_step_with_the_tree(manifest, static):
    "Recomputes the census's static half (suite tests, import closure, shipped modules) against the committed file."
    assert M.drift(manifest, static) == [], "rerun uv run python -m tooling.release.droid_manifest"


def test_the_stale_manifest_of_the_thin_floor_merge_fails(manifest, static):
    """194326ea: the manifest predated realm/sim/colliders/thin_floor.py and tests/test_thin_floor.py. The file
    drift check above skipped the test because it imports a module the manifest did not keep; drift() catches both."""
    stale = dict(manifest, droid_tests=[t for t in manifest["droid_tests"] if t != "tests/test_thin_floor.py"],
                 modules={p: r for p, r in manifest["modules"].items()
                          if p not in ("realm/sim/colliders/thin_floor.py", "tests/test_thin_floor.py")})
    assert M.drift(stale, static) == [
        "droid_tests: tests/test_thin_floor.py is registered (tests/run_suite.py) but not in the manifest",
        "modules: realm/sim/colliders/thin_floor.py is reached (runtime-lazy) but not in the manifest",
        "modules: tests/test_thin_floor.py is reached (tests) but not in the manifest"]


def test_a_newly_registered_test_without_a_manifest_decision_fails(manifest, static, monkeypatch):
    from tests import run_suite

    assert "tests/test_blank_frames.py" not in manifest["droid_tests"]
    monkeypatch.setitem(run_suite.SUITE, "test_fake_new", run_suite._pytest("tests/test_blank_frames.py", "fake"))
    monkeypatch.setitem(run_suite.SUITE, "test_fake_yam", run_suite._pytest("tests/test_yam_fake_new.py", "fake"))
    droid_tests, excluded_tests = M.suite_tests()
    problems = M.drift(manifest, dict(static, droid_tests=droid_tests, excluded_tests=excluded_tests))
    assert problems == [
        "droid_tests: tests/test_blank_frames.py is registered (tests/run_suite.py) but not in the manifest",
        "excluded_tests: tests/test_yam_fake_new.py is registered (tests/run_suite.py) but not in the manifest"]


def test_a_new_import_of_an_unlisted_module_fails(manifest, monkeypatch):
    "The thin-floor case: a kept module starts importing a module the manifest does not list."
    imports = M.imports

    def with_new_edge(path):
        extra = [("realm.vector_eval", False)] if Path(path) == ROOT / "realm/sim/spawn_normalize.py" else []
        return imports(path) + extra

    monkeypatch.setattr(M, "imports", with_new_edge)
    assert "realm/vector_eval.py" not in manifest["modules"]
    assert "modules: realm/vector_eval.py is reached (runtime-lazy) but not in the manifest" in M.drift(manifest)


def test_a_by_name_registry_entry_is_an_edge_and_a_missing_target_fails(manifest, monkeypatch):
    """WORLD_PATCHES names realm.sim.newton_worlds as a string: the census follows it (A-R52). A fake entry naming a
    module that does not exist fails, and one naming a module the manifest lacks is a drift."""
    assert manifest["modules"]["realm/sim/newton_worlds.py"] == "runtime-lazy"
    assert "realm/sim/newton_worlds.py" not in M.NOT_REACHED and "realm/vector_eval.py" in M.NOT_REACHED
    source = M._source
    plan = ROOT / "realm/sim/scene_plan.py"
    fake = "\nFAKE_PATCHES = {'x': ('realm.sim.fake_world_patch', 'f'), 'y': ('realm.vector_eval', 'g')}\n"
    monkeypatch.setattr(M, "_source", lambda path: source(path) + (fake if Path(path) == plan else ""))
    assert ("realm.sim.fake_world_patch", None) in M.registry_names(plan)
    problems = M.drift(manifest)
    assert "by name: realm/sim/scene_plan.py names realm.sim.fake_world_patch, which resolves to no module file" \
        in problems
    assert "modules: realm/vector_eval.py is reached (runtime-lazy) but not in the manifest" in problems
    assert M.registry_names(ROOT / "realm/environments/env.py") == []          # getLogger("realm.env"): no entry


def test_a_new_shipped_module_without_a_manifest_decision_fails(manifest, static):
    shipped = M.committed_python()
    assert set(M.NOT_REACHED) <= set(shipped) and "realm/sim/colliders/thin_floor.py" in shipped
    fake = ["realm/sim/colliders/fake_new_rule.py", "realm/sim/yam_fake_new.py"]       # the second: a shared word
    assert M.drift(manifest, static, shipped=shipped + fake) == [
        "shipped module realm/sim/colliders/fake_new_rule.py has no manifest decision (not reached, not the shared "
        "engine's, not in droid_manifest.NOT_REACHED)"]
    assert manifest["not_reached"] == M.NOT_REACHED and all(M.NOT_REACHED.values())


def test_an_optional_tool_import_is_no_requirement_unless_imported_elsewhere(manifest, tmp_path):
    assert "h5py" not in manifest["third_party"]
    alignment = ROOT / "tooling/robots/arm_replay/alignment.py"
    assert M.optional_imports([alignment]) == {"h5py"}
    other = tmp_path / "other.py"
    other.write_text("import h5py\n")
    assert M.optional_imports([alignment, other]) == set()
