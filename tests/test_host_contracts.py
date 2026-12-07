"""Host validation, policy units and isolated shared-engine configuration."""

from __future__ import annotations

import pytest

from realm.config.knobs import BimanualKnobs
from realm.policy_conventions import policy_convention
from realm.rollout import gripper_is_inverted
from tests._registered import ROOT, SHARED


def test_policy_conventions_preserve_gripper_direction_and_wire_units():
    assert policy_convention("openpi").state_gripper == "closure"
    assert gripper_is_inverted("openpi") and gripper_is_inverted("dreamzero") and gripper_is_inverted("GR00T")
    assert not gripper_is_inverted("molmoact") and not gripper_is_inverted("debug")
    assert policy_convention("openpi", "yam").image_keys == ("top", "left", "right")
    assert policy_convention("yamlab", "yam").action_gripper == "finger_m"
    assert policy_convention("unifolm", "g1").action_gripper == "dex1_0_to_4.5"
    with pytest.raises(NotImplementedError):
        policy_convention("unknown")


@pytest.mark.slow
def test_repository_validates_without_simulator_or_asset_downloads(monkeypatch):
    from realm.validate import validate

    monkeypatch.setenv("BIMAN_AUTO_DOWNLOAD", "0")
    report = validate()
    assert report["valid"], report["errors"]
    # the 10 REALM10 twins x 17 settings (drawer twins unparked and the desk suite removed, 2026-11-11)
    assert report["droid_cells"] + report["gated_cells"] == 170
    assert report["shared_tasks"] == (87 if SHARED else 0)  # a tree without the shared engine has none; + SPECIALIST/pick_place, SPECIALIST/sort_lego, the 7 YUBI_REAL2SIM tasks, the four ABC scenes



def test_registry_entries_merge_in_place(tmp_path):
    "merge_entries replaces or inserts top-level registry blocks and leaves every other byte alone."
    import yaml

    from realm.assets.registry_text import merge_entries

    path = tmp_path / "registry.yaml"
    path.write_text("apple/a:\n  usd: x\n  license: wrapped by\n    hand\nmug/m:\n  usd: y\n")
    original = path.read_text()
    assert merge_entries(path, {}) == [] and path.read_text() == original
    assert merge_entries(path, {"bottle/b": {"usd": "z"}, "mug/m": {"usd": "w"}}) == ["bottle/b"]
    text = path.read_text()
    assert text.startswith("apple/a:\n  usd: x\n  license: wrapped by\n    hand\nbottle/b:")
    assert yaml.safe_load(text) == {"apple/a": {"usd": "x", "license": "wrapped by hand"}, "bottle/b": {"usd": "z"},
                                    "mug/m": {"usd": "w"}}
    # a key holding a colon (usd:<file>) is replaced in place, not inserted again
    path.write_text("usd:a.usd:\n  mass: 1\nusd:b.usd:\n  mass: 2\n")
    assert merge_entries(path, {"usd:a.usd": {"mass": 3}}) == []
    assert path.read_text() == "usd:a.usd:\n  mass: 3\nusd:b.usd:\n  mass: 2\n"

@pytest.mark.parametrize("alias,mode", [("DROID", "joint"), ("DROID_ee_control", "ee_absolute"),
                                       ("DROID_ee_delta_control", "ee_delta")])
def test_droid_settings_aliases_resolve_control_and_explicit_override(alias, mode):
    import numpy as np

    from realm.environments.planner import build_plan

    def plan(control=None):
        return build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "Default", 1,
                          np.random.default_rng(1234), robot=alias, control=control).env_specs[0].robot

    resolved = plan()
    assert resolved.definition == "droid" and resolved.control == mode
    assert plan("joint").control == "joint"


def test_capacity_audit_exposes_language_and_legacy_task_gaps():
    from realm.benchmark_audit import audit

    report = audit()
    assert not report["original_parity_verified"]
    assert report["capacity"]["droid_tasks"] == 10  # the built REALM10 twins
    # the 1.x archive (realm/config/tasks/_legacy_1x): 100 DROID100 configs; the DROID release cut does not carry it
    archived = (ROOT / "realm/config/tasks/_legacy_1x").is_dir()
    assert report["capacity"]["archived_droid100_configs"] == (100 if archived else 0)
    bottle = [r for r in report["semantic_review"] if "REALM_DROID10_TWIN/pick_water_bottle" in r["task"]]
    assert not any("houseplant" in r["possible_absent_referents"] for r in bottle)  # curated twin cache
    assert report["generated_semantic_tasks"] or not SHARED   # the shared tasks without prompt variants


@pytest.mark.slow
def test_fast_yaml_preserves_runtime_configuration_values_and_mapping_order():
    import json
    from pathlib import Path

    import yaml

    from realm.environments.task_specs import TASKS
    from realm.assets.wrappers import REGISTRY_FILE
    from realm.config.io import load_yaml

    roots = [Path(__file__).resolve().parents[1] / "realm/config", TASKS]
    paths = {path for root in roots for path in root.rglob("*.yaml")
             if "_legacy_1x" not in path.parts and path.name != "camera_extrinsics.yaml"}
    paths.add(REGISTRY_FILE)
    for path in sorted(paths):
        content = path.read_text()
        assert json.dumps(load_yaml(content), default=str) == json.dumps(yaml.safe_load(content), default=str), path


def test_newton_shared_collision_buffers_scale_only_past_the_default():
    from realm.sim.presets import (DROID_TRIANGLE_PAIRS_PER_WORLD, NEWTON_TRIANGLE_PAIRS_DEFAULT,
                                   newton_triangle_pairs)

    # Default env counts keep Newton's own pipeline configuration (no collision_cfg at all).
    for num_envs in (1, 4, 16, 61):
        assert newton_triangle_pairs(num_envs) is None
    first = NEWTON_TRIANGLE_PAIRS_DEFAULT // DROID_TRIANGLE_PAIRS_PER_WORLD + 1
    assert newton_triangle_pairs(first - 1) is None
    assert newton_triangle_pairs(first) == first * DROID_TRIANGLE_PAIRS_PER_WORLD
    assert newton_triangle_pairs(192) == 192 * DROID_TRIANGLE_PAIRS_PER_WORLD


def test_newton_finger_mimic_knobs_default_on_and_parse():
    assert BimanualKnobs().newton_finger_mimic and BimanualKnobs().newton_eq_solref == 0.004
    knobs = BimanualKnobs.from_env({"BIMAN_NEWTON_FINGER_MIMIC": "0", "BIMAN_NEWTON_EQ_SOLREF": "0.002", "BIMAN_NEWTON_FINGER_KD": "150"})
    assert not knobs.newton_finger_mimic and knobs.newton_eq_solref == 0.002 and knobs.newton_finger_kd == 150
    assert BimanualKnobs().newton_finger_kd is None and not BimanualKnobs().newton_driven_followers
    assert BimanualKnobs(**knobs.as_dict()) == knobs


def test_find_hdri_accepts_installed_panoramas(tmp_path, monkeypatch):
    import realm.assets.registry_fetch as biman

    monkeypatch.setattr(biman, "ROOT", tmp_path)
    folder = tmp_path / "assets" / "third_party" / "droid_hdri"
    folder.mkdir(parents=True)
    (folder / "base__stack_cubes.png").write_bytes(b"\x89PNG")
    (tmp_path / "assets" / "third_party" / "polyhaven").mkdir()
    (tmp_path / "assets" / "third_party" / "polyhaven" / "studio_small_2k.hdr").write_bytes(b"#?RADIANCE")
    assert biman.find_hdri("base__stack_cubes").name == "base__stack_cubes.png"
    assert biman.find_hdri("studio_small").suffix == ".hdr"
    assert biman.find_hdri("missing") is None
    from realm.sim.background_plan import hdri_intensity, validate_background

    validate_background("hdri:base__stack_cubes", droid=True)
    assert hdri_intensity(folder / "base__stack_cubes.png") > 0


class _FakeWarpArray:
    def __init__(self, shape):
        import numpy as np

        self.data = np.zeros(shape, np.float32)
        self.size = self.data.size

    def numpy(self):
        return self.data.copy()

    def assign(self, values):
        self.data = values.copy()


def _fake_newton_manager(monkeypatch, n_eq=2):
    import sys
    import types

    model = types.SimpleNamespace(geom_solref=_FakeWarpArray((3, 5, 2)), geom_solimp=_FakeWarpArray((3, 5, 5)),
                                  eq_solref=_FakeWarpArray((3, n_eq, 2)))
    manager = types.SimpleNamespace(_solver=types.SimpleNamespace(mjw_model=model, model=types.SimpleNamespace()))
    physics = types.ModuleType("isaaclab_newton.physics")
    physics.NewtonManager = manager
    monkeypatch.setitem(sys.modules, "isaaclab_newton", types.ModuleType("isaaclab_newton"))
    monkeypatch.setitem(sys.modules, "isaaclab_newton.physics", physics)
    return model


def test_both_engines_newton_contact_tuning_write_the_same_rows_as_before(monkeypatch):
    """One MJWarp row writer (presets.set_mjwarp_model_rows) serves both engines with their own values
    (realm.sim.newton_setup.after_reset; the contact gap is stubbed here, tests/test_newton_setup.py pins it)."""
    import numpy as np

    from realm.sim import newton_setup

    monkeypatch.setattr(newton_setup, "set_newton_contact_gap", lambda: None)
    model = _fake_newton_manager(monkeypatch)
    newton_setup.after_reset(newton_setup.droid_tuning({}))
    assert np.all(model.eq_solref.data == np.float32([0.004, 1.0]))
    assert np.all(model.geom_solref.data == np.float32([0.004, 1.0]))
    assert np.all(model.geom_solimp.data == np.float32(newton_setup.NEWTON_GEOM_SOLIMP))

    model = _fake_newton_manager(monkeypatch)
    newton_setup.after_reset(newton_setup.droid_tuning({"REALM_NEWTON_GEOM_SOLREF": "off",
                                                        "REALM_NEWTON_EQ_SOLREF": "none"}))
    assert not model.geom_solref.data.any() and not model.eq_solref.data.any()

    model = _fake_newton_manager(monkeypatch)
    newton_setup.after_reset(newton_setup.shared_tuning(BimanualKnobs.from_env({"BIMAN_NEWTON_EQ_SOLREF": "0.002"}),
                                                        environ={}))
    assert np.all(model.geom_solref.data == np.float32([newton_setup.NEWTON_GEOM_SOLREF, 1.0]))
    assert np.all(model.geom_solimp.data == np.float32(newton_setup.NEWTON_GEOM_SOLIMP))
    assert np.all(model.eq_solref.data == np.float32([0.002, 1.0]))

    model = _fake_newton_manager(monkeypatch)
    newton_setup.after_reset(newton_setup.shared_tuning(BimanualKnobs.from_env({"BIMAN_NEWTON_FINGER_MIMIC": "0"}),
                                                        environ={}))
    assert model.geom_solref.data.any() and not model.eq_solref.data.any()

    model = _fake_newton_manager(monkeypatch, n_eq=0)  # no equality rows: skipped, no error
    newton_setup.after_reset(newton_setup.shared_tuning(BimanualKnobs(), environ={}))
    newton_setup.after_reset(newton_setup.droid_tuning({}))
    assert model.eq_solref.size == 0
