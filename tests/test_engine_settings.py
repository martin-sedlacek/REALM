"""Small shared settings: backend selection rules, PhysX settings, reset settle and seeds are one
definition for both engines with each engine's current values."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.engine import NEWTON_SUBSTEPS
from realm.config.shared import CONTROL_HZ, DEFAULT_SEED, SETTLE_S, settle_steps
from realm.sim import presets
from realm.sim import shared_backend as backend
from tests._registered import SHARED, needs_shared, profiles, registered

ROOT = Path(__file__).resolve().parents[1]


def test_backend_selection_shares_the_preset_rules():
    assert backend.RENDERERS is presets.RENDERERS
    assert set(backend.PHYSICS) <= set(presets.PHYSICS_BACKENDS)
    for physics in backend.PHYSICS:
        for renderer in presets.RENDERERS:
            shared_ok = droid_ok = True
            try:
                backend.Backend(physics, renderer)
            except ValueError:
                shared_ok = False
            try:
                presets.validate_combination(physics, renderer)
            except ValueError:
                droid_ok = False
            assert shared_ok == droid_ok, (physics, renderer)
            if shared_ok:
                b = backend.Backend(physics, renderer)
                assert b.family == presets.physics_family(physics)
                assert b.needs_kit == presets.needs_kit(physics, renderer)
    with pytest.raises(ValueError, match="OVRTX is kitless"):
        backend.Backend("isaacsim_physx", "ovrtx")


def test_physx_settings_keep_each_engines_values():
    assert presets.DROID_PHYSX == dict(bounce_threshold_velocity=0.01, friction_correlation_distance=0.00625)
    knobs = SimpleNamespace(friction_corr=0.025, bounce=0.2, contact_last=True)
    assert presets.shared_physx(knobs) == dict(enable_ccd=True, friction_correlation_distance=0.025,
                                               bounce_threshold_velocity=0.2, solve_articulation_contact_last=True)


def test_reset_settle_is_seconds_in_both_engines():
    from realm.config.shared import SCENE_SETTLE_S

    SHARED_SETTLE_S = SCENE_SETTLE_S["table"]

    assert settle_steps(SETTLE_S, CONTROL_HZ) == 30                  # DROID's 30 held control steps
    for hz in (15, 30, 50, 60):                                       # the shared engine's int(s * hz)
        for seconds in (SHARED_SETTLE_S, 0.3):
            assert settle_steps(seconds, hz) == int(seconds * hz)


@pytest.mark.parametrize("task", ["REALM_DROID10_TWIN/pick_spoon/default.yaml", "G1/put_fruit_on_plate"])
@needs_shared
def test_twin_transfers_reset_like_droid(monkeypatch, task):
    from realm.config.shared import SCENE_SETTLE_S
    from realm.sim.step_rules import reset_settle_s
    from tests.fakes import task_env as harness

    SHARED_SETTLE_S = SCENE_SETTLE_S["table"]
    assert reset_settle_s({"droid_twin": {}}) == SETTLE_S == SCENE_SETTLE_S["droid_desk"]   # a DROID desk scene
    assert reset_settle_s({}) == reset_settle_s(None) == SHARED_SETTLE_S                    # a shared table scene
    module, journal = harness.load(monkeypatch)
    env, scene = harness.build(monkeypatch, module, journal, task)
    twin = env.shared_plan.twin
    assert twin == task.startswith("REALM_DROID10_TWIN/")             # a twin's wave dict carries the DROID scene
    env.reset()
    settle = journal[:journal.index(("sim", "forward"))]
    steps = [entry for entry in settle if entry[:2] == ("sim", "step")]
    assert len(steps) == settle_steps(SETTLE_S if twin else SHARED_SETTLE_S, env.control_hz) * env.decimation
    after = settle[max(k for k, entry in enumerate(settle) if entry[:2] == ("sim", "step")) + 1:]
    zeroed = [entry[0] for entry in after if entry[1] == "write_root_velocity_to_sim_index"]
    assert zeroed == (list(env.objects) if twin else [])            # a twin's movable objects end the settle at rest
    for name in zeroed:
        _, _, written = scene[f"obj_{name}"].calls[-1]
        assert not np.any(written["root_velocity"])


def _contact_refresh_s(physics_hz, substeps, decimation):
    "Longest time between two collision passes (newton_manager.py:1687: top of the tick, then every N substeps)."
    solver_dt = 1.0 / (physics_hz * substeps)
    if decimation <= 0 or decimation >= substeps:
        return substeps * solver_dt
    marks = [0] + [i + 1 for i in range(substeps) if (i + 1) % decimation == 0 and i + 1 < substeps] + [substeps]
    return max(b - a for a, b in zip(marks, marks[1:])) * solver_dt


def test_newton_contacts_refresh_at_one_rate_in_both_engines():
    # 2026-11-14: the shared engine collided once per 120 Hz tick, DROID once per 240 Hz tick. A prop
    # dropped at reset reached its support 4.8 mm deep before the first contact (DROID 0.4 mm) and
    # pick_spoon's half lemon was thrown off its plate on every shared profile.
    # P5c: DROID ticks at 120 Hz like the shared rigs and collides on every 2nd of its 4 substeps.
    droid_hz = 1.0 / presets.DROID_PHYSICS_DT
    droid = presets.newton_collision_decimation(droid_hz, NEWTON_SUBSTEPS)
    assert droid == 2
    limit = 1.0 / presets.NEWTON_COLLIDE_HZ
    assert _contact_refresh_s(droid_hz, NEWTON_SUBSTEPS, droid) == pytest.approx(limit)
    for key, profile in profiles().items():
        robot = profile()
        decimation = presets.newton_collision_decimation(robot.physics_hz, NEWTON_SUBSTEPS)
        assert _contact_refresh_s(robot.physics_hz, NEWTON_SUBSTEPS, decimation) <= limit + 1e-12, key
        assert 0 <= decimation < NEWTON_SUBSTEPS, key      # Isaac Lab ignores a value >= num_substeps
    assert presets.newton_collision_decimation(120, 4) == 2         # the 120 Hz rigs: every 2nd of 4 substeps
    assert presets.newton_collision_decimation(60, 8) == 2
    assert presets.newton_collision_decimation(480, 1) == 0
    with pytest.raises(ValueError):
        presets.newton_collision_decimation(0, 4)


def test_one_contact_gap_covers_the_reset_drop_between_two_collision_passes(monkeypatch):
    # 2026-11-14: shapes carried 0, 2 or 10 mm depending on the source asset; a SimReady prop on the SimReady
    # desk (0 + 0) was first seen up to 2.6 mm deep. Every pair is now found before it touches.
    from pathlib import Path

    from realm.config.shared import NEWTON_SPAWN_DROP_M

    landing_speed = (2 * 9.81 * NEWTON_SPAWN_DROP_M) ** 0.5
    assert 2 * presets.NEWTON_CONTACT_GAP >= landing_speed / presets.NEWTON_COLLIDE_HZ
    monkeypatch.setenv("REALM_NEWTON_CONTACT_GAP", "authored")
    assert presets.set_newton_contact_gap() is None                 # the per-asset values, for probes
    monkeypatch.setenv("REALM_NEWTON_CONTACT_GAP", "-0.001")
    with pytest.raises(ValueError):
        presets.set_newton_contact_gap()
    sim = Path(presets.__file__).parent
    assert "set_newton_contact_gap()" in (sim / "newton_setup.py").read_text()
    # The one builder writes it after sim.reset(), through the Newton preset's hooks.
    from realm.sim import newton_setup

    assert presets.PRESETS["newton"].reset_hooks.after is newton_setup.after_reset
    assert "hooks.after(" in (sim / "scene_builder.py").read_text()


@pytest.mark.parametrize("family", ["physx", "newton"])
@needs_shared
def test_the_shared_env_tunes_newton_around_sim_reset(monkeypatch, family):
    "Newton's pad links are named before sim.reset() builds the model; the tuning and contact gap follow it."
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    harness.open_env(monkeypatch, module, journal, "G1/put_fruit_on_plate", family=family)
    around = [entry for entry in journal if entry[0] in ("newton", "sim")]
    assert around == ([("newton", "before_reset"), ("sim", "reset"), ("newton", "after_reset")]
                      if family == "newton" else [("sim", "reset")])


def test_collide_rate_probe_knob_only_changes_the_default(monkeypatch):
    monkeypatch.setenv("REALM_NEWTON_COLLIDE_HZ", "120")           # the shared engine before 2026-11-14
    assert presets.newton_collision_decimation(120, 4) == 0
    assert presets.newton_collision_decimation(120, 4, collide_hz=240) == 2
    monkeypatch.setenv("REALM_NEWTON_COLLIDE_HZ", "480")
    assert presets.newton_collision_decimation(120, 4) == 1
    assert presets.newton_collision_decimation(240, 2) == 1
    monkeypatch.delenv("REALM_NEWTON_COLLIDE_HZ")
    assert presets.newton_collision_decimation(120, 4) == 2


def test_both_engines_hand_the_collide_rate_to_newton(monkeypatch):
    seen = []
    monkeypatch.setattr(presets, "newton_mjwarp_cfg", lambda *a, **kw: seen.append(kw) or kw)
    backend.physics_cfg(backend.resolve("newton"), SimpleNamespace(), 1, physics_hz=120)
    backend.physics_cfg(backend.resolve("newton"), SimpleNamespace(), 1, physics_hz=None)   # the launch probe
    presets.build_physics_cfg(presets.PRESETS["newton"])
    assert [kw["collision_decimation"] for kw in seen] == [2, 0, 2]
    assert seen[0]["num_substeps"] == seen[2]["num_substeps"] == NEWTON_SUBSTEPS
    with pytest.raises(TypeError):
        backend.physics_cfg(backend.resolve("newton"), SimpleNamespace(), 1)        # the rate is never implied
    if not SHARED:                                                  # the shared env's half needs its engine
        return
    from realm.sim import launcher
    from tests.fakes import task_env as harness

    module, _ = harness.load(monkeypatch)
    monkeypatch.setattr(launcher, "_BACKEND", backend.resolve("newton"))
    seen.clear()
    with pytest.raises(harness.Stop):                               # the shared env starts its simulation
        harness.construct(module, "G1/put_fruit_on_plate", family="newton")
    physics_hz = profiles()["G1D"]().physics_hz
    cfg, = harness.SimulationContext.built
    assert cfg.dt == 1 / physics_hz and cfg.physics is seen[0]
    decimation = presets.newton_collision_decimation(physics_hz, NEWTON_SUBSTEPS)
    assert seen[0]["collision_decimation"] == decimation == 2


def test_one_default_seed_everywhere():
    "D7: 1234 at every entry, robot and request, and for a launch without --seed (DROID or shared)."
    import inspect

    from realm.environments.planner import PlanRequest
    from realm.run_config import DEFAULT_ROBOT, ENTRY_DEFAULTS, RunConfig, entry_defaults
    from realm.sim import launcher

    assert DEFAULT_SEED == 1234 and RunConfig().seed == DEFAULT_SEED
    assert not any("seed" in row for row in ENTRY_DEFAULTS.values())
    assert {entry_defaults(entry, robot)["seed"] for entry in DEFAULT_ROBOT for robot in registered("DROID", "G1D", "YAM")
            if entry != "campaign" or robot != "DROID"} == {DEFAULT_SEED}
    assert PlanRequest.__dataclass_fields__["seed"].default == DEFAULT_SEED
    assert inspect.signature(launcher.seed_from_args).parameters["default"].default == DEFAULT_SEED
    assert not hasattr(launcher, "LAUNCH_SEED")
