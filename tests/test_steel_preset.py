"""The ``steel`` preset (Steel 0.2 in Newton) is one solver option of the Newton family; host-only checks."""
from __future__ import annotations

from realm.sim import presets, shared_backend
from realm.sim.newton_steel import STEEL_ARTICULATION_ROWS, STEEL_OPTIONS


def test_steel_preset_is_newton_family_with_ovrtx_and_droid_timing():
    preset = presets.resolve_preset("steel")
    assert (preset.physics, preset.renderer) == ("newton_steel", "ovrtx")
    assert preset.physics_family == "newton" and preset.slews_targets
    assert (preset.physics_dt, preset.decimation) == (presets.DROID_PHYSICS_DT, presets.DROID_DECIMATION)
    assert not preset.light_in_place and not preset.needs_kit


def test_shared_engine_selects_steel_by_preset_or_physics():
    assert shared_backend.resolve("steel") == shared_backend.Backend("newton_steel", "ovrtx")
    assert shared_backend.resolve(physics="steel").physics == "newton_steel"
    assert shared_backend.resolve("steel").family == "newton"


def test_existing_presets_unchanged():
    assert presets.PRESETS["newton"].physics == "newton_mjwarp"
    assert presets.PRESETS["physx"].physics == "isaacsim_physx"
    assert presets.DEFAULT_PRESET == "physx"


def test_steel_options_follow_the_porting_guide():
    # Off by default in Steel; REALM's MuJoCo-Warp / PhysX paths enforce all three.
    assert STEEL_OPTIONS["enable_joint_limits"] and STEEL_OPTIONS["enable_joint_velocity_limits"]
    assert STEEL_OPTIONS["enable_joint_friction"]
    # Effort limits bound the whole drive reaction only with drive rows.
    assert STEEL_OPTIONS["drive_mode"] == "rows"
    # Capacity overflow drops rows silently unless watermarks are on; >= 1.3x the largest robot (Unitree 132 rows).
    assert STEEL_OPTIONS["row_watermark"] and STEEL_ARTICULATION_ROWS >= 172
    # Held objects: friction anchors, no contact warm start (tuning guide 4.6).
    assert STEEL_OPTIONS["friction_anchor_beta"] is None and not STEEL_OPTIONS["contact_warmstart"]
    assert 0.0 < STEEL_OPTIONS["baumgarte"] <= 0.5


def test_world_overflow_reads_steel_flags_per_world_and_global():
    from types import SimpleNamespace

    import numpy as np

    from realm.sim import newton_steel

    class Flags:
        def __init__(self, values):
            self.values = np.asarray(values, bool)

        def numpy(self):
            return self.values

    try:
        assert newton_steel.world_overflow(3) is None          # no Steel solver: nothing to report
        newton_steel.set_steel_active(True, SimpleNamespace(constraint_overflow=Flags([0, 1, 0, 0])))
        assert newton_steel.world_overflow(3).tolist() == [False, True, False]
        newton_steel.set_steel_active(True, SimpleNamespace(constraint_overflow=Flags([0, 0, 0, 1])))
        assert newton_steel.world_overflow(3).tolist() == [True, True, True]   # a global row marks every world
    finally:
        newton_steel.set_steel_active(False)
    assert not newton_steel.steel_active() and newton_steel.world_overflow(3) is None


def test_free_body_rows_are_sized_from_the_busiest_world():
    from realm.sim.newton_steel import free_bodies_per_world, free_body_rows

    FREE = 7
    #          world:  0  0  0  1  1  -1(global)  0 (revolute)
    types = [FREE, FREE, FREE, FREE, FREE, FREE, 1]
    worlds = [0, 0, 0, 1, 1, -1, 0]
    assert free_bodies_per_world(types, worlds, FREE) == 4          # 3 in world 0 + the global one
    assert free_bodies_per_world([1, 1], [0, 0], FREE) == 0
    assert free_body_rows(0) == 1024 and free_body_rows(12) == 1024  # floor
    assert free_body_rows(40) == int(__import__("math").ceil(1.3 * 64 * 40))   # 3328 rows for a V-SC clutter world


def test_overflow_counters_fill_the_solver_overflow_columns():
    from realm.sim import solver_overflow
    from realm.sim.newton_steel import overflow_counters

    marks = dict(articulation_raw_high_water=75, free_body_raw_high_water=369, contact_high_water=78)
    counters = overflow_counters(marks, [0, 1, 0, 0], (256, 1024))
    overflow = solver_overflow.per_env(counters, 3)
    assert overflow.dropped.tolist() == [False, True, False]
    assert overflow.fields(1) == dict(constraint_rows_dropped=True, nefc_peak=444, nefc_overflow_substeps=1,
                                      ncon_peak=78, ncon_overflow_substeps=0)
    assert solver_overflow.per_env(overflow_counters(marks, [0, 0, 0, 1], (256, 1024)), 3).dropped.all()


def test_pad_box_fits_the_scaled_mesh_bounds_in_the_shape_frame():
    import numpy as np

    from realm.sim.newton_steel import pad_box, quat_rotate_xyzw

    verts = np.array([[0.0, 0.0, 0.0], [0.02, 0.01, 0.004], [0.01, -0.01, 0.0]])
    pos, quat, half = pad_box(verts, (1.0, 2.0, 1.0), (0.1, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    assert np.allclose(half, (0.01, 0.02, 0.002)) and np.allclose(pos, (0.11, 0.0, 0.002))
    # A rotated shape frame moves the centre along the rotated axes; the box keeps the frame's rotation.
    q = (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))                  # 90 deg about z
    pos, quat, half = pad_box(verts, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), q)
    assert np.allclose(pos, quat_rotate_xyzw(q, (0.01, 0.0, 0.002))) and np.allclose(pos, (0.0, 0.01, 0.002))
    assert np.allclose(quat, q) and np.allclose(half, (0.01, 0.01, 0.002))
    flat = pad_box([[0, 0, 0], [0.01, 0.01, 0]], (1, 1, 1), (0, 0, 0), (0, 0, 0, 1))[2]
    assert flat[2] == 1.0e-4                                               # a flat pad still gets thickness


def test_gripper_dofs_match_the_configured_joint_names_and_patterns():
    from realm.sim.newton_steel import gripper_dofs

    labels = ["/World/envs/env_0/Robot/panda_joint7", "/World/envs/env_0/Robot/finger_joint",
              "/World/envs/env_0/Robot/left_inner_finger_joint", "/World/envs/env_0/Robot/right_inner_finger_joint",
              "/World/envs/env_0/obj/free_joint", "/World/envs/env_1/Robot/finger_joint"]
    qd_start = [0, 1, 2, 3, 4, 10, 11]                     # the free joint has 6 DOFs
    patterns = ["finger_joint", ".*_inner_finger_joint"]
    assert gripper_dofs(labels, qd_start, patterns) == [1, 2, 3, 10]
    assert gripper_dofs(labels, qd_start, []) == []
    assert gripper_dofs(labels, qd_start, ["inner_finger_joint"]) == []   # a full match, not a substring
