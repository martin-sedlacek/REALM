"""Every rotation conversion under ``realm/`` is classified once: what it converts and, for a simulator read, the
guard that ends a faulted env PHYSICS_NAN before the conversion sees it (the reads of tests/test_step_faults.py).

An audit of this tree's whole ``realm/`` (both engines and every robot): it names each converting file, so a release
cut that leaves some of them out leaves this audit out too.
"""
from __future__ import annotations

# ---- every rotation conversion of realm/, classified once ----------------------------------------------
_DROID = ("realm.environments.env_logic.checked_read",)
_SHARED = ("realm.geometry.checked_poses",)
_PLAN, _USD, _PROFILE = "plan or spec values", "authored USD attributes", "robot profile constants"
#: (file, function) -> (what it converts, the guard of a simulator read or None). A simulator read reaches the
#: conversion only through its guard, which ends a faulted env PHYSICS_NAN; the other sources never change at run time.
ROTATION_SITES = {
    ("realm/robots/droid_franka.py", "DroidFranka._warmup_ee_cmd"): ("simulator: EE pose in the root frame", _DROID),
    ("realm/environments/object_snapshot.py", "ObjectStateReader.read_arrays"): ("simulator: object poses", _DROID),
    ("realm/environments/predicates.py", "heading_delta"): ("simulator: object poses", _DROID + _SHARED),
    ("realm/environments/predicates.py", "yaw_delta"): ("simulator: object poses", _DROID + _SHARED),
    ("realm/environments/ladder.py", "_rest_frame"): ("simulator: the target's pose", _DROID + _SHARED),
    ("realm/metrics.py", "failure_events"): ("simulator: object poses (env.object_poses)", _DROID + _SHARED),
    ("realm/robots/definition.py", "RobotDefinition.ee_quat"): ("simulator: EE link pose", _DROID),
    ("realm/robots/definition.py", "RobotDefinition.finger_points"): ("simulator: finger link poses", _DROID),
    ("realm/robots/droid_control.py", "pose_deltas"): ("simulator: EE pose in the root frame", _DROID),
    ("realm/rollout.py", "robot_frame_ee_pose"): ("simulator: EE pose (EnvState)", _DROID),
    ("realm/sim/head_rig.py", "rig_anchor"): ("simulator: head-camera nominal pose", _SHARED),
    ("realm/sim/head_rig.py", "relocate_camera_rig"): ("simulator: head-camera nominal pose", _SHARED),
    ("realm/sim/shared_twins.py", "prim_pose"): ("simulator: object poses", _SHARED),
    ("realm/sim/frames.py", "aabb_bounds"): ("simulator: object poses (read_arrays)", _DROID),
    ("realm/sim/frames.py", "articulation_prim_pose"): ("simulator: object poses (read_arrays)", _DROID),
    ("realm/sim/solids.py", "SolidPour.reset"): ("simulator: pour source pose", _SHARED),
    ("realm/assets/shipped.py", "shipped_fields"): (_PLAN, None),
    ("realm/assets/usd_kinematics.py", "_frame"): (_USD, None),
    ("realm/environments/perturbations/structural.py", "_resize"): (_PLAN, None),
    ("realm/environments/shared_planner.py", "_resting"): (_PLAN, None),
    ("realm/environments/env_logic.py", "_yaw_of"): (_PLAN, None),
    ("realm/environments/rest_poses.py", "rest_orientation"): (_PLAN, None),
    ("realm/environments/interior.py", "rest_rotation"): (_PLAN, None),
    ("realm/environments/view_setup.py", "droid_camera"): (_PLAN, None),
    ("realm/environments/view_setup.py", "planned_aabb"): (_PLAN, None),
    ("realm/environments/view_setup.py", "shared_views"): (_PROFILE, None),
    ("realm/geometry.py", "compose_pose"): (_PLAN, None),
    ("realm/geometry.py", "quat_to_euler_xyz"): (_PLAN, None),
    ("realm/geometry.py", "quat_to_matrix_xyzw"): (_PLAN, None),
    ("realm/geometry.py", "rotate_extent"): (_PLAN, None),
    ("realm/inference/airoa0_client.py", "AIRoA0Client._trace"): ("policy output", None),
    ("realm/inference/airoa0_client.py", "AIRoA0Client.solve.residual"): ("policy output", None),
    ("realm/robots/droid_control.py", "_xml_rotation"): ("the reference Panda model file (panda.xml)", None),
    ("realm/inference/yubi_real2sim_client.py", "YubiRealToSimClient.attach"): (_PROFILE, None),
    ("realm/inference/yubi_real2sim_client.py", "YubiRealToSimClient.solve.residual"): ("policy output", None),
    ("realm/inference/yubi_real2sim_client.py", "YubiRealToSimClient.ready_targets"): (_PLAN, None),
    ("realm/inference/yubi_real2sim_client.py", "YubiRealToSimClient.request"):
        ("simulator: the joint state, through the hands' FK (non-finite worlds zeroed)", ("realm.shared_eval.SharedReads",)),
    ("realm/inference/yubi_real2sim_client.py", "clamp_row"): ("policy output", None),
    ("realm/inference/yubi_real2sim_client.py", "integrate"): ("policy output", None),
    ("realm/robots/g1_spec.py", "head_right_camera"): (_PROFILE, None),
    ("realm/robots/grippers.py", "Gripper.mount"): (_PROFILE, None),
    # the handheld pose reference: targets are policy output (finite_actions), resets the plan's start / hold joints
    ("realm/robots/handheld/controller.py", "PoseReference.step"): ("policy output", None),
    ("realm/robots/handheld/controller.py", "PoseReference.reset"): (_PLAN, None),
    ("realm/robots/occupancy.py", "pose_matrix"): (_PROFILE, None),
    ("realm/robots/yam.py", "YamRobot.camera_specs.camera"): (_PROFILE, None),
    ("realm/sim/frames.py", "aabb_centre"): (_PLAN, None),
    ("realm/sim/frames.py", "prim_origin"): (_PLAN, None),
    ("realm/sim/frames.py", "view_root_pose"): (_PLAN, None),
    ("realm/sim/g1_dynamics.py", "attach"): (_USD, None),
    ("realm/sim/object_usd.py", "effective_origin_offset"): (_USD, None),
    ("realm/sim/scene_plan.py", "mounting_desk_spec"): (_PLAN, None),
}


def _rotation_sites(root):
    "Every (file, qualified function) under realm/ calling Rotation.from_quat / from_matrix."
    import ast

    sites = set()

    def visit(node, stack, path):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, stack + [child.name], path)
                continue
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr in ("from_quat", "from_matrix")
                    and getattr(child.func.value, "id", None) == "Rotation"):
                sites.add((path, ".".join(stack) or "<module>"))
            visit(child, stack, path)

    for file in sorted((root / "realm").rglob("*.py")):
        visit(ast.parse(file.read_text()), [], file.relative_to(root).as_posix())
    return sites


def test_every_rotation_conversion_of_a_simulator_read_names_its_guard():
    import importlib
    from pathlib import Path

    assert _rotation_sites(Path(__file__).resolve().parents[1]) == set(ROTATION_SITES)
    for site, (source, guards) in ROTATION_SITES.items():
        assert source.startswith("simulator") == (guards is not None), site
        for guard in guards or ():
            module, name = guard.rsplit(".", 1)
            assert callable(getattr(importlib.import_module(module), name)), (site, guard)
