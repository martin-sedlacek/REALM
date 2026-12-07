"""The `sweep` marks (tests/_sweeps.py) only split the plan-heavy sweeps into a fast subset and `slow` rest:
`-m "slow or not slow"` still collects every case collected before the marks, and each sweep keeps its fast cases.
Every test whose cases come from a manifest, registry or filter has its case count pinned, and every skip that
depends on the machine names the suite entry that runs it un-skipped. Host only."""
from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from tests._sweeps import is_fast
from tests.run_suite import SUITE

ROOT = Path(__file__).resolve().parents[1]
#: Each sweep: (cases, fast cases).
SWEEPS = {
    "tests/test_gallery.py::test_change_lines_come_from_the_plan": (13, 7),
    "tests/test_light_body_plan.py::test_the_rule_does_not_consume_the_plan_rng": (2, 1),
    "tests/test_object_nouns.py::test_sb_noun_names_one_object_that_is_there": (10, 7),
    "tests/test_object_nouns.py::test_a_catalogue_draw_carries_the_catalogue_noun": (30, 7),
    "tests/test_object_nouns.py::test_twin_nouns_come_from_the_spawned_asset": (10, 7),
    "tests/test_object_nouns.py::test_base_instruction_names_the_main_and_target_objects": (10, 7),
    "tests/test_out_of_domain.py::test_twin_replacement_is_always_out_of_domain": (7, 4),
    "tests/test_sampling_rules.py::test_clutter_protects_shipped_categories_of_usd_wrappers": (10, 7),
    "tests/test_sampling_rules.py::test_reviewed_semantic_variants_survive_the_builder_and_change_only_language":
        (10, 7),
    "tests/test_placement_sampling.py::test_nearest_spot_on_a_turned_top_is_on_the_table_free_and_nearest": (16, 1),
    "tests/test_planner.py::test_every_cell_builds_or_refuses_only_when_gated": (170, 7),
    "tests/test_planner.py::test_same_seed_same_plan_json": (17, 7),
    "tests/test_planner.py::test_different_seed_different_plan": (16, 6),
    "tests/test_rest_poses.py::test_every_free_object_of_a_twin_plan_stands_on_a_stable_rest": (8, 5),
    "tests/test_scoring_batch.py::test_batched_common_predicates_and_progression_match_scalar": (52, 16),
    "tests/test_scoring_env.py::test_every_droid_cell_scores_each_env_as_the_legacy_ladder": (161, 7),
    "tests/test_scoring_env.py::test_every_droid_cell_reads_each_env_s_forces_as_that_env_run_alone": (161, 7),
    "tests/test_scoring_equivalence.py::test_shared_rubric_scores_as_the_legacy_default_path": (81, 29),
    "tests/test_shared_plan.py::test_every_bimanual_task_and_perturbation_round_trips_byte_identically": (2, 1),
    "tests/test_twin_checks.py::test_every_runnable_setting_changes_the_field_it_owns_and_default_changes_nothing":
        (16, 6),
    "tests/test_twin_embodiments.py::test_transfer_keeps_all_geometry_and_sampled_poses": (64, 6),
    "tests/test_twin_embodiments.py::test_droid_workspace_is_planned_and_reproducible": (16, 5),
    "tests/test_twin_embodiments.py::test_all_twin_perturbations_preserve_the_droid_draw_and_runtime_payload": (17, 7),
    "tests/test_view_rules.py::test_transferred_views_show_the_task_to_the_robot_that_looks": (12, 4),
    "tests/test_wave_rules.py::test_droid_plans_do_not_depend_on_the_wave_size": (4, 2),
    "tests/test_yam.py::test_yam_plans_replay_independently_of_wave_size": (136, 8),
}
#: sha256 of the sorted node ids of every sweep case before the marks (cffe9ae: 3f0cf4f + the drawer scoring cells
#: + the per-env contact cells; + the yubi_eval task type, the YAM crank profiles and the ABC scenes and rigs, only
#: added cases).
CASES_SHA256 = "70e5ecc8fa32e45a288d418a9162cd41b6e0c3734654e3b76a40e6cbbec2f637"
#: Tests whose cases come from a manifest, registry, catalogue, config glob or filter at collection time:
#: (source, cases). A change in the source that shrinks or grows one must show up here.
SOURCED = {
    "tests/test_backgrounds.py::test_room_pose_is_both_engines_old_pose": ("realm.sim.rooms.ROOMS", 4),
    "tests/test_shared_robots.py::test_robot_joint_layout_and_gripper_round_trip": ("realm.robots.g1.ROBOTS", 4),
    "tests/test_shared_robots.py::test_every_task_has_assets_rubric_and_serializable_plan":
        ("task_specs.list_tasks()", 87),
    "tests/test_shared_robots.py::test_plans_are_seeded_and_independent_of_wave_size": ("shared_planner.KINDS", 17),
    "tests/test_grippers.py::test_mass_and_servo_follow_the_sources": ("robots.grippers.GRIPPERS", 2),
    "tests/test_grippers.py::test_camera_looks_along_the_fingers": ("robots.grippers.GRIPPERS", 2),
    "tests/test_grippers.py::test_mirrored_fingers_map_through_the_shared_layout":
        ("manipulators.ROBOTS filtered to mounted grippers", 8),
    "tests/test_grippers.py::test_plans_build_and_record_the_gripper":
        ("manipulators.ROBOTS filtered to mounted grippers", 8),
    "tests/test_grippers.py::test_stock_robots_keep_their_plans":
        ("g1.DEX1_ROBOTS + yam.ROBOTS without mounted grippers", 8),
    "tests/test_inference_contracts.py::test_every_registered_policy_acts_through_a_fake_transport":
        ("inference.policy.POLICIES", 18),
    "tests/test_inference_contracts.py::test_the_registry_builds_what_make_policy_builds": ("manipulators.ROBOTS", 20),
    "tests/test_object_nouns.py::test_twin_nouns_come_from_the_spawned_asset":
        ("REALM_DROID10_TWIN dirs with default.yaml", 10),
    "tests/test_object_nouns.py::test_base_instruction_names_the_main_and_target_objects":
        ("REALM_DROID10_TWIN dirs with default.yaml", 10),
    "tests/test_object_nouns.py::test_sb_noun_names_one_object_that_is_there":
        ("REALM_DROID10_TWIN dirs with default.yaml", 10),
    "tests/test_object_nouns.py::test_a_catalogue_draw_carries_the_catalogue_noun":
        ("REALM_DROID10_TWIN dirs with default.yaml", 30),
    "tests/test_out_of_domain.py::test_twin_replacement_is_always_out_of_domain":
        ("SUPPORTED_TASKS filtered by droid_task_built, minus refused", 7),
    "tests/test_parked_tasks.py::test_a_task_runs_in_a_simulator_suite_exactly_when_availability_allows_it":
        ("SUPPORTED_TASKS (realm/eval.py)", 10),
    "tests/test_planner.py::test_every_cell_builds_or_refuses_only_when_gated":
        ("SUPPORTED_TASKS filtered by droid_task_built x SUPPORTED_PERTURBATIONS", 170),
    "tests/test_packed_scoring.py::test_packed_scoring_equals_the_scalar_reference":
        ("task_specs.list_tasks() + REALM_DROID10_TWIN glob, x shared_planner.KINDS for one task per type", 457),
    "tests/test_planner.py::test_same_seed_same_plan_json": ("SUPPORTED_PERTURBATIONS", 17),
    "tests/test_planner.py::test_different_seed_different_plan": ("SUPPORTED_PERTURBATIONS minus Default", 16),
    "tests/test_robot_definition_parity.py::test_settings_resolve": ("robots.definition.list_robot_settings()", 3),
    "tests/test_sampling_rules.py::test_clutter_protects_shipped_categories_of_usd_wrappers":
        ("config/twins/semantic_variants.yaml", 10),
    "tests/test_sampling_rules.py::test_reviewed_semantic_variants_survive_the_builder_and_change_only_language":
        ("config/twins/semantic_variants.yaml", 10),
    "tests/test_scoring_env.py::test_every_droid_cell_scores_each_env_as_the_legacy_ladder":
        ("e2e matrix manifest (DROID, droid_task_built), ready pairs", 161),
    "tests/test_scoring_env.py::test_every_droid_cell_reads_each_env_s_forces_as_that_env_run_alone":
        ("e2e matrix manifest (DROID, droid_task_built), ready pairs", 161),
    "tests/test_scoring_equivalence.py::test_shared_rubric_scores_as_the_legacy_default_path": ("stage_lists()", 81),
    "tests/test_scoring_equivalence.py::test_every_shared_stage_check_is_the_batch_value_per_row":
        ("stage_lists()", 27),
    "tests/test_scoring_equivalence.py::test_droid_progression_scores_as_the_legacy_ladder": ("task_progressions()", 9),
    "tests/test_scoring_equivalence.py::test_droid_scorer_scores_a_wave_as_the_legacy_ladders_per_env":
        ("task_progressions()", 9),
    "tests/test_one_ladder.py::test_droid_scorer_equals_the_frozen_droid_scorer": ("task_progressions() x (1, 3, 8)", 27),
    "tests/test_one_ladder.py::test_rubric_equals_the_frozen_rubric": ("stage_lists() x (1, 2, 9)", 81),
    "tests/test_shared_control.py::test_actions_land_on_named_joints_in_any_simulator_order":
        ("STOCK: g1 + yam (no mounted grippers) + unitree registries", 10),
    "tests/test_shared_control.py::test_gripper_opening_maps_to_finger_targets_at_both_extremes": ("STOCK", 10),
    "tests/test_shared_control.py::test_g1_command_delay_is_identity_without_a_fitted_delay":
        ("STOCK filtered to G1*", 6),
    "tests/test_shared_control.py::test_g1_rig_actuators_carry_the_profile_gains_and_identified_dynamics":
        ("realm.robots.g1.ROBOTS", 4),
    "tests/test_shared_control.py::test_official_g1_actuators_are_upstreams": ("realm.robots.unitree_g1.ROBOTS", 2),
    "tests/test_shared_control.py::test_finger_stroke_takes_the_documented_time_on_both_engines": ("STOCK", 10),
    "tests/test_shared_control.py::test_every_robot_provides_the_full_contract": ("manipulators.ROBOTS", 20),
    "tests/test_shared_control.py::test_knobs_are_passed_in_and_default_to_the_environment":
        ("manipulators.ROBOTS", 20),
    "tests/test_shared_env_core.py::test_table_heights_equal_the_constructor_rule_for_every_task":
        ("manipulators.ROBOTS", 20),
    "tests/test_task_templates.py::test_task_template_matches_uncached_normalization":
        ("task_specs.list_tasks()", 87),
    "tests/test_twin_embodiments.py::test_transfer_keeps_all_geometry_and_sampled_poses":
        ("REALM_DROID10_TWIN glob without drawers", 64),
    "tests/test_twin_embodiments.py::test_droid_workspace_is_planned_and_reproducible":
        ("REALM_DROID10_TWIN glob without drawers", 16),
    "tests/test_twin_embodiments.py::test_all_twin_perturbations_preserve_the_droid_draw_and_runtime_payload":
        ("shared_planner.KINDS", 17),
    "tests/test_twin_layout.py::test_built_twins_plan_no_two_free_objects_at_one_spot_unless_stacked":
        ("REALM_DROID10_TWIN glob", 10),
    "tests/test_twin_reach.py::test_built_twins_keep_scored_objects_in_reach": ("REALM_DROID10_TWIN glob", 10),
    "tests/test_unitree.py::test_official_joint_mapping_and_gripper_limits": ("realm.robots.unitree_g1.ROBOTS", 2),
    "tests/test_unitree.py::test_official_plans_are_reproducible_and_record_the_controller":
        ("unitree_g1.ROBOTS x shared_planner.KINDS", 34),
    "tests/test_yam.py::test_joint_layout_uses_names_and_mirrors_each_finger": ("realm.robots.yam.ROBOTS", 8),
    "tests/test_yam.py::test_shared_layout_preserves_g1_commands_and_state": ("realm.robots.g1.ROBOTS", 4),
    "tests/test_yam.py::test_yam_plans_replay_independently_of_wave_size": ("yam.ROBOTS x shared_planner.KINDS", 136),
    "tests/test_yam.py::test_yam_calibration_and_gain_profiles_match_the_branch": ("realm.robots.yam.ROBOTS", 8),
}
#: Every skip site (``file::function`` holding the skip, ``file::<module>`` for a file-level one) that depends on the
#: machine: (what is missing, the suite entry that runs it un-skipped, or None where none can). A skip that silently
#: never runs is the same defect as a sweep that silently shrinks.
MACHINE_SKIPS = {
    "tests/test_shared_robot_backend.py::_stage": ("pxr", "test_shared_robot_backend_container"),
    "tests/test_shared_robot_backend.py::test_newton_prop_edits": ("isaaclab", "test_shared_robot_backend_container"),
    "tests/test_shared_robot_backend.py::test_compiled_contact_order_reuses_indices_and_handles_identity_and_no_partners":
        ("torch", "test_shared_robot_backend_container"),
    "tests/test_shared_robot_backend.py::test_foam_ball_pours_are_rigid_and_only_pbd_liquid_refuses":
        ("torch", "test_shared_robot_backend_container"),
    "tests/test_shared_robot_backend.py::test_newton_collision_residual_detects_static_and_exempts_task_object_contacts":
        ("torch", "test_shared_robot_backend_container"),
    "tests/test_shared_robot_backend.py::test_newton_partner_columns_follow_the_configured_filters":
        ("torch", "test_shared_robot_backend_container"),
    "tests/test_manipulator_usd.py::<module>": ("pxr", "test_manipulator_usd"),
    "tests/test_handheld_usd.py::<module>": ("pxr", "test_handheld_usd"),
    "tests/test_body_offset_usd.py::<module>": ("pxr", "test_body_offset_usd"),
    "tests/test_body_offset_usd.py::_package": ("asset tree", "test_body_offset_usd"),
    "tests/test_body_offset_usd.py::test_physx_and_newton_variants_put_the_body_alike":
        ("asset tree", "test_body_offset_usd"),
    "tests/test_cell_classification.py::<module>": ("repo module", "test_cell_classification"),
    "tests/test_collider_gate.py::test_geometry_hash_follows_the_mesh": ("pxr", "test_collider_gate_container"),
    "tests/test_collider_gate.py::test_physics_and_scale_changes_invalidate_identical_meshes":
        ("pxr", "test_collider_gate_container"),
    "tests/test_collider_snapshot.py::_require_assets": ("pxr, asset tree", "test_collider_snapshot_container"),
    "tests/test_colliders.py::_stage_with_body": ("pxr", "test_colliders_container"),
    "tests/test_colliders.py::test_precise_colliders_measure_in_metres_after_scale": ("pxr", "test_colliders_container"),
    "tests/test_colliders.py::test_precise_manipulated_colliders_upgrades_deep_hulls_and_instances":
        ("pxr", "test_colliders_container"),
    "tests/test_coacd_child.py::<module>": ("coacd", "test_coacd_child"),
    "tests/test_coacd_pins.py::pins": ("pinned components", "test_coacd_pins"),
    "tests/test_coacd_pins.py::test_cached_components_match_pins": ("collider cache", "test_coacd_pins"),
    "tests/test_coacd_pins.py::test_installed_coacd_is_the_pinned_one": ("coacd", "test_coacd_pins_container"),
    "tests/test_coacd_child.py::test_newton_importer_reads_every_predicted_component": ("pxr, newton", "test_coacd_child"),
    "tests/test_colliders_usd.py::<module>": ("pxr", "test_colliders_usd"),
    "tests/test_wrappers.py::test_the_list_records_what_its_wrapper_measures":
        ("pxr, asset tree", "test_wrappers_container"),
    "tests/test_support_hulls.py::test_shipped_supports": ("pxr, coacd, asset tree", "test_support_hulls_container"),
    "tests/test_support_hulls.py::test_shipped_support_files_come_from_the_shipped_assets": (
        "asset tree", "test_support_hulls_container"),
    "tests/test_colliders_usd.py::test_registry_assets": ("asset tree", "test_colliders_usd"),
    "tests/test_custom_assets.py::test_compose_and_remeasure_with_pxr": ("pxr", "test_custom_assets_container"),
    "tests/test_droid_actuation.py::test_slew_step_is_the_numpy_reference": ("torch", "test_droid_actuation_torch"),
    "tests/test_droid_coupler_usd.py::<module>": ("pxr", "test_droid_coupler_usd"),
    "tests/test_droid_coupler_usd.py::stage": ("asset tree", "test_droid_coupler_usd"),
    "tests/test_inertial_compare_usd.py::<module>": ("pxr", "test_inertial_compare_usd"),
    "tests/test_inertial_compare_usd.py::usd_path": ("asset tree", "test_inertial_compare_usd"),
    "tests/test_droid_linkage_limits_usd.py::<module>": ("pxr", "test_droid_linkage_limits_usd"),
    "tests/test_droid_linkage_limits_usd.py::robot": ("asset tree", "test_droid_linkage_limits_usd"),
    "tests/test_droid_finger_usd.py::<module>": ("pxr", "test_droid_finger_usd"),
    "tests/test_droid_finger_usd.py::assets": ("asset tree", "test_droid_finger_usd"),
    "tests/test_droid_ik.py::<module>": ("mujoco", "test_droid_ik"),
    "tests/test_droid_ik.py::solver_factory": ("dm_control", "test_control_cpu"),
    "tests/test_droid_mujoco.py::<module>": ("mujoco", "test_droid_dynamics"),
    "tests/test_droid_mujoco.py::test_isolated_worker_solves_batches_and_keeps_zero_commands_stationary":
        ("dm_control on Linux", "test_control_cpu"),
    "tests/test_droid_mujoco.py::test_native_dm_robotics_effector_holds_zero_and_limits_nonzero_commands":
        ("dm_control on Linux", "test_control_cpu"),
    "tests/test_droid_mujoco.py::test_sharded_binary_workers_match_one_in_process_solver_per_env_bitwise":
        ("dm_control on Linux", "test_control_cpu"),
    "tests/test_droid_mujoco.py::test_mapper_reproduces_the_recorded_solves": ("dm_control on Linux", "test_control_cpu"),
    "tests/test_droid_torch.py::<module>": ("torch", "test_droid_torch"),
    "tests/test_droid_torch.py::test_joint_mode_effort_matches_the_per_env_reference_controller":
        ("mujoco", "test_droid_torch"),
    "tests/test_droid_torch.py::test_device_coriolis_graph_replays_the_eager_recursion_bit_for_bit":
        ("CUDA", "test_droid_coriolis_cuda"),
    "tests/test_droid_mujoco.py::test_device_coriolis_matches_the_reference_dynamics": ("torch", "test_droid_dynamics"),
    "tests/test_droid_torch.py::test_one_nan_env_leaves_the_others_coriolis_and_the_next_call_bit_for_bit":
        ("mujoco", "test_droid_torch"),
    "tests/test_fluid_usd.py::<module>": ("pxr", "test_fluid_usd"),
    "tests/test_g1_ik.py::dual_arm": ("casadi", "test_g1_ik_casadi"),
    "tests/test_g1_ik.py::test_weighted_moving_filter_is_unitrees_four_tap_average": ("casadi", "test_g1_ik_casadi"),
    "tests/test_gripper_usd.py::<module>": ("pxr", "test_gripper_usd"),
    "tests/test_hidden_physics.py::test_mass_rule_runs_before_the_scale": ("pxr", "test_hidden_physics_container"),
    "tests/test_hidden_physics.py::test_shared_engine_calls_the_same_implementation":
        ("torch", "test_hidden_physics_container"),
    "tests/test_mass_rule.py::_masses": ("repo file", "test_mass_rule"),
    "tests/test_mass_rule.py::_stage": ("pxr", "test_mass_rule_container"),
    "tests/test_mass_rule.py::test_every_registry_noun_resolves_to_a_class": ("Clara data path", "test_mass_rule"),
    "tests/test_mass_rule.py::test_mass_is_split_over_colliders_by_material": ("pxr", "test_mass_rule_container"),
    "tests/test_mass_rule_usd.py::<module>": ("pxr", "test_mass_rule_usd"),
    "tests/test_mass_rule_usd.py::test_plan_mass_equals_spawn_mass": ("asset tree", "test_mass_rule_usd"),
    "tests/test_newton_depth_cap.py::manager": ("warp", "test_newton_depth_cap_container"),
    "tests/test_newton_joint_limits.py::<module>": ("pxr", "test_newton_joint_limits"),
    "tests/test_newton_math.py::test_velocity_kernel_is_the_reference": ("warp", "test_newton_math_container"),
    "tests/test_newton_monitor.py::test_cooked_collision_bounds_ignore_visuals_and_follow_rotated_scaled_meshes":
        ("warp", "test_newton_monitor"),
    "tests/test_newton_monitor.py::test_monitor_preserves_state_and_accumulates_integration_failures":
        ("warp", "test_newton_monitor"),
    "tests/test_newton_monitor.py::test_monitor_reports_bodies_written_into_contact_at_the_first_step_only":
        ("warp", "test_newton_monitor"),
    "tests/test_newton_velocity_limit.py::test_cap_is_a_joint_space_impulse_the_parent_reacts_to":
        ("warp", "test_newton_velocity_limit"),
    "tests/test_newton_velocity_limit.py::test_mimic_group_is_capped_as_one_through_its_leader":
        ("warp", "test_newton_velocity_limit"),
    "tests/test_newton_velocity_limit.py::"
    "test_solver_holds_a_capped_joint_at_its_limit_and_leaves_the_others_bit_identical":
        ("warp", "test_newton_velocity_limit"),
    "tests/test_newton_worlds_builder.py::<module>": ("warp", "test_newton_worlds_builder"),
    "tests/test_observation_preparation.py::test_numpy_codec_preserves_exact_messages_and_decoded_ownership":
        ("msgpack", "test_observation_preparation_container"),
    "tests/test_perf.py::test_streaming_video_is_decodable_and_cleans_up": ("ffmpeg on PATH", None),
    "tests/test_placement_sampling.py::test_every_twin_placement_stands_entirely_on_its_support":
        ("repo file", "test_placement_sampling"),
    "tests/test_placement_sampling.py::test_the_banana_twin_plans_every_object_on_the_round_table":
        ("repo file", "test_placement_sampling"),
    "tests/test_placement_sampling.py::test_the_water_bottle_twin_plans_every_object_on_its_turned_table":
        ("repo file", "test_placement_sampling"),
    "tests/test_placement_sampling.py::test_twin_pick_spoon_v_sc_keeps_every_distractor_on_the_table":
        ("repo file", "test_placement_sampling"),
    "tests/test_placement_sampling.py::test_twin_push_switch_v_sc_puts_the_distractors_on_the_cabinet_top":
        ("repo file", "test_placement_sampling"),
    "tests/test_placement_sampling.py::test_twin_regressions_a_swapped_rescaled_or_turned_main_overlaps_nothing":
        ("repo file", "test_placement_sampling"),
    "tests/test_placement_sampling.py::test_twin_rotate_marker_plate_stands_on_the_counter_in_the_default_plan":
        ("repo file", "test_placement_sampling"),
    "tests/test_planner.py::test_all_default_plans_build_against_the_real_catalogue": ("repo file", "test_planner"),
    "tests/test_planner.py::test_v_aug_sharpens_and_brightens_as_often_as_it_blurs_and_darkens": ("cv2", None),
    "tests/test_prepared_assets.py::<module>": ("pxr", "test_prepared_assets"),
    "tests/test_sim_snapshots.py::<module>": ("torch", "test_sim_snapshots"),
    "tests/test_simready_newton_usd.py::<module>": ("pxr", "test_simready_newton_usd"),
    "tests/test_simready_newton_usd.py::_catalogue_paths": ("asset tree", "test_simready_newton_usd"),
    "tests/test_simready_newton_usd.py::test_every_shared_engine_registry_asset_keeps_its_colliders_on_newton":
        ("asset tree", "test_simready_newton_usd"),
    "tests/test_contact_material_usd.py::<module>": ("pxr", "test_contact_material_usd"),
    "tests/test_authored_attributes.py::test_a_small_stage_is_read_with_its_rules":
        ("pxr", "test_authored_attributes_container"),
    "tests/test_drawer_audit_usd.py::<module>": ("pxr", "test_drawer_audit_usd"),
    "tests/test_mass_two_evaluations_usd.py::<module>": ("pxr", "test_mass_two_evaluations_usd"),
    "tests/test_collider_authoring_usd.py::<module>": ("pxr", "test_collider_authoring_usd"),
    "tests/test_collider_authoring_usd.py::test_the_cabinet_carcass_is_the_only_twin_file_with_the_pattern":
        ("asset root", "test_collider_authoring_usd"),
    "tests/test_reference_rollouts_usd.py::<module>": ("pxr", "test_reference_rollouts_usd"),
    "tests/test_spawn_normalize_usd.py::<module>": ("pxr", "test_spawn_normalize_usd"),
    "tests/test_spawn_normalize_usd.py::test_newton_importer_reads_the_normalised_stage":
        ("warp", "test_spawn_normalize_usd"),
    "tests/test_twin_layout.py::<module>": ("repo module", "test_twin_layout"),
    "tests/test_twin_layout.py::test_a_cylinder_part_collides_as_the_prism_around_it": ("repo module", "test_twin_layout"),
    "tests/test_twin_layout.py::test_the_top_extent_is_measured_from_the_piece": ("repo module", "test_twin_layout"),
    "tests/test_twin_layout.py::test_the_top_shape_is_measured_from_the_piece": ("repo module", "test_twin_layout"),
    "tests/test_twin_reach.py::<module>": ("repo module", "test_twin_reach"),
    "tests/test_twin_recipe.py::test_the_committed_recipe_is_the_builders": ("pxr", "test_twin_recipe_usd"),
    "tests/test_twin_prepare_assets.py::<module>": ("pxr", "test_twin_prepare_assets"),
    "tests/test_twin_prepare_assets.py::test_the_twins_prepared_in_the_asset_root_are_the_validated_ones":
        ("asset tree", "test_twin_prepare_assets"),
    "tests/test_task_success.py::_rollouts": ("the ABC checkout's saved rollouts", "test_task_success"),
    "tests/test_unitree_usd.py::<module>": ("pxr", "test_unitree_usd"),
    "tests/test_yam_usd.py::<module>": ("pxr", "test_yam_usd"),
    "tests/test_yubi_real2sim.py::test_policy_image_is_yubi_real2sims": ("openpi_client", "test_yubi_real2sim"),
}
#: Skips decided by the task, plan or perturbation a case draws, not by the machine.
CASE_SKIPS = {
    "tests/test_mass_two_evaluations_usd.py::test_the_plan_and_the_physx_spawn_weigh_a_twin_object_alike":
        "not a registry stand-in, or a welded multi-body package",
    "tests/test_newton_slots.py::test_fixed_base_articulation_variants_refuse_clearly": "parked twin",
    "tests/test_object_nouns.py::test_a_catalogue_draw_carries_the_catalogue_noun": "perturbation refuses the task",
    "tests/test_object_nouns.py::test_sb_noun_names_one_object_that_is_there": "SB-NOUN picks a drawer or refuses",
    "tests/test_packed_scoring.py::compare": "the planner refuses the cell (parked twin, refused view or perturbation)",
    "tests/test_planner.py::plan": "parked twin",
    "tests/test_scoring_batch.py::test_batched_common_predicates_and_progression_match_scalar":
        "task type without a shared rubric",
    "tests/test_view_rules.py::test_transferred_views_show_the_task_to_the_robot_that_looks": "refused view",
}
#: What only the container (or the DM Robotics control venv) provides: such a skip's entry is not a host entry.
CONTAINER_ONLY = ("pxr", "torch", "warp", "casadi", "mujoco", "dm_control", "msgpack", "asset tree")
FILES = sorted({name.split("::")[0] for name in (*SWEEPS, *SOURCED)})


def _skip_sites() -> set:
    "Every function (or module body) under tests/ that calls pytest.skip / importorskip or carries a skipif."
    sites = set()
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text())
        scopes = [("<module>", [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))])]
        scopes += [(n.name, [n]) for n in tree.body if isinstance(n, ast.FunctionDef)]
        for name, nodes in scopes:
            calls = (c for n in nodes for c in ast.walk(n) if isinstance(c, ast.Call))
            if any(getattr(c.func, "attr", None) in ("skip", "importorskip", "skipif") for c in calls):
                sites.add(f"tests/{path.name}::{name}")
    return sites


def _runs(entry, file) -> bool:
    "Whether suite ``entry`` runs ``file``: named in its argv, or by the script it runs (test_control_cpu)."
    argv = SUITE[entry]["argv"]
    return file in {arg.split("::")[0] for arg in argv} or file in (ROOT / argv[0]).read_text()


def _collect(*marker) -> list:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *marker,
                          *FILES], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if "::" in line]


def _cases(ids, sweep):
    return [i for i in ids if i.split("[")[0] == sweep]


@pytest.mark.slow
def test_the_marks_keep_every_case_and_each_sweep_its_fast_subset_and_sourced_counts_hold():
    every, unmarked, fast = _collect("-m", "slow or not slow"), _collect(), set(_collect("-m", "not slow"))
    assert sorted(every) == sorted(unmarked)
    swept = sorted(i for i in every if i.split("[")[0] in SWEEPS)
    assert hashlib.sha256("\n".join(swept).encode()).hexdigest() == CASES_SHA256
    counts = {sweep: (len(_cases(every, sweep)), len(_cases(fast, sweep))) for sweep in SWEEPS}
    assert counts == SWEEPS
    assert {test: len(_cases(every, test)) for test in SOURCED} == {test: n for test, (_, n) in SOURCED.items()}


def test_every_machine_dependent_skip_names_the_suite_entry_that_runs_it():
    assert _skip_sites() == set(MACHINE_SKIPS) | set(CASE_SKIPS) and not set(MACHINE_SKIPS) & set(CASE_SKIPS)
    for site, (missing, entry) in MACHINE_SKIPS.items():
        if entry is None:
            continue
        assert _runs(entry, site.split("::")[0]), (site, entry)
        if any(need in missing for need in CONTAINER_ONLY):
            assert not SUITE[entry].get("local"), (site, entry)
    assert sorted(site for site, (_, entry) in MACHINE_SKIPS.items() if entry is None) == [
        "tests/test_perf.py::test_streaming_video_is_decodable_and_cleans_up",
        "tests/test_planner.py::test_v_aug_sharpens_and_brightens_as_often_as_it_blurs_and_darkens"]


def test_a_case_is_fast_when_one_listed_case_matches_all_its_keys():
    fast = [dict(task="put", kind="V-SC"), dict(seed=0)]
    assert is_fast(dict(task="put", kind="V-SC", n=2), fast)
    assert is_fast(dict(task="pick", seed=0), fast)
    assert not is_fast(dict(task="put", kind="SB-VRB"), fast)
    assert not is_fast(dict(task="put"), fast)
    assert not is_fast(dict(task="put", kind="V-SC"), [])
