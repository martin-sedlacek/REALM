"""The test suite driver: tier 1 on the host, tier 2 inside the container on a GPU.

    python tests/run_suite.py --only local --strict --out tmp/suite/results.json \
        --junit-xml tmp/suite/results.xml                      # tier 1, any laptop, ~10 s
    python tests/run_suite.py --jobid <slurm id> --level smoke --strict ...   # tier 2
    python tests/run_suite.py --list                           # what is in the suite

TWO KINDS OF TEST. pytest-style modules are run as `python -m pytest -q <file>` and judged on
pytest's summary line. Script-style modules print their own verdict -- `PASSED -- ...` or
`FAILED -- N problem(s)` -- and are judged on that line. Do NOT run `pytest tests/` on the whole
directory: the script-style drivers boot a simulator in a child process when executed, and some of
their helpers are not collectable.

WHAT COUNTS AS A PASS, AND WHAT DOES NOT. Never a child's exit code: Kit exits 0 after an
unhandled exception and can segfault at teardown after a pass, so the status carries no
information; it is recorded, never gated on. Two things are gateable:

  * `--strict` makes THIS DRIVER's status mean "every test I ran ended PASS or SKIP".
  * `--junit-xml` writes a JUnit report ONCE, after the last test. Its ABSENCE means the driver
    itself died (OOM, walltime, node failure), which no exit code can tell you.

Tier 2 entries run through ./scripts/run_apptainer.sh (REALM_SIF + REALM_DATA_PATH set), inside
`srun --jobid <id> --overlap` when --jobid is given, on the current node otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from tests.conftest import host_environment  # noqa: E402

# pytest -q prints one summary line: "3 passed in 0.04s", "1 failed, 2 passed in 0.1s",
# "2 passed, 1 warning in 0.1s", "1 error in 0.1s", "no tests ran in 0.01s". Failure patterns
# come first because the first matching pattern wins.
PYTEST_VERDICT = [(r"^(?:\d+ \w+, )*\d+ (?:failed|errors?)\b", "FAIL"),
                  (r"^no tests ran\b", "FAIL"),
                  (r"^ERROR: ", "FAIL"),
                  (r"^(?:\d+ \w+, )*\d+ passed\b", "PASS")]
PYTEST_CELLS = r"^(?:FAILED|ERROR) .*"
SCRIPT_VERDICT = [(r"^FAILED -- \d+ problem", "FAIL"), (r"^PASSED -- ", "PASS")]
CELL_LINES = (r"^(?:--- .*|Ran evaluation for .*|CRASHED during .*|  \w+_(?:csv|parquet|jsonl): \w+.*|"
              r"  -> (?:PASS|FAIL|CRASH|PARTIAL|NO_ARTIFACTS|NOT_IMPL|UNDECLARED_NOT_IMPL|"
              r"REFUSAL_GONE|REFUSED|EXECUTION_FAILED)\b.*)$")


def _pytest(file, note, timeout=300):
    return dict(argv=[file], pytest=True, local=True, needs_gpu=False, needs_server=False,
                timeout=timeout, tier="local", verdict=PYTEST_VERDICT, cells=PYTEST_CELLS, note=note)


def _script_local(file, note, timeout=120):
    return dict(argv=[file], local=True, needs_gpu=False, needs_server=False, timeout=timeout,
                tier="local", verdict=SCRIPT_VERDICT, cells=r"^\[\d+\] .*", note=note)


def _asset(file, note, timeout=300):
    return dict(argv=[file], pytest=True, needs_gpu=False, needs_server=False,
                timeout=timeout, tier="assets", verdict=PYTEST_VERDICT, cells=PYTEST_CELLS, note=note)


def _gpu(argv, note, timeout=1800, tier="medium", cells=CELL_LINES, needs_server=False, verdict=SCRIPT_VERDICT):
    return dict(argv=argv, needs_gpu=True, needs_server=needs_server, timeout=timeout,
                tier=tier, verdict=verdict, cells=cells, note=note)


SUITE = {
    "test_solid_overlap": _pytest("tests/test_solid_overlap.py", "no plan writes one solid inside another; an authored overlap moves to the nearest free spot without a draw."),
    "test_solid_overlap_yam": _pytest("tests/test_solid_overlap_yam.py", "a transferred twin plans no object inside the YAM rig standing there."),
    "test_newton_matrix": _pytest("tests/test_newton_matrix.py", "Newton matrix source identities, complete evidence and explicit exclusions."),
    "test_env_private_reads": _pytest("tests/test_env_private_reads.py", "tooling/, tests/ and packages/ read only private env names an env class defines (F5: a removed name fails on the host, not the GPU)."),
    "test_view_rules": _pytest("tests/test_view_rules.py", "Plan-time view rules shared by DROID and the shared embodiments: frustum, measured robot occupancy, line of sight, V-VIEW redraws and the measured visibility refusal."),
    "test_view_rules_shared": _pytest("tests/test_view_rules_shared.py", "Measured robot occupancy (every robot and gripper) matches the checked-in robot assets."),
    "test_twin_checks": _pytest("tests/test_twin_checks.py", "Newton matrix application rules: plan effect per setting, spawned-scene verdicts, policy-camera frustum visibility, light response."),
    "test_twin_engines": _pytest("tests/test_twin_engines.py", "Twin cell engine read-backs: PhysX collider bounds from USD primitives, tilt, the host monitor's near-spawn rule, saved-plan reuse across engines."),
    "test_newton_monitor": _asset("tests/test_newton_monitor.py", "graph-safe read-only solver reductions accumulate state/speed failures."),
    "test_newton_velocity_limit": _asset("tests/test_newton_velocity_limit.py", "CPU SolverMuJoCo holds a capped joint at its velocity limit as PhysX does; other joints bit-identical."),
    "test_newton_joint_limits": _asset("tests/test_newton_joint_limits.py",
                                       "Newton spawn authoring: task-object joint limits at the contact solref / solimp."),
    "test_newton_contact_integrity": _gpu(["tests/test_newton_contact_integrity.py", "--out", "/logs/newton_contact_integrity.json"], "seeded shallow cup/table impacts stay finite without contact ejections.", tier="fast"),
    "test_compatibility_report": _pytest("tests/test_compatibility_report.py", "compatibility reports reject mixed settings, incomplete corpora and hidden retries."),
    "test_physics_probe": _pytest("tests/test_physics_probe.py", "collider probes stay fully on the actual support before physics acceptance."),
    "test_camera_resolution": _pytest("tests/test_camera_resolution.py", "fixed camera presets and calibrated projection across every supported view."),
    "test_viewer": _pytest("tests/test_viewer.py", "viewer filters, legacy report names and dashboard selection across reruns."),
    "test_parallel_smoothness": _pytest("tests/test_parallel_smoothness.py", "bit-identical threaded SPARC columns, NumPy error settings and worker cleanup."),
    "test_task_templates": _pytest("tests/test_task_templates.py", "exact task normalization, content freshness and independent cached templates."),
    "test_knobs": _pytest("tests/test_knobs.py", "knob groups, plan-knob task edits, stand-in shapes and the registry import boundary."),
    "test_placement_sampling": _pytest("tests/test_placement_sampling.py", "placement candidate, collision-boundary and RNG parity."),
    "test_resting": _pytest("tests/test_resting.py", "objects planned on a container rest on the measured surface under their footprint."),
    "test_rest_poses": _pytest("tests/test_rest_poses.py", "free objects are planned on a measured stable rest of their collision hull, at their planned size, without a draw."),
    "test_observation_preparation": _pytest("tests/test_observation_preparation.py", "ordered image preparation and byte-identical NumPy msgpack buffers."),
    "test_observation_preparation_shared": _pytest("tests/test_observation_preparation_shared.py", "the G1 / YAM clients' ordered image preparation and caller-owned batch transport."),
    "test_arm_ik": _pytest("tests/test_arm_ik.py", "bit-identical NumPy G1 arm IK iterates against the scalar loop."),
    "test_inference_contracts": _pytest("tests/test_inference_contracts.py", "active policy wire formats and per-client connection/queue ownership."),
    "test_inference_contracts_droid": _pytest("tests/test_inference_contracts_droid.py", "DROID's debug / openpi wire formats, observation extraction and client settings."),
    "test_policy_clients": _pytest("tests/test_policy_clients.py", "packages/ wire clients against dummy servers and the batch server's ordered, capacity-sized passes."),
    "test_policy_clients_airoa_unifolm": _pytest("tests/test_policy_clients_airoa_unifolm.py", "the AIRoA-0 and UnifoLM wire clients against dummy servers."),
    "test_suite_protocol": _pytest("tests/test_suite_protocol.py", "fresh verification evidence, Slurm admission and untrusted child exit codes."),
    "test_control_protocol": _pytest("tests/test_control_protocol.py", "signed joint/EE GPU-probe coverage and angular frame conventions."),
    "test_cluster_launchers": _pytest("tests/test_cluster_launchers.py", "Slurm submission metadata, cell output isolation and artifact failure propagation."),
    "test_run_state": _pytest("tests/test_run_state.py", "cell restart isolation, resume identity and committed artifact consistency."),
    "test_benchmark_protocol": _pytest("tests/test_benchmark_protocol.py",
                                      "cross-embodiment coverage, real rubrics and complete-artifact gate."),
    "test_droid_controller": _pytest("tests/test_droid_controller.py",
                                     "DROID original impedance law, limits and EE command units."),
    "test_droid_coriolis": _pytest("tests/test_droid_coriolis.py",
                                   "DROID device Coriolis term vs the MuJoCo reference's recorded values."),
    "test_droid_kinematics": _pytest("tests/test_droid_kinematics.py",
                                     "DROID IK model vs Franka's DH table, EE frames, joint/effort limits, EE error law."),
    "test_droid_actuation": _pytest("tests/test_droid_actuation.py",
                                    "DROID impedance properties, per-engine actuator cfg, Robotiq command / slew / stroke time."),
    "test_shared_control": _pytest("tests/test_shared_control.py",
                                   "G1D / YAM / official G1: action -> joint targets, actuator cfg, Newton finger edits, strokes."),
    "test_g1_ik": _pytest("tests/test_g1_ik.py",
                          "G1 arm IK vs URDF FK: round trips, limits, out of reach; with casadi, the dual-arm IK."),
    "test_unitree": _pytest("tests/test_unitree.py", "official G1 controller, joint layout, segmented fingers and provenance."),
    "test_unitree_usd": _asset(
        "tests/test_unitree_usd.py",
        "official G1 reset geometry, fixed base, contact topology and friction coefficients."),
    "test_yam": _pytest("tests/test_yam.py", "YAM profiles, named joint mapping, cameras and policy contracts."),
    "test_yubi_real2sim": _pytest("tests/test_yubi_real2sim.py",
                                  "YUBI-Real2Sim client: policy images, state, start poses and action integration."),
    "test_yam_usd": _asset(
        "tests/test_yam_usd.py",
        "YAM USD provenance, finger limits, planning geometry and collision filtering."),
    "test_grippers": _pytest("tests/test_grippers.py", "swappable gripper parameters, mirrored finger mapping, mounts and refusals."),
    "test_handheld_spec": _pytest("tests/test_handheld_spec.py",
                                  "handheld device specs: the fake example and every device spec load; each rule refuses its key."),
    "test_handheld_frames": _pytest("tests/test_handheld_frames.py",
                                    "handheld chain pose <-> joints (continuity, singularity) and dataset frame adapters (mirrored left hand)."),
    "test_handheld_lens": _pytest("tests/test_handheld_lens.py",
                                  "handheld wrist lenses: OpenCV fisheye / pinhole models, the f-theta gate and the exact remap fallback."),
    "test_handheld_controller": _pytest("tests/test_handheld_controller.py",
                                        "handheld pose controller on a fake point-mass hand: limits, no overshoot, critical damping, contact."),
    "test_handheld_jaw": _pytest("tests/test_handheld_jaw.py",
                                 "handheld jaw: opening <-> fingers (rack, linkage), squeeze offset, force limit and finger gains."),
    "test_handheld_embodiment": _pytest("tests/test_handheld_embodiment.py",
                                        "handheld pair (fake spec): plugin contract, planning, twin plans, registration, cut, pose drive in the env."),
    "test_handheld_usd": _asset("tests/test_handheld_usd.py",
                                "handheld pair USD from the fake spec: articulation, body / joint frames, masses, filters, mimic."),
    "test_handheld_device_shapes": _pytest("tests/test_handheld_device_shapes.py",
                                           "handheld schema on XTac / Daimon shaped specs: per-side models and TCPs, missing values, units, angle maps, 6D wire, worlds per hand, jump filter, placement."),
    "test_handheld_trajectory": _pytest("tests/test_handheld_trajectory.py",
                                        "handheld replay hook (host half): a recording loads, resamples and becomes canonical actions."),
    "test_handheld_client": _pytest("tests/test_handheld_client.py",
                                    "handheld policy client: wire format, dataset round trip (both quaternion orders, mirrored hand), env query."),
    "test_handheld_daimon": _pytest("tests/test_handheld_daimon.py",
                                    "DM-DataClaw tools on synthetic sessions: state layout, 9930 mask, IMU mount, frames, envelopes, start poses."),
    "test_handheld_daimon_spec": _pytest("tests/test_handheld_daimon_spec.py",
                                         "DM-DataClaw realm.handheld/1 spec: loads with its units, every number cited, jaw map = CAD TCP gap, fisheye mount."),
    "test_handheld_daimon_export": _pytest("tests/test_handheld_daimon_export.py",
                                           "DM-DataClaw placement-replay export: replay keys, REALM TCP, per-unit angle map, video clock, placed by the profile."),
    "test_pad_materials": _pytest("tests/test_pad_materials.py", "one pad material per hand (Newton) and one finger-coupling time constant."),
    "test_pad_materials_grippers": _pytest("tests/test_pad_materials_grippers.py", "the pad-material table's rows for the swappable grippers."),
    "test_camera_photometry": _pytest("tests/test_camera_photometry.py", "fisheye module falloff and auto-exposure (YUBI, measured on real frames)."),
    "test_gripper_usd": _asset(
        "tests/test_gripper_usd.py",
        "gripper module provenance, bodies, hinges and colliders; embodiment layers on every arm."),
    "test_shared_robots": _pytest("tests/test_shared_robots.py", "shared robots: robot, task, policy and deterministic plan contracts."),
    "test_shared_robot_backend": _pytest("tests/test_shared_robot_backend.py",
                                     "shared-engine physics/renderer selection, refusals and Newton contact columns."),
    "test_colliders": _pytest("tests/test_colliders.py",
                              "REALM's collider default: sphere / box, else hull, else capped pieces, for every object."),
    "test_support_hulls": _pytest("tests/test_support_hulls.py",
                                  "robot-support hull rule: per-component pieces, sub-hulls within the tolerance (CoACD injected)."),
    "test_coacd_pins": _pytest("tests/test_coacd_pins.py",
                               "Newton's object CoACD pieces: pinned parameters, the collider cache against the pinned "
                               "digests (skips without one), the check on a fake cache."),
    "test_collider_ladder": _pytest("tests/test_collider_ladder.py",
                                    "collider ladder table, per-part depth, Newton piece merge (CoACD injected), log lines."),
    "test_sim_mass": _pytest("tests/test_sim_mass.py",
                             "mass rule stage side on plain inputs: body facts, per-collider split, notes."),
    "test_hidden_physics": _pytest("tests/test_hidden_physics.py",
                                   "B-HOBJ on the simulator: recompute-then-scale from the built baseline, no compounding."),
    "test_spawn_drop": _pytest("tests/test_spawn_drop.py",
                               "DROID reset drop: movable objects start SPAWN_DROP_M above their (lifted) support."),
    "test_physx_worlds": _pytest("tests/test_physx_worlds.py",
                                 "PhysX heterogeneous waves: a single-env variant is not replicated onto itself."),
    "test_shipped_assets": _pytest("tests/test_shipped_assets.py",
                                   "PhysX spawns registry stand-ins as their shipped SimReady packages: same world geometry, plan untouched."),
    "test_spawn_normalize": _pytest("tests/test_spawn_normalize.py",
                                    "spawn normaliser math: which collider maps need a bake (shear, reflection), primitive surfaces."),
    "test_spawn_normalize_usd": _asset(
        "tests/test_spawn_normalize_usd.py",
        "spawn normaliser on synthetic USDs: disabled bodies kinematic, sheared meshes / primitives baked, file layers untouched, Newton's importer before / after."),
    "test_collider_gate": _pytest("tests/test_collider_gate.py",
                                  "collider gate file: per-engine verdicts merged, failures listed, geometry hash."),
    "test_gallery": _pytest("tests/test_gallery.py",
                            "perturbation gallery: every cell listed, examples are evaluation rollouts, plan diffs, pages."),
    "test_tooling_common": _pytest("tests/test_tooling_common.py",
                                   "tooling helpers: atomic JSON evidence, container commands, timed cell runs."),
    "test_install_hdri": _pytest("tests/test_install_hdri.py",
                                 "realm.assets.install_hdri: hdri.zip image members renamed into droid_hdri, the rest skipped."),
    "test_video_extract": _pytest("tests/test_video_extract.py",
                                  "videos_parquet_to_mp4: MP4 blobs copied byte for byte, named from the reports CSV."),
    "test_moved_entry_points": _pytest("tests/test_moved_entry_points.py",
                                       "tools moved out of scripts/ and tooling/bimanual/: --help starts, parserless ones import."),
    "test_twin_reach": _pytest("tests/test_twin_reach.py",
                               "twin builder: scored objects within the arm's reach, moved with their container."),
    "test_twin_layout": _pytest("tests/test_twin_layout.py",
                                "twin builder: two objects dropped on one 1.x spot get separate supported spots."),
    "test_twin_prepare": _pytest("tests/test_twin_prepare.py",
                                 "twin prepare step: pinned downloads, recipe covers the stages, per-file equal / within bound / differs."),
    "test_twin_assets": _pytest("tests/test_twin_assets.py",
                                "run-start guard: a plan's stale derived twin file is refused by name; order-only passes; no plan change."),
    "test_twin_recipe": _pytest("tests/test_twin_recipe.py",
                                "the committed twin asset recipe is what the twin builder derives from the specs."),
    "test_twin_recipe_usd": _asset("tests/test_twin_recipe.py",
                                   "the twin asset recipe of the drawer twins too (their support is sized under the cabinet USD, pxr)."),
    "test_twin_prepare_assets": _asset(
        "tests/test_twin_prepare_assets.py",
        "a twin rebuilt from its pinned public sources (pxr; network unless the sources are local) equals the validated files; "
        "so do the twins in $REALM_ASSET_ROOT.", timeout=1800),
    "test_manipulator_usd": _asset(
        "tests/test_manipulator_usd.py",
        "robot USD structure through container pxr; no simulation or GPU required."),
    "test_simready_newton_usd": _asset(
        "tests/test_simready_newton_usd.py",
        "SimReady catalogue and shared-engine registry: Newton variants keep every body and collider."),
    "test_droid_finger_usd": _asset(
        "tests/test_droid_finger_usd.py",
        "DROID finger points: franka.usd Robotiq links sit on the base; the premise of droid.yaml finger_offsets."),
    "test_newton_worlds": _pytest("tests/test_newton_worlds.py",
                                  "Newton slot variants: one shape layout, (type, collides, site) per position."),
    "test_mass_rule": _pytest("tests/test_mass_rule.py",
                              "one mass rule for both engines and the planner: material classes, plausible known objects, plan = spawn."),
    "test_value_census": _pytest("tests/test_value_census.py",
                                 "P8.2 value census rules: density / mass / fallback flags, B-HOBJ clip, limits wider "
                                 "than real, mirrored simulator constants."),
    "test_light_body_plan": _pytest("tests/test_light_body_plan.py",
                                    "Nothing planned on or within toppling reach of a body under 1/50 of its mass."),
    "test_collider_bounds": _pytest("tests/test_collider_bounds.py",
                                    "A-R40.1: planned boxes are the delivered collider's bound under the planned "
                                    "rotation (placement and reset_geometry), on dummy hulls."),
    "test_rider_slice": _pytest("tests/test_rider_slice.py",
                                "A-R41.1 GPU slice summary: before / after pose differences, off support, ejections, flips."),
    "test_layout_rules": _pytest("tests/test_layout_rules.py",
                                 "plan layout rules on tiny specs: nearest-free moves, notes, and the pinned LAYOUT_RULES order."),
    "test_sb_noun_drawer_joint": _pytest("tests/test_sb_noun_drawer_joint.py",
                                         "SB-NOUN drawers: each env's prototype, handle joint and scored openness follow the plan's joint."),
    "test_b1_world_order": _pytest("tests/test_b1_world_order.py",
                                   "B1: the mixed-wave PhysX world-order predictor names exactly the envs 11 GPU cells measured as exposed."),
    "test_newton_pad_friction": _pytest("tests/test_newton_pad_friction.py",
                                        "Newton finger pads: condim 6 and patch coefficients on the robot's finger-link shapes only."),
    "test_newton_worlds_builder": _asset(
        "tests/test_newton_worlds_builder.py",
        "Newton slot variants padded and composed: MuJoCo separate-worlds checks pass, pads massless and never paired."),
    "test_contact_material_usd": _asset(
        "tests/test_contact_material_usd.py",
        "a spawn's declared material (class or support) bound on every enabled collider (physics purpose); asset file byte-identical."),
    "test_collider_authoring_usd": _asset(
        "tests/test_collider_authoring_usd.py",
        "A-R9: the USD physics parser reports no shape for a collision API on an Xform; the cabinet carcass is that case."),
    "test_mass_two_evaluations_usd": _asset(
        "tests/test_mass_two_evaluations_usd.py",
        "A-R15: the plan's mass-rule decision and the PhysX spawn's on the shipped package agree within 0.2 % per twin object."),
    "test_drawer_audit_usd": _asset(
        "tests/test_drawer_audit_usd.py",
        "R1.1: the drawer measured from the cabinet USD with pxr; drawer twin sample at 0 violations, nothing credited."),
    "test_reference_rollouts_usd": _asset(
        "tests/test_reference_rollouts_usd.py",
        "R5.3: the cabinet's handle bar and the switch joint read with pxr equal the host stand-ins; drawer pull, press."),
    "test_body_offset_usd": _asset(
        "tests/test_body_offset_usd.py",
        "rigid body offset from the asset root, measured with pxr: SimReady Geometry/<package>_obj_NN, both variants."),
    "test_droid_coupler_usd": _asset(
        "tests/test_droid_coupler_usd.py",
        "DROID flange coupler on franka.usd: on the hand, flange to gripper base, no new body or mass."),
    "test_inertial_compare": _pytest("tests/test_inertial_compare.py",
                                     "R3.7: controller Panda model vs franka.usd's inertials on fixture values (welds, "
                                     "frames, gravity / inertia vs finite differences, the chain probe override)."),
    "test_droid_replay": _pytest("tests/test_droid_replay.py",
                                 "R3.2 DROID replay driver on a dummy episode: export, commands per mode, lag, compare; "
                                 "the frozen episode list; the --trace close-edge summary (R3.3)."),
    "test_replay_alignment": _pytest("tests/test_replay_alignment.py",
                                     "R3.2 sim-vs-real alignment on synthetic replays: index offset, real-arm delay, "
                                     "joint offset, panda_hand EE error and motion gain recovered; DROID log timing."),
    "test_contact_split": _pytest("tests/test_contact_split.py",
                                  "R3.2 bare replays split by contact (main / support from the --trace rows): the three "
                                  "sets, the NOTE 116 headline rule, the hosted side-by-side."),
    "test_r31_synthetic": _pytest("tests/test_r31_synthetic.py",
                                  "R3.1 synthetic DROID episodes (step, chirp, hold, limits, unreachable EE, gripper) in the "
                                  "replay format, the flange FK, and the response analysis on ideal and broken runs."),
    "test_inertial_compare_usd": _asset(
        "tests/test_inertial_compare_usd.py",
        "R3.7 with pxr: franka.usd's inertials equal the host fixture; Franka links are point masses at the origin."),
    "test_droid_linkage_limits_usd": _asset(
        "tests/test_droid_linkage_limits_usd.py",
        "DROID Robotiq linkage limits on franka.usd: the unlimited inner finger / knuckle joints get droid.yaml's range."),
    "test_fluid_usd": _asset(
        "tests/test_fluid_usd.py",
        "vectorized water reset equivalence and cached live USD particle reads."),
    # ---- tier 1: host, no GPU, no container --------------------------------------------------
    "test_spec_roundtrip": _pytest("tests/test_spec_roundtrip.py",
                                   "ScenePlan / EnvSpec JSON round trip."),
    "test_body_offset": _pytest("tests/test_body_offset.py",
                                "objects whose body is off the asset root: written and read back at the plan's pose."),
    "test_finger_points": _pytest("tests/test_finger_points.py",
                                  "finger_positions: definition finger_offsets applied in the finger link frames."),
    "test_predicates": _pytest("tests/test_predicates.py",
                               "pure-numpy scoring predicates (on_top, inside, grasping, ...)."),
    "test_planner": _pytest("tests/test_planner.py",
                            "planner determinism and perturbation draw-order pins."),
    "test_object_nouns": _pytest("tests/test_object_nouns.py",
                                 "instruction nouns describe the spawned asset; SB-NOUN / SB-VRB / VSB-NOBJ name one object."),
    "test_out_of_domain": _pytest("tests/test_out_of_domain.py",
                                  "VSB-NOBJ shipped categories, DROID domain crosswalk, measured pools and loud failure."),
    "test_sampling_rules": _pytest("tests/test_sampling_rules.py",
                                   "wrapper-aware clutter exclusions, suitable receivers and reviewed semantic caches."),
    "test_twin_embodiments": _pytest("tests/test_twin_embodiments.py",
                                    "DROID twin embodiment transfer preserves assets, geometry and sampled poses."),
    "test_catalog": _pytest("tests/test_catalog.py",
                            "SimReady catalogue integrity: every task's packages exist with extents."),
    "test_custom_assets": _pytest("tests/test_custom_assets.py",
                                  "REALM-authored USD (cabinet, switch) structure."),
    "test_robot_definition_parity": _pytest("tests/test_robot_definition_parity.py",
                                            "robot definition YAMLs agree where they must."),
    "test_robot_base_column": _pytest("tests/test_robot_base_column.py",
                                      "DROID base column height across robot configs."),
    "test_evaluation_cli": _pytest("tests/test_evaluation_cli.py",
                                   "the CLI contract: flags, defaults, evaluate() kwargs."),
    "test_solver_imports": _pytest("tests/test_solver_imports.py",
                                   "a registry solver preset is reached by name only: the env and scene builders "
                                   "import none, its knobs are recorded, the CLIs offer the registry's presets."),
    "test_rollout_camera_selection": _pytest(
        "tests/test_rollout_camera_selection.py",
        "rollout units: second-camera selection, gripper binarisation, RenderSchedule."),
    "test_task_type_literals": _script_local(
        "tests/test_task_type_literals.py",
        "task_type literals in realm/ vs what the task configs declare."),
    "test_perturbation_task_types": _pytest("tests/test_perturbation_task_types.py",
                                            "SB-VRB matrix / verb tables agree with the configs."),
    "test_task_progression_rubrics": _script_local(
        "tests/test_task_progression_rubrics.py",
        "rubric stages vs success_conditions."),
    "test_cell_classification": _pytest("tests/test_cell_classification.py",
                                        "refusal-vs-crash classification of a child log."),
    "test_controller_response": _pytest("tests/test_controller_response.py",
                                        "step / tracking metrics of the controller diagnostic."),
    "test_sensors": _pytest("tests/test_sensors.py",
                            "optional depth / mask sensors: label encoding, observation slicing, flag defaults."),
    "test_scene_layout": _pytest("tests/test_scene_layout.py",
                                 "merged multi-body objects and their contact-filter form."),
    "test_backgrounds": _pytest("tests/test_backgrounds.py",
                                "one room pose, wall layout and room-prim drop for both engines."),
    "test_wave_rules": _pytest("tests/test_wave_rules.py",
                               "serial cells per engine, wave-size-free plans, DROID V-BG per-env rooms."),
    "test_plan_journal": _pytest("tests/test_plan_journal.py",
                                 "one plan record per rollout for both engines; old shared wave journals still read."),
    "test_chunk_client": _pytest("tests/test_chunk_client.py",
                                 "one chunk client for both engines replays the old queues and debug policies."),
    "test_video_tiles": _pytest("tests/test_video_tiles.py",
                                "one video tiler for both engines reproduces each engine's frames."),
    "test_episode_metrics": _pytest("tests/test_episode_metrics.py",
                                    "one episode bookkeeping replays both engines' old counts, drops and endings."),
    "test_engine_settings": _pytest("tests/test_engine_settings.py",
                                    "backend rules, PhysX settings, reset settle and seeds shared by both engines."),
    "test_scoring_batch": _pytest("tests/test_scoring_batch.py",
                                  "the one ladder's Rubric equals the frozen row and wave paths; collision adjacency masks."),
    "test_predicate_parity": _pytest("tests/test_predicate_parity.py",
                                     "DROID ladder and shared rubric agree on every common stage."),
    "test_perf": _pytest("tests/test_perf.py",
                         "performance switches: parsing, scene reusability, parquet modes, command fan-out, render decision."),
    "test_host_contracts": _pytest("tests/test_host_contracts.py",
                                  "host validation, policy units and configuration isolation."),
    "test_host_contracts_g1": _pytest("tests/test_host_contracts_g1.py",
                                     "the G1 rigs' dynamics opt-in, knob isolation and Dex1 direction."),
    "test_cpu_status": _pytest("tests/test_cpu_status.py",
                               "metadata-only artifact counts and grouped viewer cell status."),
    "test_object_snapshot": _pytest("tests/test_object_snapshot.py",
                                    "batched DROID object geometry, rebinds and owned frame storage."),
    "test_trajectory_buffer": _pytest("tests/test_trajectory_buffer.py",
                                      "dense trajectory ownership, completed prefixes and dtype changes."),
    "test_stats": _pytest("tests/test_stats.py",
                          "cell summaries, the Beta credible interval and the run comparison."),
    "test_metrics": _pytest("tests/test_metrics.py",
                            "motion metrics reproduce the 1.x formulas; every robot plugin maps actions by name."),
    # Golden safety net for restructurings (refactor G0).
    "test_plan_golden": _pytest("tests/test_plan_golden.py",
                                "twin-matrix plan hashes / refusals, every robot at seed 0, against tests/golden."),
    "test_host_arithmetic": _pytest("tests/test_host_arithmetic.py",
                                    "plan-building math goes through realm/plan_math (no np.linalg, BLAS or SIMD ufuncs on a plan value)."),
    "test_twin_plan_format": _pytest("tests/test_twin_plan_format.py",
                                     "a shared robot's twin ScenePlan carries the draws of the frozen twin planner, seed 0."),
    "test_collider_snapshot": _pytest("tests/test_collider_snapshot.py",
                                      "plan masses and stored mass decisions; with pxr + assets, twin collider decisions."),
    "test_newton_depth_cap": _pytest("tests/test_newton_depth_cap.py",
                                     "Newton depth cap knob; with Warp, the CPU kernel and the solver hook."),
    "test_step_order": _pytest("tests/test_step_order.py",
                               "install_newton_patches and finish_spawn step order, recorded."),
    "test_newton_setup": _pytest("tests/test_newton_setup.py",
                                 "Newton setup around sim.reset(), both builders: tuning decisions, write order, log lines."),
    "test_newton_dense_limit": _pytest("tests/test_newton_dense_limit.py",
                                       "Newton --deterministic limits: nv over 60 and the int32 overflow refused by name; nv_census --check."),
    "test_builder_decisions": _pytest("tests/test_builder_decisions.py",
                                      "Builder host decisions: object frames, instance map, root poses, shared-engine rules."),
    "test_engine_knobs": _pytest("tests/test_engine_knobs.py",
                                 "EngineSettings knobs/defaults/record, engine cfg field dicts, shared preset resolver."),
    "test_engine_knobs_grippers": _pytest("tests/test_engine_knobs_grippers.py",
                                          "the swappable grippers' servo variants and PhysX jaw modes."),
    "test_newton_math": _pytest("tests/test_newton_math.py",
                                "NumPy references of the Newton kernels and decisions; with Warp, kernels compared."),
    # ---- code-quality tracks (wiki/Code-Quality-Plan.md): each track appends only inside its own block ----
    # >>> T0
    "test_quality_ratchet": _pytest("tests/test_quality_ratchet.py",
                                    "per-file design-rule counts never rise above tests/golden/quality_baseline.json."),
    "test_fakes": _pytest("tests/test_fakes.py",
                          "shared host fakes: Isaac Lab data arrays, recorded writes, cameras, scripted wave env."),
    # <<< T0
    # >>> T1a
    "test_driver_replay": _pytest("tests/test_driver_replay.py",
                                  "both drivers end to end on scripted envs: report, plan journal, manifest, trajectories, videos and env calls pinned."),
    "test_run_config": _pytest("tests/test_run_config.py",
                               "RunConfig defaults equal both engines' signatures, keyword round trips, CLI kwargs and run-manifest identities."),
    "test_entry_surface": _pytest("tests/test_entry_surface.py",
                                  "every entry point (both CLIs, evaluate(), eval_policy, the recorded campaign recipes): resolved RunConfig and first-wave plan hash pinned; entry defaults, launcher seed, unseeded plans."),
    "test_result_rows": _pytest("tests/test_result_rows.py",
                                "the one motion-column and plan-line builders equal what each driver computed before."),
    # <<< T1a
    # >>> T1b
    "test_wave": _pytest("tests/test_wave.py",
                         "the one wave loop on a scripted env: holds, skips, non-finite worlds, read timing, filming; DROID adapters."),
    "test_driver_reads": _pytest("tests/test_driver_reads.py",
                                 "per-step environment reads of both drivers equal main 91ca724's; render_passes journalled as given."),
    # <<< T1b
    # >>> T2
    "test_scoring_loaders": _pytest("tests/test_scoring_loaders.py",
                                    "ladder YAML read lazily once, same values as the module constants."),
    "test_scoring_equivalence": _pytest("tests/test_scoring_equivalence.py",
                                        "StageLadder and both engines' scorers equal the legacy scorers, exactly."),
    "test_scoring_snapshot": _pytest("tests/test_scoring_snapshot.py",
                                     "ObjectStateReader arrays build the DROID Snapshot; batch equals per-env ladders."),
    "test_scoring_env": _pytest("tests/test_scoring_env.py",
                                "DROID env scoring on faked sim data equals legacy per env, every ready DROID e2e cell's plan."),
    # <<< T2
    # >>> T3
    "test_shared_env_core": _pytest("tests/test_shared_env_core.py",
                                    "shared engine on plain inputs: settings, typed plan reads, scene decisions, scene objects, snapshot, image post."),
    # <<< T3
    # >>> T4
    "test_sim_settings": _pytest("tests/test_sim_settings.py",
                                 "camera, collider-ladder and shared-engine settings parse as before and reach the readers."),
    # <<< T4
    # >>> T5
    "test_planning_layer": _pytest("tests/test_planning_layer.py",
                                   "planning layer on plain inputs: footprints, legalize, object specs, nouns, rotations."),
    "test_shared_plan": _pytest("tests/test_shared_plan.py",
                                "shared-engine plan types: to_dict(from_dict(plan)) byte-identical for every task and kind."),
    # <<< T5
    # >>> T6
    "test_paths": _pytest("tests/test_paths.py",
                          "one Paths record for REALM_REPO / REALM_ASSET_ROOT / REALM_NUCLEUS_DIR; both readers' rules."),
    "test_robot_factories": _pytest("tests/test_robot_factories.py",
                                    "robot plugins are constructed with keywords only: a positional arg would be knobs."),
    # <<< T6
    # >>> T8
    "test_parked_tasks": _pytest("tests/test_parked_tasks.py",
                                 "every DROID task availability refuses is skipped by name by the simulator suites."),
    "test_sweeps": _pytest("tests/test_sweeps.py",
                           "the sweep marks keep every case in make check and a fast subset in make test-fast."),
    # <<< T8
    # >>> T9
    # <<< T9
    # >>> T3b
    "test_shared_env_order": _pytest("tests/test_shared_env_order.py",
                                     "shared env on recording fakes: every simulator read and write of reset and step, in order; "
                                     "the written values pinned by digest (tests/shared_env_values.json)."),
    "test_droid_env_order": _pytest("tests/test_droid_env_order.py",
                                    "DROID env on recording fakes, both engines x joint / ee_absolute: every simulator read and "
                                    "write and timer scope of construction, reset, warm-up, steps, parking, rebind and close, in "
                                    "order, and every written value by digest (tests/droid_env_order.json)."),
    "test_settings_readback": _pytest("tests/test_settings_readback.py",
                                      "R4.1: each setting's read-back evidence in a twin cell's result, one planted miss "
                                      "per setting; compare against an earlier matrix; the R4.6 frame page."),
    "test_action_timing": _pytest("tests/test_action_timing.py",
                                  "R3.4: 15 Hz over 120 Hz on every preset; chunk boundaries at horizons 1 / 8 / 15 / 16 / 32 "
                                  "(no dropped, repeated or reordered row, first horizon rows kept); renders only on "
                                  "query-feeding steps; each query handed the frame of the step before it."),
    "test_render_count": _pytest("tests/test_render_count.py",
                                 "render on demand counted: renders / captures of a chunked-policy episode on both envs pinned; "
                                 "no render on a step without a query (A47.1); R3.4: the decimation's physics steps per "
                                 "policy step, none rendering, and renders / queries at horizons 8, 16 and 32 on both presets."),
    "test_rod_shim": _pytest("tests/test_rod_shim.py",
                             "R3.4 GPU fidelity shim (tooling/render/rod_shim.py): importing it patches nothing; queries at "
                             "the horizon (8 / 16 / 32), first horizon rows kept; physics state on rendered steps; the "
                             "noise-floor and physics comparison."),
    # <<< T3b
    # >>> P6s2c2
    "test_shared_application_point": _pytest(
        "tests/test_shared_application_point.py",
        "shared reset: the plan applied at one point before the one settle (moved poses, B-HOBJ task joint, V-VIEW, V-LIGHT)."),
    # <<< P6s2c2
    "test_vlight_in_place": _pytest(
        "tests/test_vlight_in_place.py",
        "V-LIGHT in place: a kept scene takes the next draw as light writes (stage, OVRTX, ambient), one build per cell."),
    # >>> seams
    "test_patch_seams": _pytest("tests/test_patch_seams.py",
                                "no test patches m.name that a realm module binds by a module-scope from-import, unless listed as not exercised."),
    # <<< seams
    # >>> P4
    "test_packed_scoring": _pytest("tests/test_packed_scoring.py",
                                   "shared engine's packed scoring read equals a verbatim copy of the scalar read, every task with real plans."),
    # <<< P4
    # >>> P6s2a
    "test_one_ladder": _pytest("tests/test_one_ladder.py",
                               "one scoring ladder for both engines equals the two frozen scorers; ARRANGED, POUR, MOVE_JOINT_* pinned."),
    "test_task_success": _pytest("tests/test_task_success.py",
                                 "a task's own success test (rubric.success): regions, tilt, rise, contact; ABC's evaluators and rollouts."),
    # <<< P6s2a
    # >>> P8 host lane B
    "test_reset_audit": _pytest("tests/test_reset_audit.py",
                                "P8.4.2: reset-audit margins agree with the predicates; no twin plan is credited at reset."),
    "test_reset_geometry": _pytest("tests/test_reset_geometry.py",
                                   "A51: V-SC/VB-POSE placement rules; reset-geometry audit sample at 0 violations."),
    "test_drawer_audit": _pytest("tests/test_drawer_audit.py",
                                 "R1.1: drawer twins' reset geometry, start-pose clearance and stage margins on a "
                                 "stand-in drawer; nothing credited at reset."),
    "test_collider_authoring": _pytest("tests/test_collider_authoring.py",
                                       "A-R9: a collision API on a non-gprim whose gprims carry none is flagged."),
    "test_drawer_feasibility": _pytest("tests/test_drawer_feasibility.py",
                                       "H6a: the drawer's closed-form resistance, grip, arm force, speed and steps; "
                                       "a stand-in cell fits the horizon at Default."),
    "test_credit_table_drawers": _pytest("tests/test_credit_table_drawers.py",
                                         "A-R20: the stages a no-skill drawer probe may earn, as data."),
    "test_thin_floor": _pytest("tests/test_thin_floor.py",
                               "A-R43: the thin-floor receiver contact offset and its thickness reading, pure."),
    "test_drawer_probe": _pytest("tests/test_drawer_probe.py",
                                 "R1.3-R1.6: the drawer probe's host logic; its gate override stays in its process."),
    "test_drop_series": _pytest("tests/test_drop_series.py",
                                "A-R41.3: the drop series' receivers on the ten twins (targets and rider carriers), the "
                                "probe's plan, support heights, per-env metrics on synthetic drops and the verdict."),
    "test_contact_geometry": _pytest("tests/test_contact_geometry.py",
                                     "NOTE 114: drawer probe contact rows: finger-vs-drawer signed distance and "
                                     "penetration on synthetic boxes, handle roles, step rows unchanged with the flags off."),
    "test_reference_rollouts": _pytest("tests/test_reference_rollouts.py",
                                       "R5.3: reference scripts of the ten twins in the horizon, reachable inside the "
                                       "Panda limits; a dummy world walks each ladder; record schema and table."),
    "test_predicate_audit": _pytest("tests/test_predicate_audit.py",
                                    "P8.4.3: the cheapest state satisfying each twin stage, one synthetic snapshot per row."),
    "test_scoring_package": _pytest("tests/test_scoring_package.py",
                                    "S1-S4, S8: each scoring-package rule refuses its cheat and keeps an honest state."),
    "test_layout_diversity": _pytest("tests/test_layout_diversity.py",
                                     "P8.4.4: layout hashes and main poses per cell; one env per call equals a wave."),
    "test_release_layouts": _pytest("tests/test_release_layouts.py",
                                    "R4.3: object layouts per (task, setting); a layout setting never collapses, the "
                                    "others keep Default's layout."),
    "test_policy_inputs": _pytest("tests/test_policy_inputs.py",
                                  "R3.5: a recording policy server per DROID adapter (debug, openpi, DreamZero): views, "
                                  "order, cameras vs their config, proprioception, the instruction per S-* setting."),
    "test_droid_manifest": _pytest("tests/test_droid_manifest.py",
                                   "R7.1: the DROID cut's census: static import resolution, lazy edges, the committed "
                                   "manifest's files exist and each shared module says why."),
    "test_cut_droid": _pytest("tests/test_cut_droid.py",
                              "R7.2/R7.3: the robot registry, the DROID cut tool on a tree it writes under tmp/ "
                              "(DROID only, 1.5.0, same commit same tree hash) and the import / grep / legacy / licence gates.",
                              timeout=900),
    "test_asset_install": _pytest("tests/test_asset_install.py",
                                  "R7.4: setup.sh --assets runs the registry fetch; the asset check and the scene build "
                                  "resolve the registry root and SimReady by one rule each (REALM_BIMANUAL_ROOT set: "
                                  "unchanged); every fetched source has a licence row, none NC / SA."),
    "test_multi_view_plan": _pytest("tests/test_multi_view_plan.py",
                                    "external_1 is opt-in: a multi-view DROID twin plan changes only the camera list "
                                    "(and, in V-VIEW, the drawn episode with a redraw note); default plan hashes kept."),
    "test_release_table": _pytest("tests/test_release_table.py",
                                  "R8: the release table on a fake output tree (refused, inherited through R4.2, "
                                  "failed and missing cells; missing is never pass or blank; not_applicable in every family; the no-skill probe "
                                  "family with invalid push rows; a reference accepted below the bar is a known issue)."),
    "test_delivery_compare": _pytest("tests/test_delivery_compare.py",
                                     "P8.1.2-3: declared side and comparison rule on dummy dumps, three planted defects."),
    "test_delivery_reference": _pytest("tests/test_delivery_reference.py",
                                       "R2.1: the committed declared reference (DROID x 10 twins x Default / B-HOBJ x "
                                       "both presets) equals this checkout; silent on delivery, one row per planted defect."),
    "test_authored_attributes": _pytest("tests/test_authored_attributes.py",
                                        "R2.7 input: the rule per authored physics attribute, wrapper strip and "
                                        "unapplied schemas not read; generated pages keep their notes."),
    "test_audit_summaries": _pytest("tests/test_audit_summaries.py",
                                    "P8 GPU audit tools, host halves: census units, delivery triage, credit rule, probe maths."),
    "test_census_pairing": _pytest("tests/test_census_pairing.py",
                                   "A-R32.3: PhysX view slots pair with ALL collider prims (disabled too) in prim-path "
                                   "order; a collision-disabled shape is set aside, counted, never a mismatch row."),
    "test_probe_options": _pytest("tests/test_probe_options.py",
                                  "A48 rows 2/4: computation-probe toggles reach their knob, tilt maths, hand aim/press/energy."),
    "test_wrappers": _pytest("tests/test_wrappers.py",
                             "One object list, data-only rows, wrappers built from a row at a size (no shipped files); "
                             "with pxr and the asset root every row rebuilds to the fields it records."),
    "test_stream_preflight": _pytest("tests/test_stream_preflight.py",
                                     "A46.2: both drivers plan the whole stream first; unplannable cells are their own outcome; plans unchanged."),
    "test_stream_census": _pytest("tests/test_stream_census.py",
                                  "A41.5: a cell's evaluation stream (25 rollouts) is ok, refused or fails at a named rollout; "
                                  "the full census (python -m tooling.physics.stream_census, ~5 min) is a tier-2 row."),
    # <<< P8 host lane B
    # >>> P1
    "test_step_faults": _pytest("tests/test_step_faults.py",
                                "an unusable finger / EE pose ends that env alone as PHYSICS_NAN (DROID); a step-0 blow-up still gets its row."),
    "test_rotation_sites": _pytest("tests/test_rotation_sites.py",
                                   "every rotation conversion under realm/ is classified once; a simulator read's names its guard."),
    "test_divergence": _pytest("tests/test_divergence.py",
                               "PHYSICS_DIVERGED (25 m / 5x the joint limit) ends one env on both engines, parks it, and reads no new simulator data."),
    "test_solver_overflow": _pytest("tests/test_solver_overflow.py",
                                    "MuJoCo-Warp rows over njmax / contacts over nconmax: per-episode counts, the flag and its summary tally."),
    "test_driver_timings": _pytest("tests/test_driver_timings.py",
                                   "the driver's Timings is passed to both envs at construction: control_* / score_* buckets reach performance.json."),
    "test_resume_identity": _pytest("tests/test_resume_identity.py",
                                    "full_res is in both engines' resume identity: same arguments resume, another full_res is refused by name."),
    "test_support_hulls_container": dict(_asset("tests/test_support_hulls.py",
                                                "every shipped robot support regenerated as a build composes it; it "
                                                "reproduces the shipped derived file, whose asset is the shipped one."),
                                         argv=["tests/test_support_hulls.py::test_shipped_supports",
                                               "tests/test_support_hulls.py::"
                                               "test_shipped_support_files_come_from_the_shipped_assets"]),
    "test_coacd_child": _asset("tests/test_coacd_child.py",
                               "Newton's CoACD in one-thread child processes: repeatable, a pool equals the serial "
                               "pieces, the importer reads every component the pool predicted."),
    "test_coacd_pins_container": _asset("tests/test_coacd_pins.py",
                                        "CoACD pins inside the image: the installed CoACD is the pinned version."),
    "test_colliders_usd": _asset("tests/test_colliders_usd.py",
                                 "precise colliders on the installed shared-engine registry (REALM_BIMANUAL_ROOT)."),
    "test_mass_rule_usd": _asset("tests/test_mass_rule_usd.py",
                                 "plan mass equals spawn mass on the installed shared-engine registry (asset root)."),
    # Host files whose pxr / torch / warp / msgpack cases skip on the host: the whole file, inside the container.
    **{f"{name}_container": _asset(f"tests/{name}.py", f"{name}'s cases that skip on the host, inside the container.")
       for name in ("test_shared_robot_backend", "test_collider_gate", "test_collider_snapshot", "test_colliders",
                    "test_custom_assets", "test_hidden_physics", "test_mass_rule",
                    "test_newton_depth_cap", "test_newton_math", "test_observation_preparation", "test_wrappers",
                    "test_authored_attributes")},
    # <<< P1
    # >>> P3
    "test_scene_reuse": _pytest("tests/test_scene_reuse.py",
                                "DROID scene reuse over real plans: a rebind differs from its built plan only in reset-time "
                                "fields; rebind counts per perturbation pinned; SB-NOUN rebinds only onto sensors filtering "
                                "every main."),
    "test_render_products": _pytest("tests/test_render_products.py",
                                    "a rebound Newton + OVRTX wave restarts its renderer's history on the pinned versions only; "
                                    "a refused rebind builds the wave fresh and warns once."),
    # <<< P3
    # >>> P6
    "test_engine_layout": _pytest("tests/test_engine_layout.py",
                                  "the policy factory reads no BIMAN_* knob; each cross-engine merge equals its retired "
                                  "bodies bit for bit."),
    "test_engine_layout_shared": _pytest("tests/test_engine_layout_shared.py",
                                         "the shared policy factory reads no BIMAN_* knob; its clients' merges equal "
                                         "their retired bodies bit for bit."),
    "test_scene_build_order": _pytest("tests/test_scene_build_order.py",
                                      "both scene builders' calls pinned (tests/scene_build_order.json): DROID's every "
                                      "call in order over every twin x perturbation x engine; the shared entity order "
                                      "and arguments; case counts pinned.", timeout=900),
    # <<< P6
    # >>> HANDHELD-XTAC
    "test_handheld_xtac": _pytest("tests/test_handheld_xtac.py",
                                  "the XTac-UMI-G1 device spec keeps its schema and frame identities; the TacVerse "
                                  "convention checks, envelopes, CAD jaw curve and wrist-view masks on fixtures."),
    # <<< HANDHELD-XTAC
    # >>> DOCS
    "test_doc_reference": _pytest("tests/test_doc_reference.py",
                                  "the generated CLI, environment-variable and result-column tables in wiki/ match the code."),
    "test_doc_links": _pytest("tests/test_doc_links.py",
                              "every relative link and anchor in README.md, AGENTS.md, CLAUDE.md and wiki/ resolves."),
    # <<< DOCS
    # ---- tier 2: container + GPU ------------------------------------------------------------
    "test_env_smoke": _gpu(
        ["tests/test_env_smoke.py"],
        "The DROID env builds one scene, resets, warms up, steps (SIM agent's smoke).",
        tier="fast",
        cells=r"^\[\d+\] .*"),
    "test_shared_robot_smoke": _gpu(
        ["tests/test_shared_robot_smoke.py", "--viz", "none"],
        "G1D with two environments and four cameras.",
        cells=r"^BIMANUAL .*"),
    "test_shared_robot_waist": _gpu(
        ["tests/test_shared_robot_smoke.py", "--robot", "G1D_waist", "--viz", "none"],
        "G1D 17-value action/state layout with movable waist.",
        cells=r"^BIMANUAL .*"),
    "test_single_task": _gpu(
        ["tests/test_single_task.py", "--task_id", "0"],
        "one task, 1 step, 1 repeat, debug client, --sim_preset smoke, --no_render."),
    "test_single_task_switch": _gpu(
        ["tests/test_single_task.py", "--task_id", "7"],
        "task 7 push_switch: the articulated custom asset path (the drawer twins are parked)."),
    "test_all_tasks": _gpu(
        ["tests/test_single_task.py", "--all"],
        "every built REALM10 twin x 1 step x 1 repeat, --no_render.",
        timeout=10800,
        tier="slow"),
    "test_vector_integrity": _gpu(
        ["tests/test_vector_integrity.py", "--matrix", "tasks", "--num_envs", "2",
            "--repeats", "2", "--experiment_name", "suite_vector_tasks"],
        "every built REALM10 twin under Default, num_envs=2, 2 repeats, rendering ON (smoke preset).",
        timeout=14400,
        tier="slow"),
    "test_vector_integrity_perturbations": _gpu(
        ["tests/test_vector_integrity.py", "--matrix", "perturbations", "--num_envs", "2",
            "--repeats", "2", "--experiment_name", "suite_vector_perturbations"],
        "16 perturbations on task 0 through the vector path, num_envs=2.",
        timeout=21600,
        tier="slow"),
    "test_perturbations_integrity": _gpu(
        ["tests/test_perturbations_integrity.py", "--task_id", "0"],
        "every perturbation builds a plan + env on task 0, 1 step, PASS/FAIL per cell.",
        timeout=14400,
        tier="slow"),
    "test_pi0_integration": _gpu(
        ["tests/test_pi0_integration.py"],
        "needs a live openpi policy server on :8000. 500 steps, real policy.",
        timeout=7200,
        tier="server",
        cells=r"^(?:Task progression: |  - ).*",
        needs_server=True,
        verdict=[(r"^SKIP: preconditions not met", "SKIP")] + SCRIPT_VERDICT),
}

for label, robot, task in (
    ("unitree", "G1_unitree", "G1/put_fruit_on_plate"),
    ("unitree_native", "G1_unitree_native", "G1/put_fruit_on_plate"),
    ("g1", "G1", "G1/put_fruit_on_plate"),
    ("sort", "G1D_g1dsort", "G1D_DATA/sort_cubes_cylinders"),
    ("conveyor", "G1D_waist", "G1D_DATA/conveyor_klt"),
    ("fluid", "G1D", "DROID10/pour_from_bottle__g1_yellow"),
    ("articulated", "G1D", "G1_B/close_toolbox"),
    ("pills", "G1D", "G1_ST/pour_pills_into_box"),
    ("hanging", "G1D", "G1_B/hang_mug_on_tree"),
    ("drawer", "G1D", "DROID10/open_drawer"),
):
    SUITE[f"test_shared_robot_{label}"] = dict(
        SUITE["test_shared_robot_smoke"],
        argv=["tests/test_shared_robot_smoke.py", "--robot", robot, "--task", task, "--viz", "none"],
        note=f"Bimanual scene: {robot}, {task}.")

LOCAL = [n for n, s in SUITE.items() if s.get("local")]
GRIPPER_ROBOTS = [f"{arm}_{gripper}" for arm in ("YAM", "YAM_crank_bimanual", "G1D", "G1") for gripper in ("specialist", "yubi")]
for robot in GRIPPER_ROBOTS:
    SUITE[f"test_gripper_smoke_{robot}"] = dict(
        SUITE["test_shared_robot_smoke"], cells=r"^GRIPPER .*",
        argv=["tests/test_gripper_smoke.py", "--robot", robot, "--viz", "none"],
        note=f"{robot}: arm hold, mirrored jaws, jaw contact at the closed stop, opening travel and wrist views.")
SUITE["test_shared_robot_hdri"] = dict(
    SUITE["test_shared_robot_smoke"],
    argv=["tests/test_shared_robot_smoke.py", "--robot", "G1D", "--background", "hdri:empty_workshop", "--viz", "none"],
    note="HDRI dome constructor, cameras and scoring without a room payload")
for robot in ("YAM", "YAM_base_pd_control", "YAM_crank_bimanual_aligned_pd_control", "YAM_default_bimanual_aligned_pd_control"):
    SUITE[f"test_yam_smoke_{robot}"] = dict(
        SUITE["test_shared_robot_smoke"],
        argv=["tests/test_yam_smoke.py", "--robot", robot, "--viz", "none"],
        note=f"{robot}: every action column, measured gripper opening and camera layout.")

SUITE["test_determinism_DROID_drawer"] = dict(
    SUITE["test_shared_robot_smoke"], tier="determinism", timeout=4000, cells=r"^DETERMINISM .*",
    argv=["tests/test_determinism.py", "--robot", "DROID", "--task", "REALM_DROID10_TWIN/open_drawer/default.yaml"],
    note="DROID open_drawer (an articulated main): two fresh seeded processes, two waves, full reports / trajectories.")
for robot, task in (("DROID", None), ("G1D", "G1/put_fruit_on_plate"),
                    ("YAM_crank_bimanual_aligned_pd_control", "G1/put_fruit_on_plate"),
                    ("G1_unitree", "G1/put_fruit_on_plate")):
    SUITE[f"test_determinism_{robot}"] = dict(
        SUITE["test_shared_robot_smoke"], tier="determinism", timeout=4000,
        cells=r"^DETERMINISM .*",
        argv=["tests/test_determinism.py", "--robot", robot] + (["--task", task] if task else []),
        note=f"{robot}: two fresh seeded processes, two waves, full reports / trajectories.")

SUITE["test_prepared_assets"] = _asset(
    "tests/test_prepared_assets.py",
    "authored receiver cavities and portable dependency mirror/hash verification")
SUITE["test_control_cpu"] = dict(
    argv=["tests/check_control_env.py"], needs_gpu=False, needs_server=False, timeout=600,
    tier="assets", verdict=SCRIPT_VERDICT, cells=r"^.*passed.*$",
    note="native DM Robotics worker in its isolated CPU venv, before Kit starts")
SUITE["test_droid_torch"] = _asset(
    "tests/test_droid_torch.py",
    "CPU tensor torque path, rotated roots and permuted joints",
    timeout=600)
SUITE["test_droid_dynamics"] = dict(
    SUITE["test_droid_torch"],
    argv=["tests/test_droid_mujoco.py::test_droid_reference_model_has_seven_joints_and_correct_coriolis_properties",
          "tests/test_droid_mujoco.py::test_batched_reference_dynamics_are_bitwise_per_env_and_do_not_leak_state",
          "tests/test_droid_mujoco.py::test_batched_dynamics_pipeline_is_bitwise_equal_to_original_full_forward",
          "tests/test_droid_mujoco.py::test_device_coriolis_matches_the_reference_dynamics"],
    note="Panda reference dynamics against Isaac Lab's own MuJoCo version")
SUITE["test_droid_coriolis_cuda"] = dict(
    SUITE["test_droid_torch"], needs_gpu=True,
    argv=["tests/test_droid_torch.py::test_device_coriolis_graph_replays_the_eager_recursion_bit_for_bit"],
    note="DROID device Coriolis: the CUDA graph replays the eager recursion bit for bit")
SUITE["test_droid_ik"] = dict(
    SUITE["test_droid_torch"], argv=["tests/test_droid_ik.py"],
    note="Coriolis model vs the mass-matrix identity, wrist site vs Franka DH (DM tests run in test_control_cpu)")
SUITE["test_g1_ik_casadi"] = dict(
    SUITE["test_droid_torch"], argv=["tests/test_g1_ik.py"],
    note="G1 arm IK with the container's casadi: Unitree dual-arm IK round trips and filter")
SUITE["test_droid_actuation_torch"] = dict(
    SUITE["test_droid_torch"], argv=["tests/test_droid_actuation.py"],
    note="DROID actuation with torch: Newton slew_step equals its NumPy reference")
SUITE["test_sim_snapshots"] = dict(
    SUITE["test_droid_torch"], argv=["tests/test_sim_snapshots.py"],
    note="CPU tensor snapshots, AABB equivalence and cache invalidation")
SUITE["test_throughput"] = dict(
    SUITE["test_shared_robot_smoke"], argv=["tests/test_throughput.py"], timeout=86400, tier="performance",
    cells=r"^THROUGHPUT .*", note="cluster scaling sweep; speedups require identical plans/results/trajectories")
# Tests without --sim_preset run the default engine (realm.sim.presets.DEFAULT_PRESET: PhysX + Kit RTX);
# the *_newton entries run the same test on the selectable Newton + OVRTX engine.
SUITE["test_throughput_newton"] = dict(
    SUITE["test_throughput"], argv=["tests/test_throughput.py", "--sim_preset", "newton"],
    note="the scaling sweep on Newton + OVRTX")
for mode in ("joint", "ee_absolute", "ee_delta"):
    for preset in ("smoke", "physx"):
        SUITE[f"test_droid_control_{mode}_{preset}"] = dict(
            SUITE["test_env_smoke"],
            argv=["tests/test_env_smoke.py", "--robot", "DROID", "--control", mode, "--sim_preset", preset,
                  "--viz", "none", "--depth", "--segmentation", "--motion"],
            cells=r"^(?:\[\d+\].*|DROID_RESPONSE .*)$",
            note=f"DROID {mode} on {preset}: signed per-axis motion, cameras, depth/masks and contacts")
from realm.sim.presets import DEFAULT_PRESET
for suffix, preset in (("", DEFAULT_PRESET), ("_newton", "newton")):
    SUITE[f"test_droid_scene_hold{suffix}"] = dict(
        SUITE["test_env_smoke"], timeout=3600,
        argv=["tests/test_env_smoke.py", "--all_tasks", "--steps", "60", "--sim_preset", preset,
              "--num_envs", "1", "--viz", "none"],
        note=f"every built REALM10 twin scene on {preset}: reset, cameras, finite robot/object states and "
             "60-step hold; visual review separate")
#: B1 (Q-R26): one mixed PhysX wave per twin whose old layout lost robot contact (exposure scan, 8 envs, seed 1234);
#: touch_probe --require_contact fails unless the robot meets the support and the main in every env.
B1_TOUCH_CELLS = (("put_green_block_into_bowl", "SB-VRB"), ("pick_spoon", "VSB-NOBJ"), ("pick_water_bottle", "SB-VRB"),
                  ("put_banana_into_box", "SB-VRB"), ("rotate_marker", "SB-VRB"), ("rotate_mug", "VSB-NOBJ"),
                  ("stack_cubes", "VSB-NOBJ"), ("push_switch", "Default"), ("open_drawer", "SB-NOUN"),
                  ("close_drawer", "SB-NOUN"))
#: B1 cells measured above 8 envs: (suite name, task, kind, envs). VB-MOBJ varies only the main and is exposed only
#: in wide waves (A-R30.2): pick_spoon at seed 1234 is the one twin the old layout exposes, from 20 envs (envs 18, 19;
#: 32 of 50 at the B1 analysis's 50), and no VB-MOBJ twin is exposed at seed 2026 (``realm.sim.layout.b1_exposed_envs``).
B1_TOUCH_WIDE_CELLS = (("test_b1_touch_pick_spoon_vb_mobj", "pick_spoon", "VB-MOBJ", 20),)
for name, task, kind, envs in [(f"test_b1_touch_{t}", t, k, 8) for t, k in B1_TOUCH_CELLS] + list(B1_TOUCH_WIDE_CELLS):
    SUITE[name] = dict(
        SUITE["test_env_smoke"], timeout=1800, cells=r"^TOUCH .*",
        argv=["tooling/physics/touch_probe.py", "--task", task, "--kind", kind, "--checks", "table,press",
              "--require_contact", "--sim_preset", "physx", "--num_envs", str(envs), "--seed", "1234", "--out",
              "tmp/suite/touch", *(["--allow-gated"] if "drawer" in task else [])],
        note=f"B1: {task} {kind}, {envs} envs on PhysX: the robot meets the support and the main in every env")
from realm.robots.registry import shared_profiles
for robot in shared_profiles():
    SUITE[f"test_step_response_{robot}"] = dict(
        SUITE["test_shared_robot_smoke"], timeout=3600, cells=r"^RESPONSE .*",
        argv=["tooling/robots/controller_response.py", "step", "--robot", robot, "--viz", "none"],
        note=f"{robot}: every arm/finger column, measured gains, friction and step response")
SUITE["test_benchmark_e2e"] = dict(
    SUITE["test_shared_robot_smoke"], timeout=172800, cells=r"^E2E .*",
    argv=["tests/test_benchmark_e2e.py", "--scope", "smoke"],
    note="one supported task per robot/perturbation and DROID control mode, complete artifacts")
SUITE["test_benchmark_e2e_newton"] = dict(
    SUITE["test_benchmark_e2e"], argv=["tests/test_benchmark_e2e.py", "--scope", "smoke", "--sim_preset", "newton"],
    note="the end-to-end smoke matrix on Newton + OVRTX")

LEVELS = {
    "scenes": ["test_droid_scene_hold", *(f"test_b1_touch_{task}" for task, _kind in B1_TOUCH_CELLS),
               *(name for name, *_cell in B1_TOUCH_WIDE_CELLS)],
    "scenes_newton": ["test_droid_scene_hold_newton"],
    "preflight": ["test_newton_velocity_limit", "test_newton_joint_limits", "test_control_cpu", "test_droid_dynamics", "test_droid_torch", "test_droid_ik", "test_g1_ik_casadi", "test_droid_actuation_torch", "test_sim_snapshots", "test_fluid_usd", "test_prepared_assets", "test_twin_prepare_assets", "test_manipulator_usd", "test_yam_usd", "test_unitree_usd", "test_gripper_usd", "test_spawn_normalize_usd"],
    "performance": ["test_throughput", "test_throughput_newton"],
    "controls": [name for name in SUITE if name.startswith(("test_droid_control_", "test_step_response_"))],
    "e2e": ["test_benchmark_e2e"],
    "e2e_newton": ["test_benchmark_e2e_newton"],
    "determinism": [name for name in SUITE if name.startswith("test_determinism_")],
    "unitree": ["test_unitree", "test_unitree_usd", "test_shared_robot_unitree", "test_shared_robot_unitree_native",
                "test_step_response_G1_unitree", "test_step_response_G1_unitree_native"],
    "yam": [n for n in SUITE if n.startswith("test_yam")],
    "grippers": ["test_grippers", "test_camera_photometry", "test_gripper_usd", *(f"test_gripper_smoke_{robot}" for robot in GRIPPER_ROBOTS)],
    "shared_robots": [n for n in SUITE if n.startswith("test_shared_robot")],
    "smoke": LOCAL + ["test_env_smoke", "test_single_task"],
    "suite": LOCAL + ["test_env_smoke", "test_single_task", "test_single_task_switch",
                      "test_all_tasks", "test_vector_integrity", "test_perturbations_integrity"],
    "matrix": ["test_vector_integrity", "test_vector_integrity_perturbations"],
}
LEVELS["suite"] += [n for n in LEVELS["shared_robots"] if n not in LOCAL]
LEVELS["suite"] += [n for n in LEVELS["yam"] if n not in LOCAL]
LEVELS["suite"] += [n for n in LEVELS["unitree"] if n not in LOCAL and n not in LEVELS["suite"]]

#: A release cut's narrowing, written into the cut tree only (tooling/release/cut_droid.py; never in the source
#: tree, tests/test_cut_droid.py): the suite entries whose files the cut does not carry leave SUITE, LOCAL, LEVELS.
CUT_MANIFEST = PROJECT_ROOT / "CUT_MANIFEST.json"
if CUT_MANIFEST.is_file():
    _CUT_DROPPED = set(json.loads(CUT_MANIFEST.read_text())["dropped_suite_entries"])
    SUITE = {name: spec for name, spec in SUITE.items() if name not in _CUT_DROPPED}
    LOCAL = [name for name in LOCAL if name not in _CUT_DROPPED]
    LEVELS = {level: [name for name in names if name not in _CUT_DROPPED] for level, names in LEVELS.items()}


# Log signatures of cluster failures that are not simulator results: the test is rerun once
# and the retry is recorded. A stale /dev/shm segment from another user's process collides with a
# reused pid at Kit start (see wiki/Known-Issues.md).
INFRASTRUCTURE_SIGNATURES = ("Failed to create shared memory named carb-RStringInternals",)


def run_one(name, spec, args, outdir):
    result = _run_once(name, spec, args, outdir)
    if result["status"] in ("PASS",):
        return result
    text = Path(result["log"]).read_text(errors="replace")
    signature = next((sig for sig in INFRASTRUCTURE_SIGNATURES if sig in text), None)
    if signature is None:
        return result
    first_log = outdir / f"{name}.infrastructure-1.log"
    Path(result["log"]).rename(first_log)
    print(f"  {name}: infrastructure failure ({signature}); rerunning once (first log {first_log.name})", flush=True)
    result = _run_once(name, spec, args, outdir)
    result["infrastructure_retry"] = dict(signature=signature, first_log=str(first_log))
    return result


def _run_once(name, spec, args, outdir):
    log_path = outdir / f"{name}.log"
    file = str(PROJECT_ROOT / spec["argv"][0])
    if spec.get("local"):
        # No container, no allocation: a pure-Python test that reads source and config.
        if spec.get("pytest"):
            cmd = [sys.executable, "-m", "pytest", "-q", file] + spec["argv"][1:]
        else:
            cmd = [sys.executable, "-u", file] + spec["argv"][1:]
    else:
        python_args = ["-m", "pytest", "-q"] if spec.get("pytest") else ["-u"]
        # --sim_args reaches only container scripts (not pytest): e.g. a level on Newton (--sim_preset newton).
        extra = getattr(args, "sim_args", "")
        sim_args = shlex.split(extra) if extra and not spec.get("pytest") else []
        container_cmd = ["./scripts/run_apptainer.sh", "python", *python_args, *spec["argv"], *sim_args]
        inner = f"cd {shlex.quote(str(PROJECT_ROOT))} && exec {shlex.join(container_cmd)}"
        if args.jobid:
            cmd = ["srun", "--jobid", str(args.jobid), "--overlap", "bash", "-c", inner]
        else:
            cmd = ["bash", "-c", inner]

    timeout = args.timeout or spec["timeout"]
    started = time.time()
    timed_out = False
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT),
                                env=host_environment(os.environ) if spec.get("local") else dict(os.environ))
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            # SIGTERM first, and give srun time to forward it to the step's tasks. SIGKILL straight
            # to the local srun can leave the simulator running on the compute node, holding the
            # GPU against the next test in the sweep. Escalate only if it does not go.
            proc.terminate()
            try:
                rc = proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
    elapsed = time.time() - started

    text = log_path.read_text(errors="replace")
    status, matched = "NO_VERDICT", None
    for pattern, verdict in spec["verdict"]:
        m = re.search(pattern, text, re.M)
        if m:
            status, matched = verdict, m.group(0)[:200]
            break
    if timed_out:
        status = "TIMEOUT" if status == "NO_VERDICT" else status + "_AFTER_TIMEOUT"

    cells = re.findall(spec["cells"], text, re.M) if spec.get("cells") else []
    return {
        "name": name,
        "status": status,
        "verdict_line": matched,
        "exit_code": rc,          # recorded, never gated on -- Kit segfaults at teardown
        "timed_out": timed_out,
        "seconds": round(elapsed, 1),
        "log": str(log_path),
        "cells": cells,
        "argv": spec["argv"],
        "sim_args": getattr(args, "sim_args", "") or None,
        "note": spec["note"],
    }


def print_table(results, out, blob, ran=None):
    if blob:
        print(f"generated {blob.get('generated')}  jobid={blob.get('jobid')}")
    print("=" * 108)
    print(f"{'test':<40}{'status':<22}{'seconds':>9}  {'exit':>5}  {'cells':>6}  timed_out")
    print("-" * 108)
    for r in results:
        stale = ran is not None and r["name"] not in ran
        print(f"{('* ' if stale else '  ') + r['name']:<40}{r['status']:<22}{r['seconds']:>9}  "
              f"{r['exit_code']:>5}  {len(r.get('cells', [])):>6}  {r['timed_out']}")
    print("=" * 108)

    def _counts(rows):
        c = {}
        for r in rows:
            c[r["status"]] = c.get(r["status"], 0) + 1
        return "  ".join(f"{k}={v}" for k, v in sorted(c.items())) or "none"

    if ran is None:
        print(_counts(results))
    else:
        fresh = [r for r in results if r["name"] in ran]
        merged = [r for r in results if r["name"] not in ran]
        print(f"this run: {_counts(fresh)}")
        if merged:
            print(f"* merged from earlier runs against this --out, NOT run now: {_counts(merged)}")
    print(f"results: {out}")


#: Statuses that are not a failure of the code under test. SKIP is a test declining to run because
#: a precondition it cannot supply is absent (test_pi0_integration with no policy server).
OK_STATUSES = frozenset({"PASS", "SKIP"})


def write_junit(results, path, suite_name="realm"):
    import xml.etree.ElementTree as ET

    failures = sum(1 for r in results if r["status"] == "FAIL")
    skipped = sum(1 for r in results if r["status"] == "SKIP")
    errors = sum(1 for r in results
                 if r["status"] not in OK_STATUSES and r["status"] != "FAIL")

    ts = ET.Element("testsuite", name=suite_name, tests=str(len(results)),
                    failures=str(failures), errors=str(errors), skipped=str(skipped),
                    time=f"{sum(r['seconds'] for r in results):.1f}")
    for r in results:
        tc = ET.SubElement(ts, "testcase", classname=suite_name,
                           name=r["name"], time=f"{r['seconds']:.1f}")
        detail = (f"status={r['status']} exit={r['exit_code']} timed_out={r['timed_out']}\n"
                  f"verdict_line={r.get('verdict_line')}\nargv={' '.join(r['argv'])}\n"
                  f"log={r['log']}\nnote={r['note']}")
        if r["status"] == "SKIP":
            ET.SubElement(tc, "skipped", message=str(r.get("verdict_line") or "skipped"))
        elif r["status"] == "FAIL":
            ET.SubElement(tc, "failure",
                          message=str(r.get("verdict_line") or "FAIL")).text = detail
        elif r["status"] not in OK_STATUSES:
            ET.SubElement(tc, "error", message=r["status"]).text = detail
        if r.get("cells"):
            ET.SubElement(tc, "system-out").text = "\n".join(r["cells"])

    root = ET.ElementTree(ET.Element("testsuites"))
    root.getroot().append(ts)
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    root.write(path, encoding="utf-8", xml_declaration=True)
    print(f"junit: {path}  tests={len(results)} failures={failures} errors={errors} "
          f"skipped={skipped}")


def verdict_status(results, strict):
    if not strict:
        return 0
    bad = [r for r in results if r["status"] not in OK_STATUSES]
    if not bad:
        return 0
    print(f"\n--strict: {len(bad)} test(s) did not pass: "
          + ", ".join(f"{r['name']}={r['status']}" for r in bad), file=sys.stderr)
    return 1


def suite_revision():
    import hashlib

    from realm.version import source_sha256

    digest = hashlib.sha256(source_sha256().encode())
    paths = [path for folder in ("tests", "tooling") for path in (PROJECT_ROOT / folder).rglob("*.py")]
    paths.extend((PROJECT_ROOT / "tooling/realm_viewer").glob("analytics.md"))
    for path in sorted(paths):
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def require_running_allocation(jobid):
    result = subprocess.run(["squeue", "--noheader", "--jobs", str(jobid), "--format=%T"],
                            capture_output=True, text=True, check=True, timeout=10)
    if result.stdout.strip() != "RUNNING":
        raise ValueError(f"Slurm allocation {jobid} is not RUNNING: {result.stdout.strip() or 'missing'}")


def report_problems(blob, names, revision, junit=None):
    problems = []
    if not names:
        problems.append("verification selected no tests")
    if not blob.get("complete") or blob.get("suite_sha256") != revision:
        problems.append("verification is incomplete or belongs to different source/tests; rerun this gate")
    if not set(names) <= set(blob.get("selected", [])):
        problems.append("requested tests were not all selected in this invocation")
    for name in names:
        rows = [r for r in blob.get("results", []) if r["name"] == name]
        if len(rows) != 1 or rows[0].get("suite_sha256") != revision or rows[0]["status"] not in OK_STATUSES:
            problems.append(f"{name}: missing, stale, duplicated or failed verdict")
    if junit is not None:
        import xml.etree.ElementTree as ET

        try:
            cases = ET.parse(junit).findall(".//testcase")
            for name in names:
                matches = [case for case in cases if case.get("name") == name]
                if len(matches) != 1 or matches[0].find("failure") is not None or matches[0].find("error") is not None:
                    problems.append(f"{name}: missing or failed JUnit case")
        except (OSError, ET.ParseError) as exc:
            problems.append(f"JUnit evidence is missing or invalid: {exc}")
    return problems


def login_node_thp_off(environ=None, hostname=None) -> bool:
    """Turn transparent huge pages off for this runner and its children on a login node (A46.5), unless
    ``REALM_KEEP_THP=1``; True when it did. The cluster's login node ran kcompactd at 100 % with THP ``always``: numpy-heavy
    host tests stalled about 50x (make check: 6 TIMEOUTs; THP off: 149 PASS; test_plan_golden --check 1145 s ->
    24 s with the same hashes). Planning results do not depend on it. Test runner only, never library code."""
    import ctypes
    import socket

    environ = os.environ if environ is None else environ
    hostname = socket.gethostname() if hostname is None else hostname
    if not sys.platform.startswith("linux") or not hostname.startswith("login") or environ.get("REALM_KEEP_THP") == "1":
        return False
    try:
        return ctypes.CDLL(None).prctl(41, 1, 0, 0, 0) == 0     # PR_SET_THP_DISABLE, inherited by children
    except (OSError, AttributeError):
        return False


def main():
    if login_node_thp_off():
        print("run_suite: transparent huge pages off for this login-node run (REALM_KEEP_THP=1 keeps them)", flush=True)
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobid", default=None, help="Slurm job to srun --overlap into. Omit to run "
                                                 "on the current node.")
    p.add_argument("--out", default="suite_results.json")
    p.add_argument("--junit-xml", default=None, metavar="PATH",
                   help="also write a JUnit XML report here, ONCE, after the last test. This is "
                        "the CI gate: its ABSENCE means the driver itself died.")
    p.add_argument("--logdir", default=None, help="where per-test logs go (default: next to --out)")
    p.add_argument("--only", default=None,
                   help="comma-separated test names, or a tier: local/fast/medium/slow/server. "
                        "'local' is the container-free tier -- no GPU, no allocation, no image.")
    p.add_argument("--strict", action="store_true",
                   help="exit 1 if any test did not end PASS or SKIP. What CI gates on.")
    p.add_argument("--level", default=None, choices=sorted(LEVELS),
                   help="which gate to run: smoke, suite, matrix, shared_robots, yam, unitree or grippers. Alternative to --only.")
    p.add_argument("--list", action="store_true")
    p.add_argument("--report", action="store_true",
                   help="print the table from an existing --out JSON and exit, running nothing.")
    p.add_argument("--sim_args", default="",
                   help='extra simulator flags appended to every container script, e.g. '
                        '"--sim_preset newton" to run a level on Newton + OVRTX instead of the default engine.')
    p.add_argument("--timeout", type=int, default=None,
                   help="override every test's per-run timeout, in seconds.")
    args = p.parse_args()

    if args.list:
        for name, spec in SUITE.items():
            kind = "pytest" if spec.get("pytest") else "script"
            print(f"{name:<38}{spec['tier']:<8}{kind:<8}gpu={int(spec['needs_gpu'])} "
                  f"server={int(spec['needs_server'])}  {spec['note']}")
        return 0

    if args.level and args.only:
        print("--level and --only are alternatives; pass one", file=sys.stderr)
        return 2

    names = list(SUITE)
    if args.level:
        names = list(LEVELS[args.level])
    elif args.only:
        tiers = {s["tier"] for s in SUITE.values()}
        wanted = args.only.split(",")
        if set(wanted) <= tiers:
            names = [n for n in names if SUITE[n]["tier"] in wanted]
        else:
            missing = [n for n in wanted if n not in SUITE]
            if missing:
                print(f"unknown test(s): {missing}", file=sys.stderr)
                return 2
            names = list(dict.fromkeys(wanted))

    revision = suite_revision()
    if args.report:
        out = Path(args.out).absolute()
        if not out.exists():
            print(f"no results at {out}", file=sys.stderr)
            return 2
        blob = json.loads(out.read_text())
        if not args.only and not args.level:
            names = blob.get("selected", [r["name"] for r in blob.get("results", [])])
        rows = [r for r in blob.get("results", []) if r["name"] in names]
        print_table(rows, out, blob)
        problems = report_problems(blob, names, revision, args.junit_xml)
        if args.strict and problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        return verdict_status(rows, args.strict)

    if args.jobid:
        try:
            require_running_allocation(args.jobid)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"cannot use allocation: {exc}", file=sys.stderr)
            return 2

    out = Path(args.out).absolute()
    outdir = Path(args.logdir).absolute() if args.logdir else out.parent
    outdir.mkdir(parents=True, exist_ok=True)

    results = []
    if out.exists():
        try:
            results = json.loads(out.read_text()).get("results", [])
        except Exception:
            results = []
    results = [r for r in results if r["name"] not in names]

    def flush(complete=False):
        out.write_text(json.dumps(
            {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "jobid": args.jobid,
             "selected": names, "complete": complete, "suite_sha256": revision,
             "results": results}, indent=2))

    if args.junit_xml:
        Path(args.junit_xml).unlink(missing_ok=True)
    flush()
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        rec = run_one(name, SUITE[name], args, outdir)
        rec["suite_sha256"] = revision
        results.append(rec)
        flush()                       # JSON first, then print -- a killed driver still has a record
        print(f"  -> {rec['status']}  {rec['seconds']}s  exit={rec['exit_code']}"
              f"{' TIMED OUT' if rec['timed_out'] else ''}", flush=True)

    # Only the tests this invocation actually ran decide its status, and only they go in the XML.
    mine = [r for r in results if r["name"] in names]

    print_table(results, out, None, ran=set(names))
    if args.junit_xml:
        write_junit(mine, args.junit_xml)
    flush(complete=True)
    return verdict_status(mine, args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
