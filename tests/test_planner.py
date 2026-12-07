"""build_plan on the host: determinism, the task x perturbation matrix, and per-perturbation pins.

Uses tests/fakes/catalog.FakeCatalog so nothing here depends on the real SimReady catalogue YAML;
the last test builds the ten Default plans against the real catalogue and is skipped when it is
not present.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tests.fakes.catalog import FakeCatalog  # noqa: E402
from realm.config.shared import (  # noqa: E402
    DISTRACTOR_MAX_DIM,
    DRAWER_V_VIEW_KEYS,
    GAIN_RANGE,
    SIGMA_ABS_RANGE,
    UNSUPPORTED_BY_PERTURBATION,
    V_SC_NUM_DISTRACTORS,
)
from realm.environments.footprints import env_extent  # noqa: E402
from realm.environments.perturbations.b_hobj import PHYSICS_KEYS  # noqa: E402
from realm.environments.perturbations.registry import PERTURBATION_FNS  # noqa: E402
from realm.environments.perturbations.v_aug import signed_magnitude  # noqa: E402
from realm.environments.planner import (  # noqa: E402
    build_plan,
    load_stage_config,
    load_task_config,
    planner_robot_settings,
)
from tests._paths import droid_task_built, droid_task_cfg, eval_const_list  # noqa: E402
from tests._sweeps import COVERING, FAMILY_PERTURBATIONS, cases  # noqa: E402

ALL_TASKS = eval_const_list("SUPPORTED_TASKS")
TASKS = [t for t in ALL_TASKS if droid_task_built(t)]       # the built REALM10 twins
PARKED = [t for t in ALL_TASKS if not droid_task_built(t)]   # the drawer twins, until they are built
PERTURBATIONS = eval_const_list("SUPPORTED_PERTURBATIONS")
TASK_TYPES = {t: load_task_config(droid_task_cfg(t))["task_type"] for t in TASKS}
CATALOG = FakeCatalog()


def plan(task, perturbation="Default", num_envs=2, seed=1234, **kw):
    if task in PARKED:
        pytest.skip(f"{task}: twin not built yet (parked)")
    return build_plan(droid_task_cfg(task), perturbation, num_envs,
                      np.random.default_rng(seed), catalog=CATALOG, seed=seed, **kw)


# ------------------------------------------------------------------------------------------------
# registry / gating
# ------------------------------------------------------------------------------------------------
def test_registry_keys_match_eval_supported_perturbations():
    assert list(PERTURBATION_FNS) == PERTURBATIONS


def test_task_ids_stay_complete_and_a_parked_twin_fails_at_lookup():
    """--task_id 0-9 keeps the 1.x table; an id whose twin is not built names the missing config."""
    assert len(ALL_TASKS) == 10 and set(PARKED) <= {"open_drawer", "close_drawer"}
    for task in PARKED:
        with pytest.raises(FileNotFoundError, match=droid_task_cfg(task)):
            build_plan(droid_task_cfg(task), "Default", 1, np.random.default_rng(0), catalog=CATALOG)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("perturbation", PERTURBATIONS)
@pytest.mark.sweep(*(dict(task=task, perturbation=perturbation) for task, perturbation in COVERING))
def test_every_cell_builds_or_refuses_only_when_gated(task, perturbation):
    gated = TASK_TYPES[task] in UNSUPPORTED_BY_PERTURBATION.get(perturbation, ())
    if gated:
        with pytest.raises(NotImplementedError):
            plan(task, perturbation)
        return
    p = plan(task, perturbation, multi_view=True)
    assert p.num_envs == 2 and p.perturbation == perturbation and p.task == task
    for spec in p:
        main = spec.main_object()
        assert main.native_extent is not None or main.bounding_box is not None, main.name
        assert spec.spawn_bbox["x_min"] < spec.spawn_bbox["x_max"]
        assert [c.name for c in spec.cameras] == ["external_0", "external_1", "wrist"]
        assert spec.task_type in ("put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer")


# ------------------------------------------------------------------------------------------------
# determinism
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("perturbation", PERTURBATIONS)
@pytest.mark.sweep(*cases(perturbation=FAMILY_PERTURBATIONS))
def test_same_seed_same_plan_json(perturbation):
    task = "put_green_block_into_bowl"
    a = plan(task, perturbation, num_envs=3, seed=99, multi_view=True).to_json(sort_keys=True)
    b = plan(task, perturbation, num_envs=3, seed=99, multi_view=True).to_json(sort_keys=True)
    assert a == b


@pytest.mark.parametrize("perturbation", [p for p in PERTURBATIONS if p not in ("Default",)])
@pytest.mark.sweep(*cases(perturbation=FAMILY_PERTURBATIONS))
def test_different_seed_different_plan(perturbation):
    task = "put_green_block_into_bowl"
    a = plan(task, perturbation, seed=1).to_json(sort_keys=True)
    b = plan(task, perturbation, seed=2).to_json(sort_keys=True)
    assert a != b


def test_envs_of_one_wave_differ_and_each_draws_from_its_task_stream():
    """Each env draws from its own stream keyed on the task's global id, one parent draw per env: the
    V-AUG draw of env i is the first two draws of that stream."""
    from realm.environments.seeding import task_stream

    p = plan("pick_spoon", "V-AUG", num_envs=2, seed=5)
    assert p[0].image_aug != p[1].image_aug
    rng = np.random.default_rng(5)
    for spec in p:
        env_rng = task_stream(rng, "REALM_DROID10_TWIN/pick_spoon")
        assert spec.image_aug["sigma"] == pytest.approx(signed_magnitude(env_rng.uniform(-1, 1), *SIGMA_ABS_RANGE))
        assert spec.image_aug["alpha"] == pytest.approx(
            np.exp(signed_magnitude(env_rng.uniform(-1, 1), *np.log(GAIN_RANGE))))


def test_tasks_and_suites_do_not_share_draws_and_wave_size_does_not_matter():
    from realm.environments.planner import load_task_config
    from realm.environments.seeding import task_stream, task_words

    # the same seed and perturbation: two tasks draw different values
    a = [s.image_aug for s in plan("pick_spoon", "V-AUG", num_envs=4, seed=7)]
    b = [s.image_aug for s in plan("rotate_mug", "V-AUG", num_envs=4, seed=7)]
    assert all(x != y for x, y in zip(a, b))
    # rollout k is the same in a 4-env wave and in two 2-env waves of one evaluation stream
    rng = np.random.default_rng(7)
    halves = [s.image_aug for _ in range(2)
              for s in build_plan(droid_task_cfg("pick_spoon"), "V-AUG", 2, rng, catalog=CATALOG)]
    assert halves == a
    # the id is global: <suite>/<task>, carried by the task YAML (a suite copy keeps it)
    assert load_task_config(droid_task_cfg("pick_spoon"))["task_uuid"] == "REALM_DROID10_TWIN/pick_spoon"
    assert task_words("REALM_DROID10_TWIN/pick_spoon") != task_words("OTHER_SUITE/pick_spoon")
    one, other = (task_stream(np.random.default_rng(0), uid).integers(1 << 30)
                  for uid in ("REALM_DROID10_TWIN/pick_spoon", "OTHER_SUITE/pick_spoon"))
    assert one != other


def test_a_layout_that_does_not_fit_is_redrawn_from_the_same_stream():
    """Twin put_banana_into_box V-SC, seed 1234, env 0: the first layout cannot place one distractor on
    the round table. It is drawn again from the rollout's stream instead of failing the cell; the caller's
    stream still advances by one draw per env."""
    rng, ref = np.random.default_rng(1234), np.random.default_rng(1234)
    p = build_plan(droid_task_cfg("put_banana_into_box"), "V-SC", 2, rng, catalog=CATALOG)
    assert any("redrawn" in note for note in p[0].notes) and not any("redrawn" in note for note in p[1].notes)
    ref.integers(2 ** 63, size=2)
    assert rng.bit_generator.state == ref.bit_generator.state


def test_every_plan_consumes_one_parent_draw_per_env():
    for kind in ("Default", "V-SC"):
        rng, ref = np.random.default_rng(3), np.random.default_rng(3)
        build_plan(droid_task_cfg("rotate_mug"), kind, 4, rng, catalog=CATALOG)
        ref.integers(2 ** 63, size=4)
        assert rng.bit_generator.state == ref.bit_generator.state


# ------------------------------------------------------------------------------------------------
# base spec construction
# ------------------------------------------------------------------------------------------------
def test_relative_bbox_position_maps_to_env_aabb_centre(tmp_path):
    """The 1.x authoring convention the twins no longer use: metres from the spawn-bbox origin, dz to
    the AABB bottom, with a simready object taking its extent, mass and offset from the catalogue."""
    import yaml

    cfg = tmp_path / "default.yaml"
    cfg.write_text(yaml.safe_dump(dict(
        schema=2, task_type="put", instruction="put the green block in the bowl",
        instruction_obj_to_replace="green block", instruction_target_to_replace="bowl",
        instruction_verb_to_replace="put", stage="twin_put_green_block_into_bowl",
        camera_extrinsics={"cam1": "ep_000697_cam2", "cam2": "ep_000697_cam1"},
        objects=[dict(name="cube", role="main", kind="primitive", bounding_box=[0.03] * 3,
                      primitive=dict(shape="cube", rgba=[0, 1, 0, 1], label="green block"),
                      relative_bbox_position=[0.17, 0.36, 0.0]),
                 dict(name="bowl", role="target", kind="simready", asset="kitchenware_bowl_b01", semantic_class="bowl",
                      bounding_box=[0.2, 0.2, 0.07], relative_bbox_position=[0.4, 0.3, 0.0])])))
    spec = build_plan(cfg, "Default", 1, np.random.default_rng(0), catalog=CATALOG)[0]
    cube = spec.main_object()
    bbox = spec.spawn_bbox
    # relative_bbox_position [0.17, 0.36, 0.0], cube extent 0.03 -> resting on the surface
    assert cube.position == pytest.approx([bbox["x_min"] + 0.17, bbox["y_min"] + 0.36, bbox["z"] + 0.015])
    bowl = spec.target_object()
    assert bowl.asset == "kitchenware_bowl_b01" and bowl.native_extent == pytest.approx([0.173, 0.173, 0.060])
    assert bowl.bounding_box == pytest.approx([0.2, 0.2, 0.07]) and bowl.semantic_class == "bowl"
    assert bowl.position[2] == pytest.approx(bbox["z"] + 0.035)
    assert bowl.mass_kg == 0.5 and bowl.native_origin_offset == pytest.approx([0, 0, 0.03])


def test_stage_objects_robot_lights_and_cameras():
    spec = plan("rotate_mug", multi_view=False)[0]
    assert spec.stage == "twin_rotate_mug"
    assert spec.objects[0].role == "surface" and spec.objects[0].kind == "usd" and spec.objects[0].fixed_base
    assert spec.robot.definition == "droid" and spec.robot.base_height == pytest.approx(0.863891)
    assert len(spec.robot.reset_joint_pos) == 7
    assert {light.kind for light in spec.lights} == {"dome"}
    assert [light.name for light in spec.lights] == ["fill"]
    assert [c.name for c in spec.cameras] == ["external_0", "wrist"]
    wrist = spec.camera("wrist")
    assert wrist.is_wrist and wrist.mount_link and wrist.focal_length == pytest.approx(2.8)
    ext = spec.camera("external_0")
    assert (ext.width, ext.height) == (320, 180) and ext.focal_length == pytest.approx(9.825)
    assert ext.position[2] > spec.robot.base_height          # raised by the column, as in 1.x
    assert spec.extras["run_id"] == 0


def test_external_camera_pose_is_extrinsic_composed_onto_robot():
    from realm.environments.planner import load_camera_extrinsics
    spec = plan("rotate_mug")[0]
    key = load_task_config(droid_task_cfg("rotate_mug"))["camera_extrinsics"]["cam1"]
    e = load_camera_extrinsics()[key]
    cam = spec.camera("external_0")
    # robot at the origin with yaw 0: env pose = extrinsic + base column
    assert cam.position == pytest.approx([e["pos"][0], e["pos"][1], e["pos"][2] + spec.robot.base_height])
    assert cam.orientation == pytest.approx(e["rot"], abs=1e-6)


def test_run_ids_and_multi_env():
    p = plan("pick_spoon", num_envs=3, run_ids=[7, 8, 9])
    assert p.run_ids == [7, 8, 9] and [s.extras["run_id"] for s in p] == [7, 8, 9]
    with pytest.raises(ValueError):
        plan("pick_spoon", num_envs=2, run_ids=[1])


def test_drawer_tasks_have_articulation_and_openness():
    for task, openness in (("open_drawer", 0.0), ("close_drawer", 1.0)):
        spec = plan(task)[0]
        main = spec.main_object()
        assert main.kind == "usd" and main.fixed_base and main.articulation is not None
        assert main.articulation["joint"] == "drawer_joint_00"
        assert main.articulation["init_openness"] == openness
        assert main.articulation["init_pos"] == pytest.approx(0.3 * openness)
        assert spec.init_joint_openness == openness
        assert main.native_extent is not None
        # the cabinet stands on the twin's support table (its top at the cabinet's 1.x bottom, 4-decimal YAML)
        assert main.position[2] == pytest.approx(spec.spawn_bbox["z"] + env_extent(main)[2] / 2, abs=1e-3)


def test_switch_task_reads_joint_limits_at_build():
    spec = plan("push_switch")[0]
    main = spec.main_object()
    assert main.kind == "usd" and main.fixed_base
    assert main.articulation["joint"] == "rocker_joint"
    assert main.articulation["lower"] is None and main.articulation["upper"] is None
    assert main.articulation["init_pos"] is None
    assert main.native_extent == pytest.approx(main.bounding_box)   # authored at the config extent


def test_loaders_reject_legacy_schema(tmp_path):
    legacy = tmp_path / "default.yaml"
    legacy.write_text("task_type: put\ninstruction: x\nmain_objects: []\n")
    with pytest.raises(ValueError):
        load_task_config(legacy)
    assert load_stage_config("twin_pick_spoon")["name"] == "twin_pick_spoon"
    rs = planner_robot_settings("DROID")
    assert rs["definition"] == "droid" and "mount_link" in rs["wrist_camera"]


# ------------------------------------------------------------------------------------------------
# per-perturbation pins
# ------------------------------------------------------------------------------------------------
def test_v_sc_adds_distractors_within_max_dim_and_keeps_main_target():
    base = plan("put_green_block_into_bowl")[0]
    spec = plan("put_green_block_into_bowl", "V-SC")[0]
    assert len(spec.distractors()) == len(base.distractors()) + V_SC_NUM_DISTRACTORS
    assert spec.main_object().position == base.main_object().position
    assert spec.target_object().position == base.target_object().position
    bbox = spec.spawn_bbox
    for d in spec.distractors():
        assert d.kind == "simready" and d.extent is not None
        assert max(d.extent) <= DISTRACTOR_MAX_DIM + 1e-9, d.name
        assert bbox["x_min"] <= d.position[0] <= bbox["x_max"] and bbox["y_min"] <= d.position[1] <= bbox["y_max"]
        assert d.position[2] >= bbox["z"]
    # swapped: no distractor keeps the base asset, and none shares a category with the main / target
    base_assets = {d.name: d.asset for d in base.distractors()}
    for d in spec.distractors():
        assert d.asset != base_assets.get(d.name)
        assert CATALOG.get(d.asset).category != "bowl"


def test_vb_pose_keeps_main_inside_spawn_bbox_and_rests_on_surface():
    for task in ("put_green_block_into_bowl", "pick_spoon", "rotate_marker"):
        base = plan(task)[0]
        # 2.5.2: the yaw noise is drawn BEFORE the position, so placement guarantees the TURNED footprint:
        # inside the spawn bbox, or (no room there: the turned desk spoon) on the support within one
        # footprint of it.
        for spec in plan(task, "VB-POSE", num_envs=3):
            main = spec.main_object()
            ext = env_extent(main)
            grow = max(ext[0], ext[1])
            bbox = spec.spawn_bbox
            assert main.position != base.main_object().position, task
            assert bbox["x_min"] - grow + ext[0] / 2 - 1e-9 <= main.position[0] <= bbox["x_max"] + grow - ext[0] / 2 + 1e-9, task
            assert bbox["y_min"] - grow + ext[1] / 2 - 1e-9 <= main.position[1] <= bbox["y_max"] + grow - ext[1] / 2 + 1e-9, task
            assert main.position[2] == pytest.approx(bbox["z"] + ext[2] / 2)
            assert main.orientation != base.main_object().orientation, task
            for d in spec.distractors():
                # Distractors stay put, unless the light-body rule moved one out of the posed main's reach
                # (separate_light_bodies notes it: a 0.9 kg can beside a 2 g teaspoon).
                if any(n.startswith(f"placement: {d.name} moved") and "weighs under" in n for n in spec.notes):
                    continue
                assert d.position == base.object(d.name).position, task
            if spec.target_object() is not None:
                assert spec.target_object().position == base.target_object().position


def test_vb_pose_switch_moves_height_and_lateral_only():
    base = plan("push_switch")[0].main_object()
    for spec in plan("push_switch", "VB-POSE", num_envs=3):
        m = spec.main_object()
        assert m.position[0] == base.position[0]
        assert abs(m.position[1] - base.position[1]) <= 0.075 and abs(m.position[2] - base.position[2]) <= 0.15


def test_vb_mobj_scales_bounding_box_from_authored_anchor():
    spec = plan("put_green_block_into_bowl", "VB-MOBJ")[0]
    cube = spec.main_object()
    ratios = np.asarray(cube.bounding_box) / 0.03
    assert np.all((0.5 <= ratios) & (ratios <= 1.5)) and np.prod(ratios) <= 1.5 + 1e-9
    spec = plan("pick_water_bottle", "VB-MOBJ")[0]
    bb = spec.main_object().bounding_box
    assert all(0.02 - 1e-9 <= v <= 0.175 + 1e-9 for v in bb)


def test_b_hobj_physics_keys():
    main = plan("push_switch", "B-HOBJ")[0].main_object()     # an articulated main object
    assert set(PHYSICS_KEYS) <= set(main.physics) and main.physics["mass_clip_kg"] == 2.0
    assert all(np.exp(-1) <= main.physics[k] <= np.exp(1) for k in PHYSICS_KEYS)


def test_v_light_scales_every_light_and_sets_one_colour_temperature():
    from realm.config.shared import LIGHT_SCALE_RANGE
    from realm.environments.perturbations.v_light import blackbody_rgb, draw_light

    base = {light.name: light.intensity for light in plan("rotate_mug")[0].lights}
    scales = []
    for spec in plan("rotate_mug", "V-LIGHT", num_envs=8, seed=7):
        ratios = {round(light.intensity / base[light.name], 6) for light in spec.lights}
        assert len(ratios) == 1 and len(spec.lights) == len(base) == 1        # dome only; no overhead task disk
        scales.append(ratios.pop())
        colours = {tuple(light.color) for light in spec.lights}
        assert len(colours) == 1
        colour = colours.pop()
        red, _, blue = colour
        assert max(red, blue) == 1.0
        # the draw itself is recorded for what the LightSpecs do not cover: a background's own dome and backdrop
        assert spec.extras["light"] == dict(scale=pytest.approx(scales[-1], abs=1e-6), kelvin=spec.extras["light"]["kelvin"],
                                            color=list(colour))
    assert "light" not in plan("rotate_mug")[0].extras
    assert all(LIGHT_SCALE_RANGE[0] <= s <= LIGHT_SCALE_RANGE[1] for s in scales)
    rng = np.random.default_rng(0)
    draws = [draw_light(rng) for _ in range(400)]
    assert 220 < sum(d["scale"] < 1 for d in draws) < 330                     # darker more often, brighter too
    assert 80 < sum(d["color"][2] > d["color"][0] for d in draws) < 200      # cool as well as warm
    assert blackbody_rgb(2700)[2] < 0.6 and blackbody_rgb(9000)[0] < 0.9
    assert max(abs(c - 1.0) for c in blackbody_rgb(6600)) < 0.03


def test_v_aug_sharpens_and_brightens_as_often_as_it_blurs_and_darkens():
    from realm.environments.perturbations.v_aug import augment_image, draw_image_aug

    rng = np.random.default_rng(0)
    draws = [draw_image_aug(rng) for _ in range(400)]
    assert 150 < sum(d["sigma"] < 0 for d in draws) < 250 and 150 < sum(d["alpha"] > 1 for d in draws) < 250
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    image = np.zeros((32, 32, 3), np.uint8)
    image[:, 16:] = 100
    edge = lambda out: float(np.abs(np.diff(out[16, :, 0].astype(float))).max())  # noqa: E731
    assert edge(augment_image(image, 2.0, 1.0)) < edge(image) <= edge(augment_image(image, -2.0, 1.0))
    assert augment_image(image, -2.0, 1.0)[16, 14:18, 0].max() > 100            # overshoot at the edge
    assert augment_image(image, 0.0, 1.5)[0, 31, 0] == 150


def test_v_view_draws_one_real_droid_camera_pair():
    """Both external cameras take the two cameras of ONE episode of the DROID pool, unjittered; the named
    task-default poses (default, CP*, the 1.x ep_* picks) are never drawn."""
    from realm.geometry import camera_pose_in_env
    from realm.environments.perturbations.v_view import droid_pool
    from realm.environments.planner import load_camera_extrinsics

    table = load_camera_extrinsics()
    from realm.config.shared import V_VIEW_MAX_ROLL_DEG
    from realm.environments.perturbations.v_view import camera_roll_deg

    pool = droid_pool(table)
    every = [n[:-5] for n in table if n.startswith("droid_realm_") and n.endswith("_cam1")]
    assert 60000 < len(pool) < len(every) and "default" in table and "ep_001042_cam1" in table
    rolls = np.abs(camera_roll_deg([table[s + c]["rot"] for s in pool for c in ("_cam1", "_cam2")]))
    assert rolls.max() <= V_VIEW_MAX_ROLL_DEG                       # no strongly rolled view is ever drawn
    assert "droid_realm_ep_027742" not in pool                      # cam1 rolled 36 deg
    from scipy.spatial.transform import Rotation
    level, rolled = Rotation.from_euler("x", 60, degrees=True), Rotation.from_euler("zx", [25, 60], degrees=True)
    assert camera_roll_deg([level.as_quat()])[0] == pytest.approx(0, abs=1e-6)
    assert abs(camera_roll_deg([(level * Rotation.from_euler("z", 25, degrees=True)).as_quat()])[0]) == pytest.approx(25, abs=1e-6)
    assert rolled is not None
    base = plan("rotate_mug", multi_view=True)[0]
    seen = set()
    for spec in plan("rotate_mug", "V-VIEW", multi_view=True, num_envs=8):
        names = [note.rsplit(" ", 1)[-1] for note in spec.notes if note.startswith("V-VIEW")]
        assert len(names) == 2 and names[0].startswith("droid_realm_ep_") and names[0].endswith("_cam1")
        assert names[1] == names[0][:-1] + "2"
        seen.add(names[0])
        for name, cam in zip(names, ("external_0", "external_1")):
            pos, rot = camera_pose_in_env(table[name]["pos"], table[name]["rot"], spec.robot)
            assert spec.camera(cam).position == pytest.approx(pos) and spec.camera(cam).orientation == pytest.approx(rot)
            assert spec.camera(cam).position != base.camera(cam).position
        assert spec.camera("wrist").mount_link == base.camera("wrist").mount_link
    assert len(seen) == 8
    single = plan("rotate_mug", "V-VIEW")[0]
    assert [n for n in single.notes if n.startswith("V-VIEW")][0].endswith("_cam1")


def test_v_view_pins_the_drawer_cameras():
    drawer = plan("open_drawer", "V-VIEW", multi_view=True)[0]
    assert any(DRAWER_V_VIEW_KEYS[0] in n for n in drawer.notes) and any(DRAWER_V_VIEW_KEYS[1] in n for n in drawer.notes)


def test_semantic_perturbations_draw_from_cached_lists():
    cfg = load_task_config(droid_task_cfg("pick_spoon"))
    for pert in ("S-PROP", "S-LANG", "S-MO", "S-AFF", "S-INT"):
        spec = plan("pick_spoon", pert)[0]
        assert spec.instruction in cfg["cached_semantic_perturbations"][pert]


def test_drawer_s_lang_draws_synonyms_or_cached_variants():
    seen = {plan("open_drawer", "S-LANG", seed=s)[0].instruction for s in range(12)}
    assert len(seen) > 1


def test_sb_noun_promotes_a_distractor_and_rewrites_the_noun():
    spec = plan("put_green_block_into_bowl", "SB-NOUN")[0]
    main = spec.main_object()
    assert main.name != "cube" and "cube" in [d.name for d in spec.distractors()]
    assert "green block" not in spec.instruction and spec.instruction.endswith("in the bowl")
    assert len([o for o in spec.objects if o.role == "main"]) == 1


def test_sb_noun_on_a_drawer_selects_a_named_joint():
    drawer = plan("open_drawer", "SB-NOUN", seed=0)[0]
    assert drawer.main_object().articulation["joint"] in ("drawer_joint_00", "drawer_joint_01")
    assert ("middle" in drawer.instruction) == (drawer.main_object().articulation["joint"] == "drawer_joint_01")


def test_sb_vrb_changes_task_type_and_provides_a_target():
    for task in ("pick_spoon", "rotate_mug", "put_green_block_into_bowl", "stack_cubes"):
        base_type = TASK_TYPES[task]
        for spec in plan(task, "SB-VRB", num_envs=4):
            assert spec.task_type != base_type
            if spec.task_type in ("put", "stack"):
                assert spec.target_object() is not None
            assert spec.instruction and "_" not in spec.instruction
            if spec.task_type == "put":
                assert spec.instruction.startswith("put the") and " into the " in spec.instruction
            if spec.task_type == "stack":
                assert " on top of the " in spec.instruction
            assert spec.extras["sb_vrb"]["original_task_type"] == base_type
    # push_switch: no compatible skill for push, a declared refusal (A-R1 a), not a no-op that is Default renamed
    with pytest.raises(NotImplementedError, match="SB-VRB does not support task_type 'push'"):
        plan("push_switch", "SB-VRB")


def test_sb_vrb_receivers_match_the_new_verb():
    from realm.environments.perturbations.receivers import allowed

    for task in ("put_green_block_into_bowl", "rotate_marker", "pick_spoon", "stack_cubes"):
        for spec in plan(task, "SB-VRB", num_envs=6):
            if spec.task_type in ("put", "stack"):
                entry = CATALOG.get(spec.target_object().asset)
                assert allowed(entry.package, entry.category, "inside" if spec.task_type == "put" else "on",
                               max_dim=max(entry.extent))


def test_vsb_nobj_replaces_main_from_another_category():
    base = plan("pick_water_bottle")[0]
    for spec in plan("pick_water_bottle", "VSB-NOBJ", num_envs=4):
        main = spec.main_object()
        assert main.name == "bottle_of_water" and main.asset != base.main_object().asset
        assert CATALOG.get(main.asset).category != "bottle"
        # same footprint centre, and it stands in the pan as the bottle did: on the surface under its own
        # footprint (realm.environments.resting), within the pan floor's few millimetres of the bottle's bottom
        from realm.environments.resting import rest_height
        pan = spec.object("frying_pan")
        assert main.position[:2] == base.main_object().position[:2]
        assert main.bottom == pytest.approx(pan.bottom + rest_height(pan, main))
        assert main.bottom == pytest.approx(base.main_object().bottom, abs=0.005)
        assert max(main.extent) <= 0.15 + 1e-9
        assert "water bottle" not in spec.instruction and spec.instruction.startswith("pick up the ")


def test_v_aug_ranges():
    for spec in plan("stack_cubes", "V-AUG", num_envs=4):
        assert SIGMA_ABS_RANGE[0] <= abs(spec.image_aug["sigma"]) <= SIGMA_ABS_RANGE[1]
        gain = max(spec.image_aug["alpha"], 1 / spec.image_aug["alpha"])
        assert GAIN_RANGE[0] - 1e-9 <= gain <= GAIN_RANGE[1] + 1e-9



def test_v_bg_room_order_is_shared_and_unchanged():
    """The room index is an RNG draw: the planner and the runtime table use one ordered tuple."""
    from realm.config.shared import BACKGROUND_ROOMS
    from realm.environments.perturbations import v_bg
    from realm.sim.rooms import ROOMS as ROOM_TABLE

    assert BACKGROUND_ROOMS == ("simple_room", "warehouse", "office", "hospital")
    assert v_bg.ROOMS is BACKGROUND_ROOMS
    assert tuple(ROOM_TABLE) == BACKGROUND_ROOMS

def test_droid_plans_serialise_without_a_transfer():
    from realm.environments.planner import build_plan
    from realm.environments.spec import ScenePlan

    plan = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "Default", 1, np.random.default_rng(0))
    assert "transfer" not in plan.to_dict()["env_specs"][0]
    assert ScenePlan.from_dict(plan.to_dict()).env_specs[0].transfer is None

# ------------------------------------------------------------------------------------------------
# the real catalogue, when the ASSETS side has produced it
# ------------------------------------------------------------------------------------------------
REAL_CATALOG = PROJECT_ROOT / "realm/config/objects/simready_catalog.yaml"


@pytest.mark.skipif(not REAL_CATALOG.exists(), reason="realm/config/objects/simready_catalog.yaml not present")
def test_all_default_plans_build_against_the_real_catalogue():
    catalog_mod = pytest.importorskip("realm.assets.catalog")
    catalog = catalog_mod.Catalog.load(str(REAL_CATALOG))
    for task in TASKS:
        p = build_plan(droid_task_cfg(task), "Default", 1, np.random.default_rng(0),
                       catalog=catalog, multi_view=True)
        for obj in p[0].objects:
            if obj.kind == "simready":
                assert obj.native_extent is not None, f"{task}: {obj.asset} has no extent in the catalogue"


def test_augment_frames_matches_both_engines_former_loops(monkeypatch):
    """augment_frames replaces DROID's in-place loop and the shared engine's np.stack."""
    from realm.environments.perturbations import v_aug

    def fake(image, sigma, alpha):  # stands in for the cv2 blur (no cv2 on the host)
        return np.clip(np.asarray(image, np.float32)[..., :3] * alpha + sigma, 0, 255).astype(np.uint8)

    monkeypatch.setattr(v_aug, "augment_image", fake)
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (3, 4, 5, 3), dtype=np.uint8)
    augs = [{"sigma": 1.5, "alpha": 0.5}, None, {"sigma": 0.25, "alpha": 1.25}]
    droid = images.copy()                               # the former DROID loop
    for i, aug in enumerate(augs):
        if aug:
            droid[i] = fake(droid[i], float(aug["sigma"]), float(aug["alpha"]))
    before = images.copy()
    out = v_aug.augment_frames(images, augs)
    assert out.dtype == np.uint8 and np.array_equal(out, droid) and np.array_equal(images, before)
    assert v_aug.augment_frames(images, [None, {}, None]) is images

    gains = images.astype(np.float32) * np.float32(0.9)  # shared engine with look=real: float frames
    shared = np.stack([fake(f, **a) for f, a in zip(gains, [augs[0], augs[2], augs[0]])])
    out = v_aug.augment_frames(gains, [augs[0], augs[2], augs[0]]).astype(np.uint8, copy=False)
    assert np.array_equal(out, shared) and np.array_equal(gains, images.astype(np.float32) * np.float32(0.9))
