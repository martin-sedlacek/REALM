"""REALM's one mass rule (realm/assets/mass_rule.py): material classes, the decision, plausible masses for known
objects, plan masses equal to spawn masses, and both engines' spawn paths calling the same function."""

import re
from pathlib import Path

import numpy as np
import pytest

from realm.assets.mass_rule import CLASSES, decide, decide_body, hint_class, material_class, resolve_class
from realm.config.shared import PLAUSIBLE_MASS_RATIO

REPO = Path(__file__).resolve().parents[1]


# ---- material classes -------------------------------------------------------------------------------

@pytest.mark.parametrize("names,hints,expected", [
    (["m_opaque__metal__spoon_b01"], ("teaspoon",), "steel"),
    (["physics_mat_m_opaque__metal__mug_a01"], ("mug",), "steel"),           # a metal mug is steel, not ceramic
    (["frosted_glass"], ("wine glass",), "glass"),
    (["WhitePorcelain", "BisquePorcelain"], ("bowl",), "ceramic"),
    (["m_opaque__ceramic__mug_c01"], ("cup",), "ceramic"),
    (["m_opaque__paper__dishwarecuppaper_a01"], ("cup",), "paper"),
    (["m_opaque__organic__banana_a01"], ("banana",), "produce"),
    (["m_opaque__organic__muffin_a01"], ("muffin",), "baked"),               # organic refined by the noun
    (["m_opaque__plant__lemon_fresh_a01"], ("lemon",), "produce"),
    (["m_opaque__metal__can_b01"], ("can",), "liquid_filled"),               # what is inside dominates
    (["m_opaque__plastic__bottledWater_c01"], ("water bottle",), "liquid_filled"),
    (["m_opaque__plastic__chips_b01"], ("bag of chips",), "packaged"),
    (["m_opaque__fabric__sponge_a01"], ("sponge",), "foam"),
    (["SharedTextureMaterial"], ("plate",), "ceramic"),                       # no material word: the noun
    (["SharedTextureMaterial"], ("lemon half",), "produce"),
    (["SharedTextureMaterial"], ("paper cup",), "paper"),                    # a material word before the noun
    (["SharedTextureMaterial"], ("trash can",), "plastic"),                  # not a filled can
    (["Material"], ("widget",), "unknown"),
])
def test_material_class_resolution(names, hints, expected):
    cls, density, source = resolve_class(material_class(names), hints)
    assert cls == expected, (names, hints, source)
    assert density == CLASSES[cls][0]


def test_densities_are_plausible_for_their_material():
    expected = dict(steel=(7700, 8000), aluminium=(2600, 2800), glass=(2400, 2600), ceramic=(2200, 2600),
                    plastic=(900, 1450), wood=(500, 900), paper=(600, 1000), produce=(850, 1100), food=(900, 1200),
                    foam=(10, 150), fabric=(50, 600), liquid_filled=(900, 1100), unknown=(1000, 1000))
    for cls, (lo, hi) in expected.items():
        assert lo <= CLASSES[cls][0] <= hi, cls
    assert hint_class(("wine glass",)) == "glass" and hint_class(("teaspoon",)) == "steel"
    assert resolve_class(None, (), authored_density=950.0) == ("unknown", 950.0, "authored density")
    assert resolve_class(None, ()) == ("unknown", 1000.0, "default")


# ---- hint phrase tables (realm/config/objects/mass_classes.yaml) ---------------------------------------

def test_phrase_tables_are_read_in_file_order_and_validated():
    from realm.assets.mass_rule import PhraseTables, phrase_tables

    tables = phrase_tables()
    assert [c for c, _ in tables.overrides] == ["liquid_filled", "packaged", "inflated", "foam"]
    assert "trash can" in tables.not_overrides
    assert [len(p) for p, _ in tables.nouns] == sorted((len(p) for p, _ in tables.nouns), reverse=True)
    assert ("teaspoon", "steel") in tables.nouns and all(c in CLASSES for _, c in tables.nouns)
    with pytest.raises(ValueError, match="unknown classes"):
        PhraseTables.from_dict(dict(noun_classes=dict(unobtainium=["widget"])))


def test_injected_phrase_tables_replace_the_file():
    from realm.assets.mass_rule import PhraseTables, override_class

    tables = PhraseTables.from_dict(dict(override_phrases=dict(packaged=["widget"]), not_override_phrases=["widget box"],
                                         noun_classes=dict(stone=["gizmo"], wood=["big gizmo"])))
    assert resolve_class(None, ("widget",), tables=tables)[:2] == ("packaged", CLASSES["packaged"][0])
    assert override_class(("widget box",), tables) is None
    assert hint_class(("gizmo",), tables) == "stone" and hint_class(("big gizmo",), tables) == "wood"
    assert hint_class(("teaspoon",), tables) is None                   # not in these tables
    assert override_class(("can",)) == "liquid_filled" and override_class(("trash can",)) is None


#: Catalogue category nouns (``catalog.category_noun``) the hint tables give no class: scenery and an appliance;
#: their masses come from material bindings / authored density, else the default class.
CATALOGUE_GAPS = {"counter", "desk", "table", "toaster", "workbench"}
#: Object-list categories the hint tables give no class.
REGISTRY_GAPS = {"battery", "gym shoe", "table lamp", "toaster oven", "top cabinet",
                 "lan cable"}  # YUBI-Real2Sim's LAN cable: no cable class yet (its task authors the mass)


def _unresolved(nouns):
    return {n for n in nouns if resolve_class(None, (n,))[0] == "unknown"}


def test_every_catalogue_noun_resolves_to_a_class():
    from realm.assets.catalog import Catalog, category_noun

    nouns = {category_noun(c) for c in Catalog.load().categories()}
    assert len(nouns) > 50
    assert _unresolved(nouns) == CATALOGUE_GAPS, "add the noun to mass_classes.yaml, or list it as a gap"


def test_every_registry_noun_resolves_to_a_class():
    import yaml

    from realm.assets.wrappers import REGISTRY_FILE as registry
    if not registry.exists():
        pytest.skip("registry not on this host")
    nouns = {row["category"].replace("_", " ") for row in yaml.safe_load(registry.read_text()).values()}
    assert len(nouns) > 50
    assert _unresolved(nouns) == REGISTRY_GAPS, "add the noun to mass_classes.yaml, or list it as a gap"


def _body(group="", closed=1e-4, area=0.0, open_area=0.0, solid=None, hull=None, authored=None):
    return dict(groups={group: dict(closed_m3=closed, closed_area_m2=area, open_area_m2=open_area,
                                    solid_m3=closed if solid is None else solid)},
                hull_m3=hull if hull is not None else closed, authored_kg=authored, authored_density=None)


def test_the_fallback_class_weighs_walls_not_a_solid():
    """V4: a body no rule classifies is 3 mm walls at water density, so the fallback cannot weigh a closed solid at
    kilograms (part_to_blue_container's 18 x 33 x 6 cm part was 2.66 kg as a solid at 1000 kg/m^3)."""
    from realm.assets.mass_rule import DEFAULT_CLASS, DEFAULT_WALL_M, solid_geometry

    volume, area = solid_geometry("cube", (0.18, 0.31, 0.06))
    body = dict(groups={"": dict(closed_m3=volume, closed_area_m2=area, open_area_m2=0.0, solid_m3=volume)},
                hull_m3=volume, authored_kg=None, authored_density=None, convex_pieces=False)
    d = decide_body(body, ("part",))
    assert d["groups"][0]["class"] == DEFAULT_CLASS and d["groups"][0]["source"] == "default"
    assert d["mass_kg"] == pytest.approx(1000.0 * area * DEFAULT_WALL_M) and d["mass_kg"] < 0.6
    # a thin closed body stays its own volume (the shell is never more than the solid)
    thin, thin_area = solid_geometry("cube", (0.1, 0.1, 0.004))
    body["groups"][""].update(closed_m3=thin, closed_area_m2=thin_area, solid_m3=thin)
    assert decide_body(body, ())["mass_kg"] == pytest.approx(1000.0 * thin)


def test_the_decision_keeps_plausible_authored_masses_only():
    lo, hi = PLAUSIBLE_MASS_RATIO
    assert (lo, hi) == (0.5, 1.5)
    # a 100 cm^3 ceramic body: 0.23 kg
    d = decide_body(_body("ceramic"), ("mug",))
    assert d["estimate_kg"] == pytest.approx(0.23) and d["decision"] == "estimate"
    assert decide_body(_body("ceramic", authored=0.3), ("mug",))["mass_kg"] == pytest.approx(0.3)      # 1.3x kept
    assert decide_body(_body("ceramic", authored=1.0), ("mug",))["mass_kg"] == pytest.approx(0.23)     # 4.3x
    assert decide_body(_body("ceramic", authored=0.05), ("mug",))["mass_kg"] == pytest.approx(0.23)    # 0.2x
    # the estimate scales with the volume scale, an authored mass does not: the decision is at the spawn scale
    assert decide_body(_body("ceramic", authored=0.3), ("mug",), 0.125)["mass_kg"] == pytest.approx(0.23 * 0.125)
    # an open shell weighs its area x the class's wall; a sheet class caps a closed block at its walls
    assert decide_body(_body("steel", closed=0.0, open_area=0.01), ())["mass_kg"] == pytest.approx(7850 * 0.01 * 0.001)
    box = decide_body(_body("paper", closed=0.18, area=1.9), ("box",))
    assert box["mass_kg"] == pytest.approx(700 * 1.9 * 0.001)
    # a solid class takes its hull where the closed mesh is a skin; contents take the hull
    assert decide_body(_body("produce", closed=1e-5, solid=2e-4, hull=2e-4), ())["mass_kg"] == pytest.approx(0.19)
    assert decide_body(_body("aluminium", closed=0.0, open_area=0.026, hull=3.15e-4), ("can",))["mass_kg"] == pytest.approx(0.315)
    assert decide_body(dict(groups={}, hull_m3=0.0), ()) is None
    assert decide([_body("ceramic"), _body("steel", closed=1e-6)], ()) == pytest.approx(0.23 + 0.00785)


# ---- known objects: the recorded twin / catalogue assets ---------------------------------------------

#: (plan_masses.yaml key, the object's semantic hint, plausible kg range)
KNOWN = [
    ("registry/kitchenware_spoon_b01", ("teaspoon", "teaspoon"), (0.012, 0.045)),
    ("kitchenware_spoon_b01", ("teaspoon", "teaspoon"), (0.012, 0.045)),        # what PhysX spawns for it
    ("registry/dishware_glass_wine_a01", ("wine glass", "wineglass"), (0.10, 0.30)),
    ("registry/forgecad_drinking_glass", ("water glass", "water_glass"), (0.15, 0.45)),
    ("kitchenware_mug_b01", ("mug", "mug"), (0.25, 0.50)),
    ("registry/kitchenware_mug_c01", ("mug", "mug"), (0.25, 0.50)),
    ("registry/food_beverage_can_b01", ("can", "can_of_soda"), (0.25, 0.45)),
    ("registry/food_produce_banana_b01", ("banana", "banana"), (0.09, 0.20)),
    ("registry/kitchenware_bowl_c01", ("bowl", "bowl"), (0.25, 0.85)),
    ("registry/kitchenware_bowl_e01", ("bowl", "bowl"), (0.08, 0.40)),
]


def _masses():
    from realm.environments.masses import load_masses

    masses = load_masses()
    if not masses:
        pytest.skip("plan_masses.yaml not generated")
    return masses


@pytest.mark.parametrize("key,hints,band", KNOWN)
def test_known_objects_land_in_plausible_ranges(key, hints, band):
    from realm.environments.masses import entry_mass

    entry = _masses().get(key)
    assert entry, key
    m = entry_mass(entry, hints, 1.0)
    assert band[0] <= m <= band[1], (key, m)


def test_known_catalogue_objects():
    from realm.assets.catalog import Catalog
    from realm.environments.masses import entry_mass

    masses, catalog = _masses(), Catalog.load()
    bands = dict(sponge=(0.003, 0.06), banana=(0.09, 0.25), mug=(0.15, 0.6), spoon=(0.01, 0.5),
                 wineglass=(0.08, 0.35), can=(0.1, 0.9), bowl=(0.1, 2.0))   # a 33 cm serving bowl: 1.8 kg
    seen = set()
    for entry in catalog:
        band = bands.get(entry.category)
        if band is None or entry.package not in masses:
            continue
        m = entry_mass(masses[entry.package], (entry.noun, entry.category, entry.package), 1.0)
        assert band[0] <= m <= band[1], (entry.package, m)
        seen.add(entry.category)
    assert seen == set(bands)


def test_a_primitive_is_weighed_by_the_rule():
    """A41/A42.3: no body bypasses the rule. A primitive's class comes from its task entry (``primitive.material``),
    else its hint, else the declared default (not the water-density ``unknown``); its own mass is kept in the band."""
    from realm.assets.mass_rule import PRIMITIVE_DEFAULT_CLASS, decide_primitive, solid_geometry
    from realm.environments.masses import plan_mass, primitive_decision
    from realm.environments.spec import ObjectSpec

    def cube(name, size=0.05, **primitive):
        return ObjectSpec(name=name, role="main", kind="primitive", position=[0, 0, 0],
                          primitive={"shape": "cube", **primitive}, bounding_box=[size] * 3)

    assert plan_mass(cube("green_block")) == pytest.approx(0.05 ** 3 * CLASSES["wood"].density)      # "block"
    assert plan_mass(cube("thing")) == pytest.approx(0.05 ** 3 * CLASSES[PRIMITIVE_DEFAULT_CLASS].density)
    assert primitive_decision(cube("thing"))["groups"][0]["source"] == "declared default"
    steel = primitive_decision(cube("green_block", material="steel"))
    assert steel["groups"][0]["source"] == "task entry" and steel["mass_kg"] == pytest.approx(0.05 ** 3 * 7850)
    with pytest.raises(ValueError):
        primitive_decision(cube("x", material="unobtainium"))
    kept = dataclasses_replace(cube("green_block"), mass_kg=0.1)
    assert plan_mass(kept) == pytest.approx(0.1)                                   # 1.14x the estimate: kept
    assert plan_mass(dataclasses_replace(cube("green_block"), mass_kg=0.5)) == pytest.approx(0.0875)
    # a sheet class weighs a thin solid by its walls, as the rule weighs any closed mesh
    v, a = solid_geometry("cube", (0.08, 0.04, 0.0025))
    assert decide_primitive(v, a, ("yellow card",))["mass_kg"] == pytest.approx(min(v, a * 0.001) * 700)
    assert solid_geometry("sphere", (0.003,))[0] == pytest.approx(4 / 3 * np.pi * 0.003 ** 3)


def dataclasses_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)


def test_pour_balls_are_weighed_by_the_rule():
    from realm.assets.mass_rule import BALL_DEFAULT_CLASS, ball_decision

    r = 0.003
    default = ball_decision(dict(rubric=dict(n_foam_balls=6)), r)
    assert default["mass_kg"] == pytest.approx(4 / 3 * np.pi * r ** 3 * CLASSES[BALL_DEFAULT_CLASS].density)
    assert default["groups"][0]["source"] == "declared default"
    foam = ball_decision(dict(rubric=dict(n_foam_balls=6, ball_material="foam")), r)
    assert foam["mass_kg"] == pytest.approx(4 / 3 * np.pi * r ** 3 * 50.0)


def test_articulated_objects_plan_the_mass_they_spawn_with():
    """The spawn keeps an articulated object's authored masses (apply_collider_rules' legacy branch, both
    engines); the planner reads the same numbers from the stored facts (A42.4: one source), not the rule."""
    from realm.environments.masses import authored_mass, load_masses, mass_key, plan_mass
    from realm.environments.planner import build_plan
    from tooling.common import twin_config

    plan = build_plan(twin_config("push_switch"), "Default", 1, np.random.default_rng(0), seed=0, run_ids=[0])
    (switch,) = [o for o in plan.env_specs[0].objects if o.is_articulated]
    entry = load_masses()[mass_key(switch)]
    assert mass_key(switch) == "realm_switch"
    assert plan_mass(switch) == pytest.approx(sum(b["authored_kg"] for b in entry["bodies"])) == pytest.approx(0.27)
    assert entry["decision"]["mass_kg"] != pytest.approx(0.27)        # the rule would decide another mass
    assert authored_mass(dict(bodies=[dict(authored_kg=0.1), dict(authored_kg=None)])) is None


def test_an_articulated_link_without_an_authored_mass_takes_the_rule():
    """A-R9.3: a drawer link authors no mass, so it gets the material-class decision every other body gets (the
    noun ``drawer`` -> wood), not the engine's default density by omission; the switch's authored links stand."""
    from realm.assets.mass_rule import CLASSES, decide_articulated_body, object_hint
    from realm.environments.masses import load_masses, mass_key, plan_mass
    from tooling.physics import reference_rollouts as rr

    drawer = rr.plan_specs("open_drawer", "Default", 1234, 1)[0].main_object()
    bodies = load_masses()[mass_key(drawer)]["bodies"]
    decisions = [decide_articulated_body(b, object_hint(drawer)) for b in bodies]
    assert len(decisions) == 5 and all(d["decision"] == "estimate" for d in decisions)
    assert {g["class"] for d in decisions for g in d["groups"]} == {"wood"}
    solid = bodies[0]["groups"][""]["closed_m3"]
    assert decisions[0]["mass_kg"] == pytest.approx(CLASSES["wood"].density * solid)
    assert plan_mass(drawer) == pytest.approx(sum(d["mass_kg"] for d in decisions))
    assert decide_articulated_body(dict(authored_kg=0.25, groups={}), ())["mass_kg"] == 0.25


def test_every_registry_stand_in_has_stored_facts():
    """Every built object-list row has a plan_masses.yaml entry under its profile key (``registry/<key>``)."""
    from types import SimpleNamespace

    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built, logical_path
    from realm.environments.resting import profile_key

    masses = _masses()
    missing = [name for name, row in registry().items() if is_built(row)
               and profile_key(SimpleNamespace(kind="usd", asset=None, usd_path=logical_path(name))) not in masses]
    assert not missing


def test_registry_stand_ins_weigh_what_their_shipped_packages_weigh():
    """PhysX spawns the SimReady package behind a registry stand-in (realm.assets.shipped), Newton the stand-in:
    under one hint both weigh the same (same mesh, same material names, same authored mass)."""
    from realm.assets.registry import registry
    from realm.environments.masses import entry_mass

    masses = _masses()
    pairs = 0
    for name, item in registry().items():
        if item.get("articulated") or not item.get("package"):
            continue
        key = f"registry/{name}"
        if key not in masses or item["package"] not in masses:
            continue
        hints = (item["category"].replace("_", " "),)
        a, b = entry_mass(masses[key], hints), entry_mass(masses[item["package"]], hints)
        if key in {k for k, _, _ in KNOWN}:
            assert a == pytest.approx(b, rel=1e-4), (key, a, b)
        pairs += 1
    assert pairs > 20


# ---- the spawn step on synthetic and real stages -----------------------------------------------------

def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return pts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def _stage(material="m_opaque__ceramic__block", authored=None, delete_api=False, scale=None):
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/obj")
    if scale is not None:
        root.AddScaleOp().Set(Gf.Vec3f(*scale))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/obj/block")
    pts, faces = _box([0, 0, 0], [0.1, 0.1, 0.1])
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.ravel()])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    mat = UsdShade.Material.Define(stage, f"/obj/{material}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if authored is not None:
        api = UsdPhysics.MassAPI.Apply(mesh.GetPrim())
        api.CreateMassAttr(authored)
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        if delete_api:             # a registry wrapper: `delete apiSchemas = ["PhysicsMassAPI"]` over the source
            mesh.GetPrim().RemoveAPI(UsdPhysics.MassAPI)
    return stage, root.GetPrim(), mesh.GetPrim()


def test_spawn_rule_on_a_synthetic_stage():
    _stage()
    from pxr import Gf, UsdPhysics

    from realm.sim.colliders import apply_mass_rule, body_mass_facts

    # a closed 10 cm ceramic block: 2.3 kg; authored 10 kg is replaced, inertia from the block
    stage, root, mesh = _stage(authored=10.0)
    notes = []
    assert apply_mass_rule(root, ("block",), notes=notes) == 1
    assert UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(2.3)
    assert UsdPhysics.MassAPI(mesh).GetMassAttr().Get() == pytest.approx(2.3)
    moments = UsdPhysics.MassAPI(mesh).GetDiagonalInertiaAttr().Get()
    assert all(m == pytest.approx(2.3 * 0.02 / 12, rel=1e-5) for m in moments)
    assert "ceramic, estimate" in notes[0]
    assert apply_mass_rule(root, ("block",)) == 0                                  # idempotent
    # a plausible authored mass is kept, also where a wrapper deleted the MassAPI that carried it
    for delete in (False, True):
        stage, root, mesh = _stage(authored=2.0, delete_api=delete)
        facts = body_mass_facts(root)[0][1]
        assert facts["authored_kg"] == 2.0 and facts["groups"]["ceramic"]["closed_m3"] == pytest.approx(1e-3)
        apply_mass_rule(root, ("block",))
        assert UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(2.0)
    # the spawn scale: facts at scale 1, the estimate at the spawned volume
    stage, root, mesh = _stage(scale=(0.5, 0.5, 0.5))
    assert body_mass_facts(root)[0][1]["groups"]["ceramic"]["closed_m3"] == pytest.approx(1e-3)
    apply_mass_rule(root, ("block",))
    assert UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(2.3 / 8)
    # static bodies are left alone
    stage, root, mesh = _stage()
    assert apply_mass_rule(root, (), movable=False) == 0 and not root.GetAttribute("physics:mass").HasAuthoredValue()
    # PhysX drops a collider's principal axes: the share only, the authored collider inertia / centre of mass unset
    stage, root, mesh = _stage(authored=10.0)
    UsdPhysics.MassAPI(mesh).CreateCenterOfMassAttr(Gf.Vec3f(0.01, 0.0, 0.0))
    assert apply_mass_rule(root, ("block",), engine="physx") == 1
    api = UsdPhysics.MassAPI(mesh)
    assert api.GetMassAttr().Get() == pytest.approx(2.3) and UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(2.3)
    assert tuple(api.GetDiagonalInertiaAttr().Get()) == (0.0, 0.0, 0.0)
    assert all(v == -np.inf for v in api.GetCenterOfMassAttr().Get())
    assert not api.GetPrincipalAxesAttr().HasAuthoredValue()


def test_mass_is_split_over_colliders_by_material():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics, UsdShade, Vt

    from realm.sim.colliders import apply_mass_rule

    stage = usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    parts = {}
    for name, lo, material in (("blade", 0.0, "m_opaque__metal__blade"), ("handle", 0.2, "m_opaque__wood__handle")):
        mesh = UsdGeom.Mesh.Define(stage, f"/obj/{name}")
        pts, faces = _box([lo, 0, 0], [lo + 0.1, 0.02, 0.01])
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.ravel()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material.Define(stage, f"/obj/{material}"))
        parts[name] = mesh.GetPrim()
    apply_mass_rule(root, ("knife",))
    v = 0.1 * 0.02 * 0.01
    assert UsdPhysics.MassAPI(parts["blade"]).GetMassAttr().Get() == pytest.approx(7850 * v)
    assert UsdPhysics.MassAPI(parts["handle"]).GetMassAttr().Get() == pytest.approx(700 * v)
    assert UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(8550 * v)


# ---- one implementation, both engines ----------------------------------------------------------------

def _src(rel):
    return (REPO / rel).read_text()


def test_both_engines_and_both_builders_call_the_one_rule():
    # the shared post-spawn step authors masses only through apply_collider_rules -> apply_mass_rule
    finish = _src("realm/sim/spawn_normalize.py")
    assert re.search(r"apply_collider_rules\(prim, engine=engine,.*hints=hints\)", finish, re.S)
    colliders = _src("realm/sim/colliders/author.py")
    mass = _src("realm/sim/mass.py")
    assert "changed = apply_mass_rule(prim, hints" in colliders
    assert "def plan_masses(" not in colliders + mass and "MASS_RULE_MAX_FACTOR" not in colliders + mass
    # DROID builder (both engines; the shared engine's twin objects come through it too) and the shared engine
    assert "hints=object_hint(spec, catalog)" in _src("realm/sim/objects.py")
    assert "from realm.sim.objects import" in _src("realm/sim/shared_twins.py")
    assert "hints=shared_object_hint(o)" in _src("realm/sim/shared_scene.py")
    assert "hints=hints" in _src("realm/sim/shared_scene.py")
    # no engine-specific density defaults left: the shared engine's 500 kg/m^3 registry override is gone
    assets = _src("realm/sim/assets.py")
    assert "USD_DENSITY" not in assets and "density=r.get(" not in assets
    # the planner decides with the same function the spawn step calls, on facts measured by the same function
    assert "from realm.assets.mass_rule import decide" in _src("realm/environments/masses.py")
    assert "body_mass_facts" in _src("tooling/placement/plan_masses.py")
    assert "decide_body(facts, tuple(hints or ()), volume_scale)" in mass


def test_hints_are_the_same_for_a_stand_in_and_its_shipped_package():
    import dataclasses

    from realm.assets.mass_rule import object_hint, shared_object_hint
    from realm.environments.spec import ObjectSpec

    wrapper = ObjectSpec(name="teaspoon", role="main", kind="usd", position=[0, 0, 0], semantic_class="teaspoon",
                         usd_path="${REALM_ASSET_ROOT}/bimanual/assets/objects/teaspoon__eilfij/model.usda")
    package = dataclasses.replace(wrapper, usd_path="${REALM_ASSET_ROOT}/simready/x/simready_usd/sm_x_01.usd")
    assert object_hint(wrapper) == object_hint(package) == ("teaspoon", "teaspoon")
    shared = dict(name="teaspoon", asset=dict(source="droid_twin", object=dataclasses.asdict(wrapper)))
    assert shared_object_hint(shared) == object_hint(wrapper)
