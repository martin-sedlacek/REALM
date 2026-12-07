"""P8.2 value census: the masses, densities and joint ranges REALM declares, against plausible and real values. Host.

    uv run python -m tooling.physics.value_census objects --out DIR              # every spawned body of every plan
    uv run python -m tooling.physics.value_census robots --usd-limits FILE.json   # simulated vs published limits
    uv run python -m tooling.physics.value_census replay --episodes 0 1 3 7       # real DROID joints vs sim limits

``objects`` plans every twin task x perturbation kind x seed on the DROID engine (8 rollouts per wave, as the
evaluation; shared robots spawn the same twin objects through the same path) and every native shared task x kind
x seed, then lists per movable body the mass it spawns with on each preset, the volume of its collider and the
effective density: mass over the volume the rule weighs (``material_volume``: an open mesh's walls, a closed mesh,
or the hull of filled goods; a primitive's solid), and mass over the hull (``hull rho``, the envelope). Masses come from where the spawn takes them: REALM's mass rule
(``realm.assets.mass_rule.decide_body``) on the facts ``realm/config/objects/plan_masses.yaml`` stores per asset
(the facts ``body_mass_facts`` measures at spawn, pinned by ``tests/test_collider_snapshot.py``), or the fallback
constant a spawn path authors instead. On PhysX a registry stand-in spawns the SimReady package behind it
(``realm.assets.shipped``); the packages PhysX spawns are the ``catalogue/<package>`` entries of
``tests/golden/collider_snapshot.json`` (measured with the assets present). A body whose facts are not stored is
listed as unmeasured on the host, never estimated.

Nothing here changes a default, a plan or an asset; ``robots`` reads a USD limit dump made with usd-core
(``tmp/code-quality/p8/p8_2_robot_usd_limits.py``). Module scope: numpy only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from realm.paths import host_path  # noqa: E402

#: Plausible effective density of a spawned body (kg/m^3): below, lighter than foam with air; above, denser than lead.
DENSITY_RANGE_KG_M3 = (30.0, 12000.0)
#: Lightest plausible body (kg): below this a body is lighter than a paper clip. A flag threshold for "look at this",
#: not a physical bound (A-R7.1): only a mass the rule derived fails it; an authored mass under it is listed.
MIN_MASS_KG = 0.002
#: Flags that list a body without failing the census (A-R7.1): an asset's own authored mass under the floor, and a
#: rule-derived part under the floor of an object whose total mass is above it (a bottle cap, a cup lid).
LISTED_FLAGS = ("authored_light", "light_part")
#: Mirrors of simulator-module constants the host cannot import (Isaac Lab / pxr / torch at module scope);
#: tests/test_value_census.py checks each against its source file.
MIRRORED = {
    "STAND_IN_DENSITY": ("realm/sim/assets.py", "DENSITY", 450.0),
    "OPEN_BOX_MASS": ("realm/sim/assets.py", "OPEN_BOX_MASS", 0.25),
    "OPEN_BOX_WALL": ("realm/sim/assets.py", "WALL", 0.006),
    "FLANGE_LENGTH": ("realm/sim/assets.py", "FLANGE_LENGTH", 0.050),
    "FLANGE_THICKNESS": ("realm/sim/assets.py", "FLANGE_THICKNESS", 0.010),
    "BALL_RADIUS": ("realm/sim/solids.py", "BALL_RADIUS", 0.003),
}
STAND_IN_DENSITY = MIRRORED["STAND_IN_DENSITY"][2]
OPEN_BOX_MASS = MIRRORED["OPEN_BOX_MASS"][2]
OPEN_BOX_WALL = MIRRORED["OPEN_BOX_WALL"][2]
FLANGE_LENGTH = MIRRORED["FLANGE_LENGTH"][2]
FLANGE_THICKNESS = MIRRORED["FLANGE_THICKNESS"][2]
BALL_RADIUS = MIRRORED["BALL_RADIUS"][2]
SEEDS = (0, 1234, 2026)
#: Rollouts per DROID wave: the evaluation's (structural kinds plan one per wave).
WAVE = 8
PRESETS = ("physx", "newton")
SNAPSHOT = PROJECT_ROOT / "tests" / "golden" / "collider_snapshot.json"


# --------------------------------------------------------------------------------------------------------------
# rules (pure)
# --------------------------------------------------------------------------------------------------------------
def primitive_volume(shape: str, extent) -> float:
    """m^3 of a primitive as the spawn shapes it: ``cube`` / ``box`` the extent; ``sphere`` (radius, ) or a
    ``cylinder`` (radius, height)."""
    shape = shape.lower()
    if shape in ("cube", "box", "cuboid"):
        x, y, z = (float(v) for v in extent)
        return x * y * z
    if shape == "sphere":
        (r,) = (float(v) for v in extent)
        return 4.0 / 3.0 * math.pi * r ** 3
    if shape == "cylinder":
        r, h = (float(v) for v in extent)
        return math.pi * r * r * h
    raise ValueError(f"unknown primitive shape {shape!r}")


def flags(mass_kg, volume_m3, fallback=None, mass_clip_kg=None, density_range=DENSITY_RANGE_KG_M3,
          min_mass_kg=MIN_MASS_KG, authored=False, object_kg=None) -> list:
    """The census flags of one body: ``density<lo`` / ``density>hi`` (mass over ``volume_m3``), ``mass>clip``,
    ``fallback:<constant>`` when its mass came from a constant instead of the rule, and under ``min_mass_kg``:
    ``authored_light`` (``authored``: the asset's own mass, listed), ``light_part`` (rule-derived, but its object's
    total ``object_kg`` is above the floor: listed) or ``mass<min`` (rule-derived: a failure). :data:`LISTED_FLAGS`
    never fail; every other flag does."""
    out = []
    if mass_kg is None:
        return ["unmeasured"]
    if volume_m3 and volume_m3 > 0:
        rho = mass_kg / volume_m3
        if rho < density_range[0]:
            out.append(f"density<{density_range[0]:g}")
        if rho > density_range[1]:
            out.append(f"density>{density_range[1]:g}")
    if mass_clip_kg is not None and mass_kg > mass_clip_kg:
        out.append(f"mass>{mass_clip_kg:g}kg")
    if mass_kg < min_mass_kg:
        if authored:
            out.append("authored_light")
        elif object_kg is not None and object_kg >= min_mass_kg:
            out.append("light_part")
        else:
            out.append(f"mass<{min_mass_kg * 1000:g}g")
    if fallback:
        out.append(f"fallback:{fallback}")
    return out


def hobj_masses(masses, mass_scale: float, mass_clip_kg=None) -> list:
    """Per-body masses B-HOBJ writes: ``min(mass x mass_scale, mass_clip_kg)`` (``realm.sim.hidden_physics``; a plan
    without ``mass_clip_kg`` clips at ``MASS_CLIP_KG`` there too)."""
    if mass_clip_kg is None:
        from realm.config.shared import MASS_CLIP_KG as mass_clip_kg
    return [min(float(m) * float(mass_scale), float(mass_clip_kg)) for m in masses]


def body_volumes(facts: dict, volume_scale: float = 1.0) -> tuple:
    """(solid m^3, hull m^3) of one stored body at ``volume_scale``: the rule's solid volume summed over its groups
    (the closed collider mesh where it fills its hull, else the hull) and the body's convex hull."""
    solid = sum(float(g.get("solid_m3") or 0.0) for g in (facts.get("groups") or {}).values())
    return solid * volume_scale, float(facts.get("hull_m3") or 0.0) * volume_scale


def material_volume(decision: dict) -> float:
    """m^3 the rule weighs for one decided body: its groups' class volumes (walls of an open mesh at the class's
    wall thickness, the closed mesh, or the hull for filled goods); mass over it is the material density."""
    return float(sum(g["volume_m3"] for g in decision["groups"]))


def rule_fallback(decision: dict):
    """The constant the rule fell back to for one decided body, or None: its default class or an authored density."""
    sources = {g["source"] for g in decision["groups"]}
    if "declared default" in sources:
        from realm.assets.mass_rule import PRIMITIVE_DEFAULT_CLASS

        return f"declared default class ({decision['groups'][0]['class']}; primitives: {PRIMITIVE_DEFAULT_CLASS})"
    if "default" in sources:
        return "mass_rule.DEFAULT_CLASS (unknown: 3 mm walls at 1000 kg/m^3)"
    if "authored density" in sources:
        return "authored density (no material class)"
    return None


def stored_body_rows(entry: dict, hints, volume_scale: float, articulated: bool = False) -> list:
    """One row per movable body of a plan_masses.yaml ``entry``: the mass the spawn gives it, its volumes, the
    decision and any fallback. ``articulated``: a link's authored mass stands, a link without one takes the rule
    (``mass_rule.decide_articulated_body``, as the spawn and the planner)."""
    from realm.assets.mass_rule import decide_articulated_body, decide_body

    rows = []
    for body in entry.get("bodies") or []:
        solid, hull = body_volumes(body, volume_scale)
        d = decide_body(body, tuple(hints), volume_scale)
        material = solid if d is None else material_volume(d)
        if articulated and body.get("authored_kg"):
            rows.append(dict(body=body.get("body"), mass_kg=body["authored_kg"], solid_m3=solid, hull_m3=hull,
                             material_m3=material, decision="authored (articulated)",
                             fallback=None,   # the asset's own authored mass (A-R7.1): not a fallback constant
                             classes=None))
            continue
        if articulated:
            d = decide_articulated_body(body, tuple(hints), volume_scale)
        if d is None:
            rows.append(dict(body=body.get("body"), mass_kg=None, solid_m3=solid, hull_m3=hull, material_m3=None,
                             decision="no volume to weigh", fallback=None, classes=None))
            continue
        fallback = rule_fallback(d)
        if d["decision"] == "authored" and fallback:
            fallback = None   # an authored mass within the band of a class-less estimate: the asset's own number
        rows.append(dict(body=body.get("body"), mass_kg=d["mass_kg"], solid_m3=solid, hull_m3=hull,
                         material_m3=material, decision=d["decision"], estimate_kg=d["estimate_kg"], authored_kg=d["authored_kg"],
                         classes="+".join(sorted({g["class"] for g in d["groups"]})), fallback=fallback))
    return rows


def open_box_parts(size, wall=OPEN_BOX_WALL, opening=None, flanged=False) -> list:
    """[(centre, size)] of the cuboids ``realm.sim.assets.open_box_usd`` builds (mirrored: that module needs pxr)."""
    sx, sy, sz = (float(v) for v in size)
    if flanged:
        fy, ft = FLANGE_LENGTH, FLANGE_THICKNESS
        return [((0, 0, 0), (sx, sy - 2 * fy, sz)),
                ((0, -(sy / 2 - fy / 2), sz / 2 - ft / 2), (sx, fy, ft)),
                ((0, sy / 2 - fy / 2, sz / 2 - ft / 2), (sx, fy, ft))]
    parts = [((0, 0, -sz / 2 + wall / 2), (sx, sy, wall)),
             ((-sx / 2 + wall / 2, 0, 0), (wall, sy, sz)), ((sx / 2 - wall / 2, 0, 0), (wall, sy, sz)),
             ((0, -sy / 2 + wall / 2, 0), (sx, wall, sz)), ((0, sy / 2 - wall / 2, 0), (sx, wall, sz))]
    if opening is not None:
        ox, oy = (float(v) for v in opening)
        zt = sz / 2 - wall / 2
        parts += [((0, -(oy / 2 + (sy - oy) / 4), zt), (sx, (sy - oy) / 2, wall)),
                  ((0, oy / 2 + (sy - oy) / 4, zt), (sx, (sy - oy) / 2, wall)),
                  ((-(ox / 2 + (sx - ox) / 4), 0, zt), ((sx - ox) / 2, oy, wall)),
                  ((ox / 2 + (sx - ox) / 4, 0, zt), ((sx - ox) / 2, oy, wall))]
    return parts


def open_box_facts(size, wall=OPEN_BOX_WALL, opening=None, flanged=False, authored_kg=OPEN_BOX_MASS) -> dict:
    """The facts ``body_mass_facts`` measures on a generated open box: closed cuboid colliders bound to a material
    with no material word (group ``""``), the root's authored ``OPEN_BOX_MASS`` and the hull of all parts."""
    parts = open_box_parts(size, wall, opening, flanged)
    vol = sum(s[0] * s[1] * s[2] for _, s in parts)
    area = sum(2 * (s[0] * s[1] + s[1] * s[2] + s[0] * s[2]) for _, s in parts)
    lo = np.min([np.subtract(c, np.divide(s, 2)) for c, s in parts], axis=0)
    hi = np.max([np.add(c, np.divide(s, 2)) for c, s in parts], axis=0)
    return dict(groups={"": dict(closed_m3=vol, closed_area_m2=area, open_area_m2=0.0, solid_m3=vol)},
                hull_m3=float(np.prod(hi - lo)), authored_kg=authored_kg, authored_density=None,
                convex_pieces=False, body="box")


def wider_than_real(sim, real, tol=1e-3, rel=0.0) -> list:
    """Which ends of a simulated range lie outside the real one: ``["lower", "upper"]`` subset; ``sim`` / ``real``
    are (lower, upper) with None for unknown. A symmetric limit (effort, velocity) is passed as (None, value);
    ``rel``: a relative margin on top of ``tol`` (the post's bar: plausible, not exact)."""
    out = []
    if real[0] is not None and sim[0] is not None and sim[0] < real[0] - tol - rel * abs(real[0]):
        out.append("lower")
    if real[1] is not None and sim[1] is not None and sim[1] > real[1] + tol + rel * abs(real[1]):
        out.append("upper")
    if real[1] is not None and sim[1] is None:
        out.append("unbounded")
    return out


def outside_limits(values: np.ndarray, lower, upper, tol=0.0) -> dict:
    """Per column of ``values`` (frames x joints): min, max, frames below ``lower - tol`` / above ``upper + tol``."""
    values = np.asarray(values, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    return dict(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist(),
                below=(values < lower - tol).sum(axis=0).tolist(), above=(values > upper + tol).sum(axis=0).tolist())


# --------------------------------------------------------------------------------------------------------------
# objects: DROID ObjectSpec path (DROID and the shared robots' twins) and the native shared path
# --------------------------------------------------------------------------------------------------------------
def shipped_packages(snapshot=SNAPSHOT) -> set:
    "SimReady packages PhysX spawns in place of a registry stand-in, from the collider snapshot (assets present)."
    data = json.loads(Path(snapshot).read_text())
    return {k.split("/")[1] for k in data.get("audit_assets", []) if k.startswith("catalogue/")}


def _registry_candidates() -> dict:
    "{object-list mass key: the SimReady package the row wraps} (read only)."
    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built, logical_path

    return {registry_mass_key(logical_path(key)): r["package"] for key, r in registry().items()
            if r.get("package") and is_built(r)}


def droid_object_rows(obj, preset: str, masses: dict, shipped: set, candidates: dict, catalog=None) -> list:
    """Rows of one DROID ``ObjectSpec`` on ``preset``: the spawn path ``realm.sim.objects.object_cfg`` takes."""
    from realm.assets.mass_rule import object_hint
    from realm.environments.masses import mass_key

    base = dict(name=obj.name, role=obj.role, kind=obj.kind, preset=preset)
    if obj.fixed_base and not obj.is_articulated:
        return []                                   # static scenery: no mass
    if obj.kind == "primitive":
        from realm.environments.masses import primitive_decision

        shape = obj.primitive["shape"]
        d = primitive_decision(obj)          # the spawn's call (realm.sim.objects.primitive_spawner)
        vol = float(d["groups"][0]["volume_m3"]) if d["groups"][0]["basis"] != "contents" else None
        solid = primitive_volume(*_primitive_dims(obj))
        return [dict(base, asset=f"primitive:{shape}", body=obj.name, mass_kg=d["mass_kg"], solid_m3=solid,
                     hull_m3=solid, material_m3=vol or solid, decision=d["decision"], estimate_kg=d["estimate_kg"],
                     authored_kg=d["authored_kg"], classes=d["groups"][0]["class"], fallback=rule_fallback(d),
                     hints=list(object_hint(obj)), scale=1.0)]
    key = mass_key(obj)
    asset = key
    if preset == "physx" and key in candidates and candidates[key] in shipped:
        asset = candidates[key]                   # realm.assets.shipped: the package spawns, same size and hint
    entry = masses.get(asset or "")
    sx, sy, sz = (float(v) for v in obj.scale)
    if not entry:
        return [dict(base, asset=asset or obj.usd_path, body=obj.name, mass_kg=None, solid_m3=None, hull_m3=None,
                     decision="unmeasured on host: no plan_masses.yaml facts", fallback=None, scale=sx * sy * sz)]
    hints = object_hint(obj, catalog if obj.kind == "simready" else None)
    rows = stored_body_rows(entry, hints, sx * sy * sz, articulated=obj.is_articulated)
    return [dict(base, asset=asset, scale=sx * sy * sz, hints=list(hints), **row) for row in rows]


def registry_mass_key(usd: str):
    """plan_masses.yaml key of an object-list row at ``usd`` (``assets/objects/<key>/model.usda``):
    ``registry/<key>`` (``realm.environments.resting.profile_key``)."""
    from types import SimpleNamespace

    from realm.environments.resting import profile_key

    return profile_key(SimpleNamespace(kind="usd", asset=None, usd_path=str(usd)))


def shared_object_rows(o: dict, masses: dict) -> list:
    """Rows of one native shared-engine object (``realm.sim.assets.spawn_cfg`` then the rule on a USD spawn)."""
    from realm.assets.registry import registry, stand_in_shape
    from realm.assets.mass_rule import decide_body, shared_object_hint
    from realm.assets.wrappers import extent, logical_path
    from realm.environments.task_specs import asset_key

    a = o["asset"]
    base = dict(name=o["name"], role=o["role"], kind=a["source"], preset="both")
    if o.get("fixed_base"):
        return []
    bbox = [float(v) for v in o["bounding_box"]]
    key = asset_key(a)
    reg = registry()
    hints = shared_object_hint(o)
    if key and key in reg:
        r = reg[key]
        mkey = registry_mass_key(logical_path(key))
        entry = masses.get(mkey)
        if not entry:
            return [dict(base, asset=key, body=o["name"], mass_kg=None, solid_m3=None, hull_m3=None,
                         decision="unmeasured on host: no plan_masses.yaml facts", fallback=None)]
        native = extent(r, bbox)
        scale = float(np.prod([b / n for b, n in zip(bbox, native)])) if native else 1.0
        if a.get("mass"):      # a task's curated mass is authored on the root, the rule treats it as authored
            entry = dict(entry, bodies=[dict(b, authored_kg=float(a["mass"])) for b in entry["bodies"]])
        rows = stored_body_rows(entry, hints, scale, articulated=bool(r.get("articulated")))
        for row in rows:
            if a.get("mass") and row["decision"] == "authored":
                row["fallback"] = "task mass"
        return [dict(base, asset=key, scale=scale, hints=list(hints), **row) for row in rows]
    category = a.get("category")
    shape = stand_in_shape(a, category, bbox)
    if shape == "OpenBox":
        facts = open_box_facts(bbox, opening=a.get("opening"), flanged=a.get("kind") == "flanged_part")
        d = decide_body(facts, tuple(hints), 1.0)
        solid, hull = body_volumes(facts)
        fallback = "OPEN_BOX_MASS" if d["decision"] == "authored" else rule_fallback(d)
        return [dict(base, asset="generated:open_box", body=o["name"], mass_kg=d["mass_kg"], solid_m3=solid,
                     hull_m3=hull, material_m3=material_volume(d), decision=d["decision"], estimate_kg=d["estimate_kg"], authored_kg=OPEN_BOX_MASS,
                     classes="+".join(sorted({g["class"] for g in d["groups"]})), fallback=fallback,
                     hints=list(hints))]
    if shape == "Cylinder":
        vol = primitive_volume("cylinder", [min(bbox[0], bbox[1]) / 2, bbox[2]])
    elif shape == "Sphere":
        vol = primitive_volume("sphere", [bbox[0] / 2])
    else:
        vol = primitive_volume("cube", bbox)
    if shape not in ("Cylinder", "Sphere") and a.get("mass"):
        mass, fallback = float(a["mass"]), "primitive's own mass"
    else:
        mass, fallback = STAND_IN_DENSITY * vol, "DENSITY (450 kg/m^3)"
    placeholder = a["source"] not in ("primitive", "generated")
    return [dict(base, asset=f"stand-in:{shape}" + (" (placeholder)" if placeholder else ""), body=o["name"],
                 mass_kg=mass, solid_m3=vol, hull_m3=vol, material_m3=vol, decision="authored (no mass rule on primitives)",
                 fallback=fallback, hints=list(hints))]


def _primitive_dims(obj) -> tuple:
    "(shape, dims) of a DROID primitive as ``primitive_volume`` takes them."
    from realm.sim.object_rules import cylinder_dims

    shape = obj.primitive["shape"]
    ext = [float(v) for v in obj.bounding_box]
    if shape == "sphere":
        return "sphere", [0.5 * min(ext)]
    if shape == "cylinder":
        _, r, h = cylinder_dims(ext)
        return "cylinder", [r, h]
    return "cube", ext


def foam_ball_count(spec: dict) -> int:
    "Foam balls a pour task fills its source with: ``rubric.n_foam_balls`` (mirrors ``realm.sim.shared_physics``)."
    return int((spec.get("rubric") or {}).get("n_foam_balls", 0))


def foam_ball_rows(count: int, spec: dict | None = None) -> list:
    "The pour task's balls (``realm.sim.shared_scene.foam_balls``, ``mass_rule.ball_decision``): one row for all."
    from realm.assets.mass_rule import ball_decision

    if not count:
        return []
    vol = primitive_volume("sphere", [BALL_RADIUS])
    d = ball_decision(spec or {}, BALL_RADIUS)
    return [dict(name=f"pour_particle_[0-{count - 1}]", role="particle", kind="pour ball", preset="both",
                 asset="SphereCfg", body="pour_particle", mass_kg=d["mass_kg"], solid_m3=vol, hull_m3=vol,
                 material_m3=vol, decision=d["decision"], classes=d["groups"][0]["class"], fallback=rule_fallback(d),
                 count=count)]


def twin_cells(seeds=SEEDS, tasks=None, kinds=None):
    """Yield (task, kind, seed, ScenePlan or reason) for every active twin task x kind x seed on DROID."""
    from realm.config.shared import COMPATIBILITY_MATRIX, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.planner import build_plan, load_task_config
    from tooling.common import twin_config
    from tooling.gallery import cells

    for task in tasks or cells.tasks()[0]:
        cfg = twin_config(task)
        task_type = load_task_config(cfg)["task_type"]
        for kind in kinds or cells.kinds():
            if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()) or (
                    kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]):
                yield task, kind, None, "declared refusal"
                continue
            for seed in seeds:
                plan = None
                for n in (WAVE, 1):
                    try:
                        plan = build_plan(cfg, kind, n, np.random.default_rng(seed), seed=seed, run_ids=list(range(n)))
                        break
                    except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
                        plan = f"{type(exc).__name__}: {exc}"
                yield task, kind, seed, plan


def native_cells(seeds=SEEDS, robot="YAM_crank_bimanual_aligned_pd_control", tasks=None, kinds=None):
    "Yield (task, kind, seed, plan dict or reason) for every native shared task x kind x seed."
    from realm.environments.shared_planner import KINDS, build_plan
    from realm.environments.task_specs import list_tasks
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    profile = ROBOTS[robot]()
    for task in tasks or list_tasks():
        for kind in kinds or KINDS:
            for seed in seeds:
                try:
                    plan = build_plan(task, profile, np.random.default_rng(seed), [0], kind, "studio")
                except Exception as exc:  # noqa: BLE001
                    plan = f"{type(exc).__name__}: {exc}"
                yield task, kind, seed, plan


def census(seeds=SEEDS, native=True, twin_tasks=None, kinds=None, native_tasks=None) -> dict:
    """Unique spawned bodies with every cell they appear in, the B-HOBJ mass range and the refused / failed cells."""
    from realm.assets.catalog import Catalog
    from realm.environments.masses import load_masses

    masses = load_masses()
    shipped, candidates = shipped_packages(), _registry_candidates()
    catalog = Catalog.load()
    bodies, skipped = {}, []

    def add(rows, cell, mass_scale=None, clip=None):
        for row in rows:
            k = (row["suite"], row["preset"], row["name"], row["asset"], row.get("body"),
                 round(row.get("scale") or 1.0, 6), tuple(row.get("hints") or ()))
            b = bodies.setdefault(k, dict(row, cells=set(), hobj_kg=[]))
            b["cells"].add(cell)
            if mass_scale is not None and row["role"] == "main" and row["mass_kg"] is not None:
                b["hobj_kg"].append(hobj_masses([row["mass_kg"]], mass_scale, clip)[0])

    for task, kind, seed, plan in twin_cells(seeds, twin_tasks, kinds):
        if isinstance(plan, str) or plan is None:
            skipped.append(dict(suite="twin", task=task, kind=kind, seed=seed, reason=plan))
            continue
        for spec in plan.env_specs:
            for obj in spec.objects:
                for preset in PRESETS:
                    rows = [dict(r, suite="twin", task=task) for r in
                            droid_object_rows(obj, preset, masses, shipped, candidates, catalog)]
                    phys = obj.physics or {}
                    add(rows, f"{task}:{kind}", phys.get("mass_scale"), phys.get("mass_clip_kg"))
    if native:
        for task, kind, seed, plan in native_cells(seeds, tasks=native_tasks, kinds=kinds):
            if isinstance(plan, str):
                skipped.append(dict(suite="native", task=task, kind=kind, seed=seed, reason=plan))
                continue
            physics = (plan["episodes"][0].get("physics") or {}) if plan.get("episodes") else {}
            for o in plan["task"]["objects"] + list(plan.get("pool") or []):
                rows = [dict(r, suite="native", task=task) for r in shared_object_rows(o, masses)]
                add(rows, f"{task}:{kind}", physics.get("mass_scale"), physics.get("mass_clip_kg"))
            add([dict(r, suite="native", task=task) for r in foam_ball_rows(foam_ball_count(plan["task"]), plan["task"])],
                f"{task}:{kind}")
    from realm.config.shared import MASS_CLIP_KG

    out = []
    totals = Counter()   # per spawned object (same asset, scale and hints): its bodies' summed mass
    for b in bodies.values():
        totals[_object_key(b)] += b["mass_kg"] or 0.0
    for b in bodies.values():
        vol = b.get("material_m3")
        b["density_kg_m3"] = b["mass_kg"] / vol if b["mass_kg"] and vol else None
        b["hull_density_kg_m3"] = b["mass_kg"] / b["hull_m3"] if b["mass_kg"] and b.get("hull_m3") else None
        b["object_kg"] = totals[_object_key(b)]
        b["flags"] = flags(b["mass_kg"], vol, b.get("fallback"), MASS_CLIP_KG,
                           authored=str(b.get("decision") or "").startswith("authored"), object_kg=b["object_kg"])
        if b["hobj_kg"]:
            b["hobj_range_kg"] = [min(b["hobj_kg"]), max(b["hobj_kg"])]
            b["flags"] += [f"B-HOBJ {f}" for f in flags(min(b["hobj_kg"]), None) if f.startswith("mass<")]
        b["cells"] = sorted(b["cells"])
        b["n_cells"] = len(b["cells"])
        del b["hobj_kg"]
        out.append(b)
    out.sort(key=lambda r: (r["suite"], r["task"], r["name"], r["preset"], str(r.get("body"))))
    return dict(bodies=out, skipped=skipped, mass_clip_kg=MASS_CLIP_KG, density_range=DENSITY_RANGE_KG_M3,
                min_mass_kg=MIN_MASS_KG, seeds=list(seeds))


def _fmt(v, digits=3):
    if v is None:
        return "-"
    return f"{v:.{digits}g}" if isinstance(v, float) else str(v)


def objects_markdown(result: dict, flagged_only=False) -> str:
    "The census as a markdown table (one row per unique body and preset)."
    head = ("| suite | task | object | role | preset | asset | body | kg | material L | rho kg/m^3 | hull rho | "
            "decision | B-HOBJ kg | flags |\n|" + "---|" * 14 + "\n")
    lines = []
    for b in result["bodies"]:
        if flagged_only and not b["flags"]:
            continue
        lines.append("| " + " | ".join([
            b["suite"], b["task"], b["name"], b["role"], b["preset"], str(b["asset"]), str(b.get("body")),
            _fmt(b["mass_kg"]), _fmt(None if b.get("material_m3") is None else b["material_m3"] * 1000),
            _fmt(b.get("density_kg_m3"), 4), _fmt(b.get("hull_density_kg_m3"), 3), str(b.get("decision")),
            "-" if "hobj_range_kg" not in b else f"{b['hobj_range_kg'][0]:.3g}-{b['hobj_range_kg'][1]:.3g}",
            ", ".join(b["flags"]) or "-"]) + " |")
    return head + "\n".join(lines) + "\n"


def _object_key(b: dict) -> tuple:
    "One spawn of an object (its bodies share it): the body key without the body."
    return (b.get("suite"), b.get("task"), b.get("name"), b.get("preset"), str(b.get("asset")),
            round(b.get("scale") or 1.0, 6), tuple(b.get("hints") or ()))


def failing(b: dict) -> list:
    "A body's flags that fail the census (every flag but :data:`LISTED_FLAGS`)."
    return [f for f in b["flags"] if f not in LISTED_FLAGS]


def summary(result: dict) -> dict:
    "Counts per flag (unique bodies) and per fallback constant; ``failures``: bodies with a failing flag."
    per_flag, per_fallback = Counter(), Counter()
    for b in result["bodies"]:
        for f in b["flags"]:
            per_flag[f.split(":")[0] if f.startswith("fallback") else f] += 1
        if b.get("fallback"):
            per_fallback[b["fallback"]] += 1
    return dict(bodies=len(result["bodies"]), flags=dict(per_flag), fallbacks=dict(per_fallback),
                failures=sum(bool(failing(b)) for b in result["bodies"]),
                skipped=dict(Counter(f"{s['suite']}: {str(s['reason']).split(':')[0]}" for s in result["skipped"])))


# --------------------------------------------------------------------------------------------------------------
# robots: simulated limits against the manufacturers' published numbers
# --------------------------------------------------------------------------------------------------------------
#: The robot families' reference data (published joint and gripper numbers, where the spawn overrides the USD limits):
#: one file per family, the families this tree carries (``realm/config/robots/<family>/reference.yaml``).
REFERENCE_GLOB = "realm/config/robots/*/reference.yaml"


def references() -> list:
    "The reference files of this tree, loaded: ``[{rank, robots, grippers}]``."
    from realm.config.io import load_yaml

    return [load_yaml(path.read_text()) for path in sorted(PROJECT_ROOT.glob(REFERENCE_GLOB))]


def _real_joints(real: dict) -> dict:
    "{joint: dict(pos=(lo, hi), vel, effort, source)} of a reference's ``real`` table (``source``: per joint or shared)."
    return {joint: dict(pos=tuple(row["pos"]), vel=row.get("vel"), effort=row.get("effort"),
                        source=row.get("source", real.get("source")))
            for joint, row in real["joints"].items()}


def reference_robots() -> dict:
    """{robot: its reference entry}, in report order (each file's ``rank.robots``, then its order); ``real``: the
    published joint numbers as :func:`compare_joints` takes them."""
    files = sorted(references(), key=lambda data: data["rank"]["robots"])
    return {robot: dict(entry, real=_real_joints(entry["real"])) for data in files
            for robot, entry in (data.get("robots") or {}).items()}


def reference_grippers() -> dict:
    "{gripper: stroke (m, total opening), speed (m/s, total), force (N) as published}, in report order."
    files = sorted(references(), key=lambda data: data["rank"]["grippers"])
    return {name: {k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}
            for data in files for name, row in (data.get("grippers") or {}).items()}


#: Effort and velocity limits within this fraction of the published number are not flagged (motor sheets disagree
#: by more: the DM4340 peak torque is listed as 27 and as 40 N m).
RATE_REL_TOL = 0.10


def compare_joints(sim: dict, real: dict) -> list:
    """Rows of simulated (``{joint: dict(pos, vel, effort, where)}``) against ``real`` (a reference's published
    joints, :func:`reference_robots`)."""
    rows = []
    for joint, r in real.items():
        s = sim.get(joint)
        if s is None:
            continue
        wide = dict(pos=wider_than_real(s["pos"], r["pos"]),
                    vel=wider_than_real((None, s.get("vel")), (None, r.get("vel")), rel=RATE_REL_TOL) if r.get("vel") else [],
                    effort=wider_than_real((None, s.get("effort")), (None, r.get("effort")), rel=RATE_REL_TOL)
                    if r.get("effort") else [])
        rows.append(dict(joint=joint, sim=s, real=r, wider={k: v for k, v in wide.items() if v}))
    return rows


def sim_joint_table(usd: dict, robot: str, entry: dict | None = None) -> dict:
    """{joint: dict(pos, vel, effort, where)}: the USD dump overridden by the actuator config the spawn applies (the
    robot's reference ``overrides``, :data:`OVERRIDES`)."""
    entry = reference_robots()[robot] if entry is None else entry
    joints = usd[entry["usd"]]["joints"]
    out = {j: dict(pos=(v["lower"], v["upper"]), vel=v["max_velocity"], effort=v["drive_max_force"], where="USD")
           for j, v in joints.items()}
    rule = entry.get("overrides")
    if rule is not None:
        OVERRIDES[rule["kind"]](out, rule)
    return out


def _settings(rule: dict) -> dict:
    from realm.config.io import load_yaml

    return load_yaml((PROJECT_ROOT / rule["settings"]).read_text())


def _actuator_groups(out: dict, rule: dict) -> None:
    "The velocity and effort limits of the definition's actuator groups, on the joints named ``joints*``."
    for group in _settings(rule)["actuators"].values():
        for j in out:
            if j.startswith(rule["joints"]) and any(_match(p, j) for p in group["joints"]):
                out[j].update(vel=group["velocity_limit"], effort=group["effort_limit"], where=rule["where"])


def _arm_settings(out: dict, rule: dict) -> None:
    "Per arm joint the settings' ``arm_effort``, ``arm_velocity`` (None: the USD's) and ``joint_limits`` (the range)."
    cfg, label = _settings(rule), rule["label"]
    for i, joint in enumerate(rule["joints"]):
        vel = (cfg.get("arm_velocity") or [None] * len(rule["joints"]))[i]
        pos = (cfg.get("joint_limits") or {}).get(joint)
        out[joint].update(effort=cfg["arm_effort"][i], vel=vel if vel is not None else out[joint]["vel"],
                          where="USD pos" if pos is None else f"{label} joint_limits")
        if pos is not None:
            out[joint]["pos"] = tuple(float(v) for v in pos)
        out[joint]["where"] += f"; {label} arm_effort" + (
            "; arm_velocity" if vel is not None else "; velocity not authored (engine default)")


def _soft_limits(out: dict, rule: dict) -> None:
    "The settings' ``soft_limits`` factor scales every range about its centre; ``effort``: joint -> settings key."
    cfg = _settings(rule)
    for s in out.values():
        if s["pos"][0] is not None:
            c, h = (s["pos"][0] + s["pos"][1]) / 2, (s["pos"][1] - s["pos"][0]) / 2 * cfg["soft_limits"]
            s.update(pos=(c - h, c + h), where=f"USD x soft_limits {cfg['soft_limits']}")
    for joint, key in (rule.get("effort") or {}).items():
        out[joint].update(effort=cfg[key], where=f"{rule['label']} {key}")


#: How a robot's spawn overrides its USD limits (its reference ``overrides.kind``).
OVERRIDES = dict(actuator_groups=_actuator_groups, arm_settings=_arm_settings, soft_limits=_soft_limits)


def _match(pattern: str, name: str) -> bool:
    import re

    return re.fullmatch(pattern, name) is not None


def robots_report(usd: dict) -> dict:
    "Per robot of the reference files the joint comparison rows (sides folded to the left arm for the bimanual ones)."
    return {robot: compare_joints(sim_joint_table(usd, robot, entry), entry["real"])
            for robot, entry in reference_robots().items()}


# --------------------------------------------------------------------------------------------------------------
# replay: real DROID joints against the simulated limits
# --------------------------------------------------------------------------------------------------------------
#: The DROID 1.0.1 LeRobot dataset on this host (``droid_dataset`` of realm/config/host_paths.yaml); None: pass --root.
DROID_ROOT = host_path("droid_dataset")


def droid_episode(episode: int, root=DROID_ROOT) -> dict:
    "Recorded joint position / velocity arrays of one DROID 1.0.1 episode (LeRobot v2.1 parquet)."
    import pandas as pd

    f = Path(root) / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet"
    df = pd.read_parquet(f)
    return {c: np.stack(df[c].to_numpy()).astype(float) for c in
            ("observation.state.joint_position", "action.joint_position", "action.joint_velocity",
             "observation.state.gripper_position", "action.gripper_position") if c in df}


def replay_report(episodes, root=DROID_ROOT) -> dict:
    "Per episode and channel: min / max per joint and frames outside the Franka limits (the simulated ones)."
    lo, hi = np.array([row["pos"] for row in reference_robots()["DROID"]["real"].values()]).T
    out = {}
    for ep in episodes:
        data = droid_episode(ep, root)
        row = {}
        for c in ("observation.state.joint_position", "action.joint_position"):
            row[c] = outside_limits(data[c], lo, hi)
        v = np.abs(data["action.joint_velocity"])
        row["action.joint_velocity|max"] = v.max(axis=0).tolist()
        row["frames"] = int(len(data["action.joint_position"]))
        out[int(ep)] = row
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("objects")
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    o.add_argument("--no-native", action="store_true")
    r = sub.add_parser("robots")
    r.add_argument("--usd-limits", type=Path, required=True)
    r.add_argument("--out", type=Path)
    e = sub.add_parser("replay")
    e.add_argument("--episodes", nargs="+", type=int, default=[0, 1, 3, 7])
    e.add_argument("--root", type=Path, default=DROID_ROOT, required=DROID_ROOT is None)
    e.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "objects":
        result = census(args.seeds, native=not args.no_native)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "objects.json").write_text(json.dumps(result, indent=1, default=str))
        (args.out / "objects.md").write_text(objects_markdown(result))
        (args.out / "objects_flagged.md").write_text(objects_markdown(result, flagged_only=True))
        print(json.dumps(summary(result), indent=1))
    elif args.cmd == "robots":
        res = robots_report(json.loads(args.usd_limits.read_text()))
        text = json.dumps(dict(joints=res, grippers=reference_grippers()), indent=1, default=str)
        (args.out.write_text(text) if args.out else print(text))
        for robot, rows in res.items():
            for row in rows:
                if row["wider"]:
                    print(robot, row["joint"], row["wider"], "sim", row["sim"]["pos"], row["sim"].get("effort"),
                          "real", row["real"]["pos"], row["real"].get("effort"))
    else:
        res = replay_report(args.episodes, args.root)
        text = json.dumps(res, indent=1)
        (args.out.write_text(text) if args.out else print(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
