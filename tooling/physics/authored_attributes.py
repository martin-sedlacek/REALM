"""R2.7 input (host): per twin object, the physics attributes its USD authors and what REALM's spawn does with each.

    REALM_ASSET_ROOT=<asset root> uv run --locked --with usd-core==26.11 python -m tooling.physics.authored_attributes \
        --out tmp/r15/r2_7/authored.json --page wiki/r15/authored-attributes.md [--seed 1234]

For every object of the ten DROID twins' Default plans at ``--seed`` (DROID x {Default, B-HOBJ} spawn the same
objects), and per preset, the file the engine reads: on PhysX a registry stand-in's shipped SimReady package
(``realm.assets.shipped``, the packages ``tests/golden/collider_snapshot.json`` records), on Newton the row's
wrapper, read here as its source (the wrapper references it; :data:`WRAPPER_STRIP` lists the schemas the builder
removes from a non-articulated source, ``realm/sim/wrapper_usd.py`` ``STRIP``); a SimReady object its package with
the engine's variants (``SIMREADY_VARIANTS``); a repo asset (the cabinet, the switch) its file. Every authored
attribute in a physics namespace is listed with its values and prim count, and the rule that decides it
(:data:`RULES`, one table for every object: no object is named). Read only: stages are opened, variants selected in
memory, nothing is saved; the wrapper cache is never built here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: Attribute namespaces listed (every other authored attribute is render or metadata).
NAMESPACES = ("physics:", "physx", "newton:", "drive:", "state:", "mujoco:", "material:binding")
#: Schemas the wrapper builder removes from every prim of a non-articulated source (``realm/sim/wrapper_usd.py``).
WRAPPER_STRIP = ("PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsArticulationRootAPI", "PhysxRigidBodyAPI",
                 "PhysxArticulationAPI", "PhysxContactReportAPI")
#: The schemas an attribute namespace belongs to (an attribute is read only where one of them is applied; the wrapper
#: strips :data:`WRAPPER_STRIP`). ``physics:density`` is a mass or a material property.
SCHEMA_OF = (("physxRigidBody:", ("PhysxRigidBodyAPI",)), ("physxArticulation:", ("PhysxArticulationAPI",)),
             ("physxContactReport:", ("PhysxContactReportAPI",)), ("physxCollision:", ("PhysxCollisionAPI",)),
             ("physxConvexHullCollision:", ("PhysxConvexHullCollisionAPI",)),
             ("physxConvexDecompositionCollision:", ("PhysxConvexDecompositionCollisionAPI",)),
             ("physxSDFMeshCollision:", ("PhysxSDFMeshCollisionAPI",)), ("physxMaterial:", ("PhysxMaterialAPI",)),
             ("physics:density", ("PhysicsMassAPI", "PhysicsMaterialAPI")),
             ("physics:mass", ("PhysicsMassAPI",)), ("physics:centerOfMass", ("PhysicsMassAPI",)),
             ("physics:diagonalInertia", ("PhysicsMassAPI",)), ("physics:principalAxes", ("PhysicsMassAPI",)),
             ("physics:rigidBodyEnabled", ("PhysicsRigidBodyAPI",)), ("physics:kinematicEnabled", ("PhysicsRigidBodyAPI",)),
             ("physics:velocity", ("PhysicsRigidBodyAPI",)), ("physics:angularVelocity", ("PhysicsRigidBodyAPI",)),
             ("physics:startsAsleep", ("PhysicsRigidBodyAPI",)), ("physics:approximation", ("PhysicsMeshCollisionAPI",)),
             ("physics:collisionEnabled", ("PhysicsCollisionAPI",)))

_REALM_BODIES = "realm/sim/assets.py _rigid / _collision (REALM's generated bodies only: depenetration 1.0 m/s, 16 / 1, 4 mm / 0)"
#: (attribute regex, rule for a movable non-articulated object, rule for an articulated one). First match wins.
RULES = (
    (r"physics:(mass|density|centerOfMass|diagonalInertia|principalAxes)",
     "overridden: the mass rule authors body mass and collider shares, inertia and centre of mass unset on PhysX "
     "(composed), per collider on Newton (realm/sim/mass.py apply_mass_rule)",
     "in effect where authored: an articulated link keeps its authored mass, one without takes the mass rule "
     "(realm/sim/objects.py normalizer_spawner, apply_mass_rule unauthored_only)"),
    (r"physics:approximation",
     "kept unless the collider ladder changes it (realm/sim/colliders/ladder.py; decision in "
     "tests/golden/collider_snapshot.json)", "in effect: the articulated spawn skips the collider rules"),
    (r"material:binding.*", "overridden: every collider bound to its class material (realm/sim/materials.py)",
     "overridden: every collider bound to its class material (realm/sim/objects.py normalizer_spawner)"),
    (r"physics:(staticFriction|dynamicFriction|restitution)|physxMaterial:.*",
     "not stepped: a material prim; the colliders are rebound to the class material",
     "not stepped: a material prim; the colliders are rebound to the class material"),
    (r"physxRigidBody:maxDepenetrationVelocity",
     f"in effect on PhysX (REALM sets none for twin objects; {_REALM_BODIES}); Newton: not read (its depth cap, "
     "realm/config/engine.py DEPTH_CAP)", "in effect on PhysX; Newton: not read"),
    (r"physxRigidBody:solver(Position|Velocity)IterationCount",
     "in effect on PhysX (per body; REALM sets none for twin objects, the robot runs 16 / 1); Newton: not read",
     "in effect on PhysX; Newton: not read"),
    (r"physxRigidBody:.*", "in effect on PhysX (REALM sets none); Newton: not read", "in effect on PhysX; Newton: not read"),
    (r"physxCollision:(contactOffset|restOffset)",
     f"in effect on PhysX (REALM sets none for twin objects; {_REALM_BODIES}); Newton: VERIFY-IN-CONTAINER "
     "(importer margin)", "in effect on PhysX; Newton: VERIFY-IN-CONTAINER"),
    (r"physxCollision:.*", "in effect on PhysX; Newton: not read", "in effect on PhysX; Newton: not read"),
    (r"physx(ConvexHull|ConvexDecomposition|SDFMesh|TriangleMesh|SphereFill)Collision:.*",
     "PhysX cooking of the approximation it belongs to (in effect while that approximation stands)",
     "PhysX cooking of the approximation it belongs to"),
    (r"newton:.*", "Newton only (in effect on Newton)", "Newton only"),
    (r"physics:collisionEnabled", "in effect", "in effect"),
    (r"physics:gravity(Direction|Magnitude)",
     "a physics scene inside the source: the wrapper deactivates it (realm/sim/wrapper_usd.py _prepare_source)",
     "a physics scene inside the asset (the stage's own scene is the one stepped)"),
    (r"physics:(startsAsleep|velocity|angularVelocity)", "in effect where its rigid body is (the wrapper strips the "
     "source's RigidBodyAPI: the wrapper root is the body)", "in effect"),
    (r"physics:(rigidBodyEnabled|kinematicEnabled)",
     "in effect (fixed scenery: kinematic set by realm/sim/objects.py _rigid_body_props)", "in effect"),
    (r"physxArticulation:.*|physxJoint:.*|physics:((lower|upper)Limit|axis|(localPos|localRot)[01]|break(Force|Torque)|"
     r"excludeFromArticulation|jointEnabled)|drive:.*|state:.*",
     "a joint of the source (a non-articulated wrapper deactivates its joints)",
     "in effect unless the task joint's actuator sets it (stiffness, damping, effort; R2.1's declared side)"),
)
#: Attributes listed in the summary table (the R2.7 depenetration-cap item and its neighbours).
SUMMARY = ("physxRigidBody:maxDepenetrationVelocity", "physxRigidBody:solverPositionIterationCount",
           "physxRigidBody:solverVelocityIterationCount", "physxCollision:contactOffset", "physxCollision:restOffset",
           "physxRigidBody:enableCCD", "physxRigidBody:enableSpeculativeCCD", "physxRigidBody:sleepThreshold",
           "physxRigidBody:stabilizationThreshold", "physxRigidBody:linearDamping", "physxRigidBody:angularDamping",
           "physxRigidBody:maxLinearVelocity", "physxRigidBody:maxAngularVelocity")


#: Any attribute authored only on physics material prims: REALM binds its own material on every collider.
MATERIAL_RULE = ("not stepped: on a physics material prim; every collider is bound to the class material "
                 "(realm/sim/materials.py)")


#: The marker below which a generated page keeps its hand-written notes on regeneration.
NOTES_MARKER = "<!-- notes: kept on regeneration -->"


def keep_notes(path: Path, text: str) -> str:
    "``text`` with the notes section (from :data:`NOTES_MARKER` on) of the page already at ``path``, if any."
    old = Path(path).read_text() if Path(path).exists() else ""
    notes = old[old.index(NOTES_MARKER):] if NOTES_MARKER in old else NOTES_MARKER + "\n"
    return text.rstrip("\n") + "\n\n" + notes


def rule_of(attribute: str, articulated: bool) -> str:
    "The rule that decides ``attribute`` on a spawned object (:data:`RULES`)."
    for pattern, movable, art in RULES:
        if re.fullmatch(pattern, attribute):
            return art if articulated else movable
    return "listed, no rule"


def stripped(attribute: str, applied: list, wrapper: bool, articulated: bool) -> bool:
    """Whether the wrapper builder removes the schema ``attribute`` belongs to (non-articulated wrapper only), or
    the prim never applied it (an attribute without its API is not read)."""
    for prefix, schemas in SCHEMA_OF:
        if attribute.startswith(prefix):
            live = [x for x in schemas if any(a == x or a.startswith(x + ":") for a in applied)]
            if wrapper and not articulated:
                live = [x for x in live if x not in WRAPPER_STRIP]
            return not live
    return False


def _value(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (int, bool, str)) or v is None:
        return v
    try:
        return [_value(x) for x in v]
    except TypeError:
        return str(v)


def applied_schemas(prim) -> list:
    """API schemas applied on ``prim``: the registered ones and the composed ``apiSchemas`` list op (usd-core does
    not register the PhysX schemas, so ``GetAppliedSchemas`` drops ``PhysxRigidBodyAPI`` and its kin)."""
    names = list(prim.GetAppliedSchemas())
    op = prim.GetMetadata("apiSchemas")
    if op is not None:
        names += [str(x) for x in op.ApplyOperations([])]
    return list(dict.fromkeys(names))


def authored(path: str, variants: dict | None, wrapper: bool, articulated: bool) -> dict:
    """{attribute: {"values": {repr: count}, "prims": n, "not_read": n}} of the physics attributes authored in the
    USD at ``path`` with ``variants`` selected (in memory), relationships named ``material:binding*`` included."""
    from pxr import Usd

    stage = Usd.Stage.Open(path)
    if variants:
        for prim in stage.Traverse():
            sets = prim.GetVariantSets()
            for name, choice in variants.items():
                if sets.HasVariantSet(name):
                    sets.GetVariantSet(name).SetVariantSelection(choice)
    out: dict = defaultdict(lambda: dict(values=defaultdict(int), prims=0, not_read=0, on_material=0))
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsActive():
            continue
        applied = applied_schemas(prim)
        material = "PhysicsMaterialAPI" in applied
        items = [(a.GetName(), a.Get()) for a in prim.GetAttributes() if a.HasAuthoredValue()]
        items += [(r.GetName(), [str(t) for t in r.GetTargets()]) for r in prim.GetRelationships()
                  if r.GetName().startswith("material:binding") and r.GetTargets()]
        for name, value in items:
            if not name.startswith(NAMESPACES):
                continue
            row = out[name]
            row["prims"] += 1
            row["on_material"] += material
            if stripped(name, applied, wrapper, articulated):
                row["not_read"] += 1
            key = json.dumps(_value(value)) if not name.startswith("material:binding") else "(binding)"
            row["values"][key] += 1
    return {k: dict(values=dict(v["values"]), prims=v["prims"], not_read=v["not_read"], on_material=v["on_material"])
            for k, v in sorted(out.items())}


def spawn_sources(spec, preset: str, root: Path) -> tuple:
    """(file the engine reads for ``spec`` on ``preset``, variants, how; ``wrapper``): see the module docstring."""
    from realm.assets.catalog import Catalog, expand_path
    from realm.assets.registry import registry
    from realm.assets.shipped import WRAPPER, package_usd
    from realm.assets.wrappers import key_of, source_usd
    from realm.environments.masses import mass_key
    from realm.sim.spawn_rules import SIMREADY_VARIANTS
    from tooling.physics.value_census import _registry_candidates, shipped_packages

    family_variants = SIMREADY_VARIANTS[preset]
    if spec.kind == "simready":
        return Catalog.load().resolve_usd(spec.asset), family_variants, "SimReady package", False
    path = spec.usd_path or ""
    if WRAPPER.search(path):
        key = key_of(path, registry())
        row = registry().get(key, {})
        if preset == "physx":
            candidates = _registry_candidates()
            pkg = candidates.get(mass_key(spec))
            if pkg in shipped_packages():
                usd, _ = package_usd(pkg)
                if usd is not None:
                    return str(usd), family_variants, f"shipped package {pkg} (realm/assets/shipped.py)", False
        if row.get("procedural"):
            return None, None, f"registry row {key}: procedural (REALM authors it)", True
        src = source_usd(row.get("source", ""), root) if row.get("source") else None
        if src is None:
            return None, None, f"registry row {key}: source not under {root}", True
        return str(src), family_variants, f"registry wrapper {key}, read as its source", True
    return expand_path(path), family_variants, "file", False


def census(seed: int, root: Path, tasks=None) -> dict:
    "Every Default-plan object of the twins on both presets: its file and authored attributes with their rules."
    from realm.environments.spec import ScenePlan
    from tooling.common import TWIN_TASKS
    from tooling.physics.twin_matrix import plan_cell

    rows, cache = [], {}
    for task in tasks or TWIN_TASKS:
        plan = ScenePlan.from_dict(plan_cell("DROID", task, "Default", seed)["plan"])
        for spec in plan.env_specs[0].objects:
            for preset in ("physx", "newton"):
                base = dict(task=task, object=spec.name, role=spec.role, kind=spec.kind, preset=preset,
                            fixed=bool(spec.fixed_base), articulated=bool(spec.is_articulated))
                if spec.kind == "primitive":
                    rows.append(dict(base, file=None, how="primitive (REALM authors every physics attribute)",
                                     attributes={}))
                    continue
                path, variants, how, wrapper = spawn_sources(spec, preset, root)
                key = (path, json.dumps(variants, sort_keys=True), wrapper, base["articulated"])
                if path is not None and key not in cache:
                    try:
                        cache[key] = authored(path, variants, wrapper, base["articulated"])
                    except Exception as exc:  # noqa: BLE001 - recorded per object, never silently dropped
                        cache[key] = {"error": f"{type(exc).__name__}: {exc}"}
                attrs = cache.get(key, {}) if path else {}
                for name, a in attrs.items():
                    if isinstance(a, dict):
                        a["rule"] = MATERIAL_RULE if a.get("on_material") == a.get("prims") and \
                            not name.startswith("material:binding") else rule_of(name, base["articulated"])
                rows.append(dict(base, file=_short(path, root), how=how, wrapper=wrapper, attributes=attrs))
    return dict(seed=seed, root=str(root), rows=rows)


def _short(path, root: Path):
    if path is None:
        return None
    s = str(path)
    for prefix, token in ((str(PROJECT_ROOT), "${REALM_REPO}"), (str(root.parent), "${REALM_ASSET_ROOT}")):
        if s.startswith(prefix):
            return token + s[len(prefix):]
    return s


def _vals(values: dict, limit: int = 4) -> str:
    items = sorted(values.items(), key=lambda kv: -kv[1])
    text = ", ".join(f"{k} x{n}" for k, n in items[:limit])
    return text + (f", ... ({len(items)} values)" if len(items) > limit else "")


def page(result: dict, command: str) -> str:
    """The R2.7 input page: the summary of the depenetration / iteration / offset attributes per object and preset,
    then per object every authored physics attribute with its rule."""
    rows = result["rows"]
    out = ["# R2.7 input: authored physics attributes of the twin objects", "",
           "Generated by `tooling/physics/authored_attributes.py`; the notes at the end are kept on regeneration.", "",
           "```sh", command, "```", "",
           f"Objects of the ten DROID twins' Default plans at seed {result['seed']} (B-HOBJ spawns the same ones; "
           "V-SC / VSB-NOBJ / SB-NOUN draw others, not listed), per preset: the file the engine reads and every "
           "authored attribute in a physics namespace, `prims` = prims authoring it, `not read` = prims where its "
           "schema is not applied or the wrapper strips it (an attribute without its applied API: whether PhysX's "
           "parser reads it anyway is VERIFY-IN-CONTAINER; R2.1's dump shows the value in effect). Read only (pxr, "
           "variants selected in memory).", "",
           "## Summary: depenetration, solver iterations, offsets, CCD, sleep, damping", "",
           "Movable objects (not fixed, not articulated) and the articulated mains; `-`: not authored (the engine's "
       "default: PhysX maxDepenetrationVelocity unbounded (PX_MAX_F32, VERIFY-IN-CONTAINER), solver iterations "
           "the larger of a contact pair's bodies, contact offset from the shape's size, rest offset 0).", "",
           "| task | object | role | preset | read from | " + " | ".join(a.split(":")[1] for a in SUMMARY) + " |",
           "|---|---|---|---|---|" + "---|" * len(SUMMARY)]
    for r in rows:
        if r["fixed"] and not r["articulated"]:
            continue
        attrs = r["attributes"] if isinstance(r["attributes"], dict) else {}
        cells = []
        for a in SUMMARY:
            x = attrs.get(a)
            if not x:
                cells.append("-")
                continue
            note = f" ({x['not_read']} / {x['prims']} not read)" if x["not_read"] else ""
            cells.append(_vals(x["values"], 2) + note)
        out.append(f"| {r['task']} | {r['object']} | {r['role']} | {r['preset']} | {r['how']} | " + " | ".join(cells) + " |")
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["fixed"] and not r["articulated"]:
            continue
        for a in SUMMARY:
            x = (r["attributes"] or {}).get(a) if isinstance(r["attributes"], dict) else None
            state = "absent" if not x else ("not read" if x["not_read"] == x["prims"] else "authored")
            counts[(a, r["preset"])][state] += 1
    out += ["", "Count of movable / articulated object rows per attribute and preset (authored and read / authored "
                "but not read / absent):", "", "| attribute | preset | authored | not read | absent |",
            "|---|---|---|---|---|"]
    for (a, preset), c in sorted(counts.items()):
        out.append(f"| {a} | {preset} | {c['authored']} | {c['not read']} | {c['absent']} |")
    out += ["", "## Per file", "",
            "Each file once per preset, with the objects that spawn from it. The table lists the attributes in effect "
            "or kept; the ones REALM overrides or never steps (mass, materials and their bindings) are named in one "
            "line under it.", ""]
    files = {}
    for r in rows:
        key = (r["file"], r["preset"], r["articulated"], r["how"])
        files.setdefault(key, []).append(r)
    for (path, preset, articulated, how), group in files.items():
        users = ", ".join(sorted({f"{r['task']} / {r['object']} ({r['role']}{', fixed' if r['fixed'] else ''})"
                                  for r in group}))
        out += [f"### {preset}: {how}" + (" (articulated)" if articulated else ""), "",
                (f"`{path}`. " if path else "") + f"Spawned for: {users}.", ""]
        attrs = group[0]["attributes"]
        if isinstance(attrs, dict) and "error" in attrs:
            out += [f"Error: {attrs['error']}", ""]
            continue
        if not attrs:
            out += ["No authored physics attribute.", ""]
            continue
        kept = {n: a for n, a in attrs.items() if not a["rule"].startswith(("overridden", "not stepped"))}
        gone = sorted(n for n in attrs if n not in kept)
        if kept:
            out += ["| attribute | values (x prims) | prims | not read | REALM's rule |", "|---|---|---|---|---|"]
            for name, a in kept.items():
                out.append(f"| `{name}` | {_vals(a['values'], 3)} | {a['prims']} | {a['not_read']} | {a['rule']} |")
            out.append("")
        if gone:
            out += ["Overridden or not stepped: " + ", ".join(f"`{n}`" for n in gone) + ".", ""]
    return "\n".join(out) + "\n"


def main(argv=None):
    from realm.config.shared import DEFAULT_SEED

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True, help="JSON of every object row")
    p.add_argument("--page", type=Path)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--tasks", help="comma list (default: the ten twins)")
    args = p.parse_args(argv)
    from realm.assets.catalog import asset_root

    root = Path(asset_root()) / "bimanual"
    result = census(args.seed, root, args.tasks.split(",") if args.tasks else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    if args.page:
        command = (f"REALM_ASSET_ROOT=<asset root> uv run --locked --with usd-core==26.11 python -m "
                   f"tooling.physics.authored_attributes --out {args.out} --page {args.page} --seed {args.seed}")
        args.page.write_text(keep_notes(args.page, page(result, command)))
    print(f"{len(result['rows'])} object rows; asset root {os.environ.get('REALM_ASSET_ROOT', '(default)')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
