"""P8.1.4 delivery summary (host): every census dump against its cell's declared side, summarised per field and entity.

    uv run python -m tooling.physics.delivery_summary <out root>   # reads <out root>/dumps/*__reset2.json (+ __built)
    uv run python -m tooling.physics.delivery_summary <out root> --reference tests/golden/r15_delivery_declared.json

The dumps are ``tooling/physics/delivery_census.py``'s (GPU). Run it on the commit the dumps were taken on: the
declared side is read from this checkout, or with ``--reference`` from a committed reference (R2.1:
``tests/golden/r15_delivery_declared.json``, written by ``delivery_compare reference``). Per dump, :func:`tooling.physics.delivery_compare.compare` gives the rows;
this summary counts them per (robot, preset, status, field, entity kind) with examples, after setting aside what
is not a delivery defect (:func:`triage`):

- an authored value REALM overrides on purpose (it declares that field for that record; object masses and inertia
  come from the mass rule): ``authored_overridden_by_declaration``;
- an authored mass or inertia on a prim that is not a body: ``authored_on_non_body_prim``;
- an authored diagonal inertia whose engine inertia has the same eigenvalues in a rotated frame (the principal
  axes are delivered): ``authored_inertia_same_eigenvalues_rotated_frame``.

Also printed: whether env 0 of every census plan equals ``twin_matrix.plan_cell``, the census errors, object
``mass_total`` mismatches, B-HOBJ built -> reset2 mass ratios, PhysX tensor materials against the USD binding,
Newton's model mu against MuJoCo-Warp's ``geom_friction``, and the friction each engine steps with per entity.
Shapes that are no delivery row are set aside, counted per reason (:func:`set_aside_shapes`): a collision-disabled
shape (``collision_enabled`` false: PhysX's view lists ``physics:collisionEnabled false`` prims too, with their own
material, ``delivery_census.pair_view_slots``), a Newton shape without ``ShapeFlags.COLLIDE_SHAPES`` (= 2: visual
only or disabled), a PhysX slot the census could not pair with a prim (``pairing`` unverified), and, in a PhysX dump
taken before the census recorded ``pairing``, every slot of a body with more view slots than enabled prims (the
census then paired slot k with the k-th enabled prim in stage order, which is wrong when disabled shapes sit among
them: the drawer bodies' 0.0 / 0.5 rows).
PhysX joint friction without ``friction_source`` (dumps taken before the census recorded its getter, which could
read ``get_dof_friction_coefficients``: 0 on PhysX 5) is dropped, not compared.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re

import numpy as np

from tooling.physics.delivery_compare import compare, declared_cell, reference_declared

#: ``ShapeFlags.COLLIDE_SHAPES``: a Newton shape that takes part in contacts.
COLLIDE_SHAPES = 2


def _key(v):
    return None if v is None else round(float(v), 4)


#: Why a shape record is not a delivery row (:func:`set_aside_shapes`).
COLLISION_DISABLED = "collision_disabled_shape"
NOT_COLLIDING = "newton_shape_not_colliding"
PAIRING_UNVERIFIED = "physx_slot_pairing_unverified"
OLD_DUMP_PAIRING = "physx_slot_pairing_unverified_old_dump"


def _old_dump_unpaired_bodies(dump: dict) -> set:
    """PhysX bodies of a dump without ``pairing`` (the census before the rule) whose view had more slots than the
    enabled prims it paired (``<body>#shape<k>`` records): their slot-to-prim pairing is not known."""
    if (dump.get("cell") or {}).get("preset") != "physx":
        return set()
    per = collections.defaultdict(lambda: [0, 0])
    for s in dump.get("shapes") or []:
        if s.get("body") and not s.get("static") and "pairing" not in s:
            per[s["body"]][0] += 1
            per[s["body"]][1] += str(s.get("name", "")).startswith(f"{s['body']}#shape")
    return {b for b, (n, unnamed) in per.items() if unnamed and n > 1}


def set_aside_shapes(dump: dict):
    "(kept shape records, {(reason, entity kind): count}): the shapes that are no delivery row, counted per reason."
    old = _old_dump_unpaired_bodies(dump)
    kept, aside = [], collections.Counter()
    for s in dump.get("shapes") or []:
        kind = str(s.get("entity", "")).split(":")[0]
        if s.get("collision_enabled") is False:
            reason = COLLISION_DISABLED
        elif s.get("flags") is not None and not s["flags"] & COLLIDE_SHAPES:
            reason = NOT_COLLIDING
        elif "pairing" in s and s.get("collision_enabled") is None:
            reason = PAIRING_UNVERIFIED
        elif s.get("body") in old and "pairing" not in s and not s.get("static"):
            reason = OLD_DUMP_PAIRING
        else:
            kept.append(s)
            continue
        aside[(reason, kind)] += 1
    return kept, aside


def clean(dump: dict) -> dict:
    """The dump with the shapes that are no delivery row (:func:`set_aside_shapes`) and unattributed PhysX joint
    friction set aside (a copy)."""
    dump = dict(dump)
    dump["shapes"] = set_aside_shapes(dump)[0]
    if (dump.get("cell") or {}).get("preset") == "physx":
        dump["joints"] = [{k: v for k, v in j.items() if k != "friction"} if not j.get("friction_source") else j
                          for j in dump.get("joints") or []]
    return dump


def triage(rows: list, declared: list, dump: dict):
    """(kept rows, {(reason, field, entity kind): count}): authored rows that are no delivery defect set aside."""
    bodies = {b["name"]: b for b in dump.get("bodies") or []}
    kept, set_aside = [], collections.Counter()
    for r in rows:
        if r["status"].startswith("authored"):
            kind = r["entity"].split(":")[0]
            if any(d.value is not None and d.entity == r["entity"] and d.field == r["field"] and
                   (d.section == "entity" or re.fullmatch(d.name, str(r["name"]))) for d in declared) or \
                    (r["field"] in ("mass", "inertia_diag") and kind == "object"):
                set_aside[("authored_overridden_by_declaration", r["field"], kind)] += 1
                continue
            if r["status"] == "authored_not_reported" and r["field"] in ("mass", "inertia_diag"):
                set_aside[("authored_on_non_body_prim", r["field"], kind)] += 1
                continue
            if r["field"] == "inertia_diag" and r["status"] == "authored_not_in_effect":
                b = bodies.get(r["name"])
                if b and b.get("inertia_eig") and np.allclose(sorted(r["declared"]), sorted(b["inertia_eig"]),
                                                              rtol=2e-3, atol=1e-10):
                    set_aside[("authored_inertia_same_eigenvalues_rotated_frame", r["field"], kind)] += 1
                    continue
        kept.append(r)
    return kept, set_aside


def _plan_cell_plan(cell):
    from tooling.physics.twin_matrix import plan_cell

    return plan_cell(cell["robot"], cell["task"], cell["kind"], cell["seed"])["plan"]


def summarize(root, plan_of=_plan_cell_plan, reference=None) -> str:
    """The summary text for every ``<root>/dumps/*__reset2.json``; ``plan_of(cell)`` gives the cell's plan, or
    ``reference`` (a ``delivery_compare.reference`` dict) the cell's declared side."""
    dumps = sorted(Path(root).glob("dumps/*__reset2.json"))
    counts = collections.Counter()
    examples = collections.defaultdict(list)
    friction = collections.defaultdict(collections.Counter)
    mass_rows, hobj_rows, usd_vs_engine, plan_checks, errors = [], [], collections.Counter(), [], []
    for path in dumps:
        raw = json.loads(path.read_text())
        dump = clean(raw)
        built_path = Path(str(path).replace("__reset2", "__built"))
        built = json.loads(built_path.read_text()) if built_path.exists() else None
        cell = dump["cell"]
        tag = f"{cell['robot']}/{cell['task']}/{cell['kind']}/{cell['preset']}"
        plan_checks.append((tag, cell.get("env0_equals_plan_cell")))
        if dump.get("errors"):
            errors.append((tag, dump["errors"][:3]))
        declared = reference_declared(reference, cell) if reference else declared_cell(plan_of(cell), cell["preset"])
        kept, set_aside = triage(compare(declared, dump)["rows"], declared, dump)
        for (reason, kind), n in set_aside_shapes(raw)[1].items():
            counts[(cell["robot"], cell["preset"], reason, "shape", kind)] += n
        for (reason, field, kind), n in set_aside.items():
            counts[(cell["robot"], cell["preset"], reason, field, kind)] += n
        for r in kept:
            if r["status"] == "undeclared" and r["field"] in ("static_friction", "dynamic_friction", "restitution",
                                                               "collider"):
                continue     # summarised per entity below
            k = (cell["robot"], cell["preset"], r["status"], r["field"], r["entity"].split(":")[0])
            counts[k] += 1
            if len(examples[k]) < 4:
                examples[k].append(f"{tag} {r['entity']} {str(r['name'])[-50:]} declared={r['declared']} "
                                   f"engine={r['engine']} ratio={r['ratio']} where={r['where'][:90]}")
            if r["field"] == "mass_total":
                mass_rows.append((tag, r["status"], r["entity"], r["declared"], r["engine"], r["ratio"]))
        for s in dump["shapes"]:
            ent = s["entity"]
            sig = (_key(s.get("static_friction")), _key(s.get("dynamic_friction")), _key(s.get("restitution")),
                   s.get("friction_combine"), "static" if s.get("static") else "dynamic")
            friction[(cell["robot"], cell["preset"], cell["task"], ent)][sig] += 1
            if cell["preset"] == "physx" and not s.get("static") and s.get("usd_material_values"):
                u = s["usd_material_values"]
                same = all(abs((u.get(f) or 0) - (s.get(f) or 0)) < 1e-5
                           for f in ("static_friction", "dynamic_friction", "restitution") if u.get(f) is not None)
                usd_vs_engine[(ent.split(":")[0], same)] += 1
            if cell["preset"] == "newton" and s.get("solver_friction") is not None:
                if s.get("static_friction") is not None and abs(s["solver_friction"][0] - s["static_friction"]) > 1e-5:
                    usd_vs_engine[("newton model mu != mjwarp geom_friction", ent)] += 1
        if cell["kind"] == "B-HOBJ" and built is not None:
            b0 = {b["name"]: b for b in built["bodies"]}
            for b in dump["bodies"]:
                if b["entity"].startswith("object:") and b["name"] in b0 and b0[b["name"]]["mass"]:
                    hobj_rows.append((tag, b["entity"], b0[b["name"]]["mass"], b["mass"],
                                      b["mass"] / b0[b["name"]]["mass"]))
    out = [f"dumps: {len(dumps)}", "", "== plan env 0 equals twin_matrix.plan_cell =="]
    out += [f"  DIFFERS {tag}" for tag, ok in plan_checks if not ok]
    out += [f"  {sum(1 for _, ok in plan_checks if ok)}/{len(plan_checks)} equal", "", "== census errors =="]
    out += [f"  {tag} {e}" for tag, e in errors]
    out += ["", "== comparison rows (robot, preset, status, field, entity kind): count; examples =="]
    for k in sorted(counts):
        out.append(f"{k}: {counts[k]}")
        out += [f"      {e}" for e in examples[k]]
    out += ["", "== object mass_total rows off the tolerance (status, declared vs engine; PhysX within 0.2 %: explained) =="] + [f"   {r}" for r in mass_rows]
    out += ["", "== B-HOBJ built -> reset2 mass ratio per object body =="] + [f"   {r}" for r in hobj_rows]
    out += ["", "== PhysX dynamic shapes: tensor material equals the USD binding? (kind, equal): count =="]
    out += [f"   {k} {v}" for k, v in sorted(usd_vs_engine.items(), key=str)]
    out += ["", "== friction each engine steps with, per entity: (static, dynamic, restitution, combine, "
                "static|dynamic) x shapes =="]
    for k in sorted(friction):
        out.append(f"  {'/'.join(k)}: " + "; ".join(f"{sig} x{n}" for sig, n in friction[k].most_common()))
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the census output root (holds dumps/)")
    parser.add_argument("--reference", type=Path, help="a committed declared reference (delivery_compare reference)")
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text()) if args.reference else None
    print(summarize(args.root, reference=ref), end="")


if __name__ == "__main__":
    main()
