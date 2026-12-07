"""Collider and mass snapshot of the DROID twin objects: the spawn rules' decisions per asset and engine.

The safety net for restructuring ``realm/sim/colliders.py`` and the mass rule. Two halves:

* host (no pxr): ``realm/config/objects/plan_masses.yaml`` stores, per asset, the facts the mass rule weighs
  and the rule's decision at scale 1 (``decision``). The deciding half (``mass_rule.decide_body``, through
  ``tooling/placement/plan_masses.review``) is re-run on the stored facts of every asset and must reproduce
  every stored decision; ``realm.environments.masses.plan_mass`` is pinned for every twin object as the
  planner calls it (its own hint, its per-axis spawn scale) against ``tests/golden/collider_snapshot.json``.
* pxr + assets: every twin object (the registry stand-in each twin task config names, the SimReady package
  PhysX spawns in its place, the repo assets and the catalogue packages the configs name) is run through
  ``tooling/physics/collider_audit.audit_asset`` -- ``choose_collider`` for every mesh collider as a movable
  prop and as static scenery, on both engines, the approximation it ends with, the collider / body / gprim
  counts, the mass fixes and the mass rule -- and ``plan_masses.measure`` (``body_mass_facts``); both against
  the snapshot (and ``measure`` against plan_masses.yaml). Skips without ``usd-core`` (as the other pxr
  tests) or without the asset root.

    uv run python -m pytest -q tests/test_collider_snapshot.py                       # host half
    REALM_ASSET_ROOT=$REALM_DATA_PATH/realm_assets uv run --with usd-core --with scipy \\
        python -m pytest -q tests/test_collider_snapshot.py                          # both halves
    REALM_ASSET_ROOT=... uv run --with usd-core --with scipy python tests/test_collider_snapshot.py --update

``--update`` rewrites the snapshot and prints which assets / fields changed. CoACD piece counts are not
covered (they need the ``coacd`` wheel and minutes per asset: ``collider_audit.py --coacd``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "tooling" / "placement", PROJECT_ROOT / "tooling" / "physics"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SNAPSHOT = PROJECT_ROOT / "tests" / "golden" / "collider_snapshot.json"
#: Float fields of the audit row kept (rounded) in the snapshot; the decisions are the point, these show why.
DIGITS = 4


def _round(value, digits=DIGITS):
    if isinstance(value, float):
        # nan / inf as text: JSON has no such numbers and nan != nan would fail every comparison.
        return float(f"{value:.{digits}g}") if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


def twin_objects() -> list:
    """[(task, ObjectSpec)] of every object of every active twin task's Default plan (seed 0, run 0, DROID):
    the configs' objects at their planned spawn scale, plus the twin scene furniture."""
    import numpy as np

    from realm.environments.planner import build_plan
    from tooling.gallery.cells import tasks

    out = []
    for task in tasks()[0]:
        plan = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", "Default", 1, np.random.default_rng(0),
                          seed=0, run_ids=[0])
        out += [(task, obj) for obj in plan.env_specs[0].objects]
    return out


# ------------------------------------------------------------------------------------------------
# host half
# ------------------------------------------------------------------------------------------------
def plan_masses() -> dict:
    from realm.environments.masses import MASSES_PATH

    return yaml.safe_load(MASSES_PATH.read_text())


def test_stored_mass_decisions_follow_the_rule():
    """Every ``decision`` block of plan_masses.yaml is what the rule decides on the stored facts today."""
    from plan_masses import review

    data = plan_masses()
    wrong = []
    for key, entry in sorted(data["masses"].items()):
        decided = review(entry["bodies"], entry["decision"]["hint"])
        if decided != entry["decision"]:
            wrong.append(key)
    assert not wrong, f"{len(wrong)} plan_masses.yaml decisions differ from the rule: {wrong[:20]}"


def plan_mass_rows() -> dict:
    """{task/object name: kg or None} -- ``realm.environments.masses.plan_mass`` for every object of every twin
    Default plan, as the light-body plan rule calls it (the object's hint, its per-axis spawn scale)."""
    from realm.environments.masses import plan_mass

    out = {}
    for task, obj in twin_objects():
        kg = plan_mass(obj)
        out[f"{task}/{obj.name}"] = None if kg is None else _round(float(kg), 6)
    return out


def test_twin_plan_masses_match_snapshot():
    snapshot = json.loads(SNAPSHOT.read_text())
    assert plan_mass_rows() == snapshot["plan_masses"]


# ------------------------------------------------------------------------------------------------
# pxr half
# ------------------------------------------------------------------------------------------------
def _registry(root: Path) -> dict:
    "``{logical path: (row key, row)}`` of the object list's built rows."
    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built, logical_path

    return {logical_path(k): (k, v) for k, v in registry().items() if is_built(v)}


def audit_items() -> list:
    """[(source, key, usd, scale, extra)] in ``collider_audit.audit_asset``'s form: every USD object of every twin
    Default plan at its planned spawn scale (``registry``: shared-engine stand-ins, Newton spawns these;
    ``twins``: scene furniture; ``repo``: repo assets; ``catalogue``: SimReady packages the plans name) and,
    once each at scale 1 as the audit takes catalogue packages, the SimReady package PhysX spawns in place of
    each stand-in (``catalogue``, realm.assets.shipped). ``extra["mass_key"]``: its plan_masses.yaml key."""
    from realm.assets.catalog import Catalog, expand_path
    from realm.assets.shipped import _asset_root, package_usd

    root = _asset_root()
    registry = _registry(root)
    catalog = Catalog.load()
    items = {}
    for task, obj in twin_objects():
        scale = tuple(round(float(v), 6) for v in obj.scale)
        key = f"{task}/{obj.name}"
        if obj.kind == "simready":
            items[("catalogue", key)] = ("catalogue", key, catalog.resolve_usd(obj.asset), scale,
                                         dict(mass_key=obj.asset, role=obj.role))
            continue
        if obj.kind != "usd":
            continue
        usd = expand_path(obj.usd_path)
        rel = usd.split("/bimanual/", 1)[1] if "/bimanual/" in usd else None
        if rel in registry:
            reg_key, r = registry[rel]
            from realm.sim.wrapper_usd import wrapper_file

            items[("registry", key)] = ("registry", key, wrapper_file(reg_key, r, obj.native_extent,
                                                                       root=Path(root) / "bimanual"), scale,
                                        dict(mass_key=f"registry/{reg_key}", articulated=bool(r.get("articulated")),
                                             role=obj.role))
            pkg = r.get("package")
            shipped, _ = package_usd(pkg) if pkg else (None, None)
            if shipped is not None:
                # PhysX spawns this package for the stand-in: main (grasped) when any stand-in of it is main.
                role = "main" if obj.role == "main" or items.get(("catalogue", pkg), (None,) * 4 + ({},))[4].get("role") == "main" \
                    else obj.role
                items[("catalogue", pkg)] = ("catalogue", pkg, str(shipped), (1.0, 1.0, 1.0), dict(mass_key=pkg, role=role))
        elif "/twins/" in usd:
            items[("twins", key)] = ("twins", key, usd, scale, dict(role=obj.role))
        else:
            items[("repo", key)] = ("repo", key, usd, scale, dict(role=obj.role))
    return [items[k] for k in sorted(items)]


#: Per-collider fields of an audit row that are decisions (kept exactly).
COLLIDER_FIELDS = ("path", "approximation", "movable", "newton_sdf_api", "new", "rung", "scenery_new",
                   "scenery_rung", "collider", "maxConvexHulls", "hullVertexLimit", "maxHullVertices")
#: Per-collider measurements kept rounded: the inputs of choose_collider.
METRIC_FIELDS = ("concavity_depth", "sphere_overfill", "box_overfill", "thickness", "vertices")
ROW_FIELDS = ("verdict", "grasped", "bodies", "gprims", "approximations", "rules", "rungs", "colliders_after",
              "scenery_rules", "flags", "mass_fixes", "mass_rule", "articulated", "error")


def snapshot_row(row: dict) -> dict:
    out = {k: row.get(k) for k in ROW_FIELDS if k in row}
    out["colliders"] = [dict({k: c[k] for k in COLLIDER_FIELDS if k in c},
                             metrics=_round({k: c[k] for k in METRIC_FIELDS if k in c}, 3))
                        for c in row.get("colliders") or []]
    out["mass_rule"] = _round(out.get("mass_rule"))
    return out


def grasped_decisions(item) -> list:
    """[(collider path, approximation, new or None, rule)] of ``choose_collider`` on PhysX for the main object
    (``grasped``: the thin-feature rule), which the audit does not run."""
    from collider_audit import _one_body, _stage

    from realm.sim import colliders as C

    source, _, usd, scale, _ = item
    stage, prim = _stage(usd, scale, "physx")
    if source == "catalogue":
        _one_body(prim)
    return [[str(path)[len("/World/obj"):], approximation, new, rule]
            for path, approximation, new, rule, _ in C.plan_colliders(prim, engine="physx", movable=True, grasped=True)]


def _audit_one(item) -> dict:
    from collider_audit import audit_asset

    out = {}
    for row in audit_asset(item):
        snap = snapshot_row(row)
        if row["engine"] == "physx" and item[4].get("role") == "main" and row.get("verdict") not in ("error", "missing"):
            snap["grasped"] = grasped_decisions(item)
        out[f"{row['source']}/{row['asset']}/{row['engine']}"] = snap
    return out


def audit_rows(items, jobs=None) -> dict:
    "{source/key/engine: snapshot row} for ``items``, on a process pool (``REALM_SNAPSHOT_JOBS``)."
    jobs = jobs or int(os.environ.get("REALM_SNAPSHOT_JOBS") or max(1, min(32, os.cpu_count() or 1)))
    out = {}
    if jobs <= 1:
        for item in items:
            out.update(_audit_one(item))
        return out
    # spawn, not fork: pxr and BLAS threads in the parent. Workers re-import this module by name.
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for rows in pool.map(_audit_one, items, chunksize=1):
            out.update(rows)
    return dict(sorted(out.items()))


def _require_assets():
    pytest.importorskip("pxr.Usd")
    pytest.importorskip("scipy")
    from realm.assets.catalog import asset_root

    sources = Path(asset_root()) / "bimanual/assets/third_party"
    if not sources.is_dir():
        pytest.skip(f"no asset root with the registry sources at {sources} (set REALM_ASSET_ROOT)")


def diff_rows(old: dict, new: dict) -> list:
    lines = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        if a is None or b is None:
            lines.append(f"  {'+' if a is None else '-'} {key}")
            continue
        fields = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        lines.append(f"  ~ {key}: {', '.join(fields)}")
        for field in fields:
            if field == "colliders":
                for i, (ca, cb) in enumerate(zip(a.get(field) or [], b.get(field) or [])):
                    if ca != cb:
                        lines.append(f"      collider {ca.get('path')}: {ca} -> {cb}")
                if len(a.get(field) or []) != len(b.get(field) or []):
                    lines.append(f"      colliders {len(a.get(field) or [])} -> {len(b.get(field) or [])}")
            else:
                lines.append(f"      {field}: {a.get(field)!r} -> {b.get(field)!r}")
    return lines


def test_twin_collider_decisions_match_snapshot():
    _require_assets()
    snapshot = json.loads(SNAPSHOT.read_text())
    items = audit_items()
    assert sorted(f"{s}/{k}" for s, k, *_ in items) == snapshot["audit_assets"]
    lines = diff_rows(snapshot["audit"], audit_rows(items))
    assert not lines, "collider audit differs from tests/golden/collider_snapshot.json:\n" + "\n".join(lines[:100])


def measured_masses(items) -> dict:
    from plan_masses import measure

    return {extra["mass_key"]: measure(Path(usd)) for _, _, usd, _, extra in items if "mass_key" in extra}


def test_twin_mass_facts_match_plan_masses():
    """``body_mass_facts`` measured today on every twin asset is what plan_masses.yaml stores for it."""
    _require_assets()
    stored = plan_masses()["masses"]
    measured = measured_masses(audit_items())
    missing = sorted(k for k in measured if k not in stored)
    wrong = sorted(k for k, bodies in measured.items() if k in stored and stored[k]["bodies"] != bodies)
    assert not wrong, f"plan_masses.yaml facts differ from the measurement: {wrong}"
    snapshot = json.loads(SNAPSHOT.read_text())
    assert missing == snapshot["not_in_plan_masses"]


# ------------------------------------------------------------------------------------------------
# regeneration
# ------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update", action="store_true", help="rewrite the snapshot (default: print the diff)")
    args = parser.parse_args()

    old = json.loads(SNAPSHOT.read_text()) if SNAPSHOT.exists() else {}
    items = audit_items()
    rows = audit_rows(items)
    stored = plan_masses()["masses"]
    new = dict(
        note="Generated by tests/test_collider_snapshot.py --update (collider_audit.audit_asset per twin asset and "
             "engine; realm.environments.masses for every twin config object). Review the printed diff.",
        plan_masses=plan_mass_rows(),
        audit_assets=sorted(f"{s}/{k}" for s, k, *_ in items),
        not_in_plan_masses=sorted({e["mass_key"] for *_, e in items if "mass_key" in e} - set(stored)),
        audit=rows)
    lines = diff_rows(old.get("audit", {}), rows)
    for key in ("plan_masses", "audit_assets", "not_in_plan_masses"):
        if old.get(key) != new[key]:
            lines.append(f"  ~ {key} changed")
    print("\n".join(lines) if lines else "no change")
    if args.update:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
        print(f"wrote {SNAPSHOT.relative_to(PROJECT_ROOT)} ({len(rows)} audit rows)")
    elif lines:
        sys.exit(1)


if __name__ == "__main__":
    main()
