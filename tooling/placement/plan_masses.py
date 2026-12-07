"""Measure what REALM's mass rule weighs, for every plannable asset: realm/config/objects/plan_masses.yaml.

    uv run --with usd-core python tooling/placement/plan_masses.py            # rewrite the file
    uv run --with usd-core python tooling/placement/plan_masses.py --check    # compare, write nothing
    uv run --with usd-core python tooling/placement/plan_masses.py --show registry/kitchenware_spoon_b01

The planner needs masses (``realm.environments.legalize.pinch_pairs``: nothing planned on, or within toppling reach of, a body
under 1/50 of its mass), but plan time is host-only (no pxr). Both engines spawn every movable object with
REALM's one mass rule (``realm.assets.mass_rule``, applied at spawn by ``realm.sim.mass.apply_mass_rule``
from ``realm.sim.spawn_normalize.finish_spawn``). This tool runs the measuring half of that rule once, offline,
on every asset ``tooling/placement/top_profiles`` lists (the SimReady catalogue, the registry stand-ins and the
packages behind them) and on the repo assets of the catalogue's ``custom`` section (``realm_switch``; keyed by
name, ``realm.environments.masses.mass_key``): ``realm.sim.colliders.body_mass_facts`` on the asset's default prim at scale 1, the same
function the spawn step calls on the spawned prim. The planner then calls the deciding half
(``mass_rule.decide``) with the object's semantic hint and the product of its per-axis spawn scale
(``realm.environments.masses.plan_mass``), exactly as the spawn step does: plan and spawn masses agree by
construction (tests/test_mass_rule.py).

Per asset the file records the facts (``bodies``) and, for review, the rule's decision at scale 1 under the
asset's own category as the hint (``decision``): per body the material class, its density and where the class
came from (material binding, hint, authored density, default), the volume basis, the estimate, the authored
mass and whether it was kept. Provenance: the rule version, the asset root and each asset's path relative to
it. No asset file is written. Deterministic: same assets, same file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from realm.assets.mass_rule import MASS_RULE_VERSION, decide_body, normalise  # noqa: E402
from realm.config.shared import PLAUSIBLE_MASS_RATIO  # noqa: E402
from realm.environments.masses import MASSES_PATH  # noqa: E402

DIGITS = 7


def _round(value):
    if isinstance(value, float):
        return float(f"{value:.{DIGITS}g}")
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    return value


def measure(usd_path: Path) -> list:
    """Facts of every movable body of one asset at scale 1 (``colliders.body_mass_facts``), rounded."""
    from pxr import Usd, UsdGeom

    from realm.sim.colliders import body_mass_facts

    stage = Usd.Stage.Open(str(usd_path))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    if abs(mpu - 1.0) > 1e-9:
        raise RuntimeError(f"metersPerUnit {mpu}: the spawn step measures in stage units")
    root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    bodies = []
    for body, facts, _ in body_mass_facts(root):
        path = str(body.GetPath().MakeRelativePath(root.GetPath()))
        bodies.append(_round(dict(body=path, **facts)))
    return sorted(bodies, key=lambda b: b["body"])


def default_hints() -> dict:
    """{asset key: hint} for the review record: the catalogue noun and category of a package, the registry
    category of a stand-in (and of the package behind it)."""
    from realm.assets.catalog import Catalog
    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built, logical_path
    from tooling.placement.top_profiles import ASSET_ROOT, key_of_path

    out = {}
    for entry in Catalog.load():
        out[entry.package] = [h for h in (getattr(entry, "noun", None), entry.category) if h]
    for name, item in Catalog.load().custom.items():
        out[name] = [h for h in (item.get("label"), item.get("category")) if h]
    for name, item in registry().items():
        category = item["category"].replace("_", " ")
        key = key_of_path(str(ASSET_ROOT / "bimanual" / logical_path(name))) if is_built(item) else None
        for k in (key, item.get("package")):
            if k and k not in out:
                out[k] = [category]
    return out


def review(bodies: list, hints) -> dict:
    "The rule's decision at scale 1 under ``hints`` (the file's ``decision`` block)."
    rows, total = [], 0.0
    for body in bodies:
        d = decide_body(body, hints, 1.0)
        if d is None:
            rows.append(dict(body=body["body"], decision="not weighed (no volume)"))
            continue
        total += d["mass_kg"]
        rows.append(dict(body=body["body"], mass_kg=d["mass_kg"], decision=d["decision"],
                         authored_kg=d["authored_kg"], estimate_kg=d["estimate_kg"],
                         classes=[dict(material=g["group"] or None, **{"class": g["class"]}, density=g["density"],
                                       source=g["source"], basis=g["basis"], volume_m3=g["volume_m3"])
                                  for g in d["groups"]]))
    return _round(dict(hint=list(hints), mass_kg=total if total > 0 else None, bodies=rows))


def plan_assets() -> dict:
    """{key: (usd path, expected extent or None)}: top_profiles' assets plus the catalogue's custom repo assets."""
    from realm.assets.catalog import Catalog, expand_path
    from tooling.placement.top_profiles import assets

    out = assets()
    for name, item in Catalog.load().custom.items():
        out.setdefault(name, (Path(expand_path(item["path"])), item.get("extent")))
    return dict(sorted(out.items()))


def build(verbose=True) -> dict:
    from tooling.placement.top_profiles import ASSET_ROOT, LOGICAL

    hints = default_hints()
    out, skipped = {}, {}
    for key, (usd, _) in plan_assets().items():
        try:
            bodies = measure(usd)
        except Exception as exc:  # noqa: BLE001 - an asset that cannot be measured is listed, not fatal
            skipped[key] = f"{type(exc).__name__}: {exc}"[:200]
            if verbose:
                print(key, skipped[key], flush=True)
            continue
        hint = hints.get(key) or [normalise(key.split("__")[0])]
        try:
            source = str(LOGICAL.get(key, Path(usd)).relative_to(ASSET_ROOT))   # a stand-in by its logical path
        except ValueError:
            try:
                source = "${REALM_REPO}/" + str(Path(usd).resolve().relative_to(REPO))
            except ValueError:
                source = str(usd)
        out[key] = dict(source=source, bodies=bodies, decision=review(bodies, hint))
        if verbose:
            print(key, out[key]["decision"]["mass_kg"], [b.get("classes", [{}])[0].get("class") for b in out[key]["decision"]["bodies"]],
                  flush=True)
    return dict(rule_version=MASS_RULE_VERSION, plausible_mass_ratio=list(PLAUSIBLE_MASS_RATIO),
                asset_root="${REALM_ASSET_ROOT}", masses=out, skipped=skipped)


HEADER = """# Generated by tooling/placement/plan_masses.py -- rerun it rather than editing. REALM's one mass rule
# (realm/assets/mass_rule.py), measured on every plannable asset at scale 1 (asset frame, metres, kg):
#   bodies: per movable rigid body the facts the rule weighs (realm.sim.colliders.body_mass_facts, the same
#     function the spawn step calls on both engines): groups {material class its material bindings name, or
#     "" when they name none: closed_m3, closed_area_m2, open_area_m2, solid_m3}, hull_m3, authored_kg (the
#     asset's physics:mass, also where a wrapper deleted its MassAPI), authored_density, materials;
#   decision: for review only, the rule at scale 1 with the asset's own category as the semantic hint: per body
#     the material class, its density and its source, the volume basis, the estimate, the authored mass and
#     which one the body spawns with. At plan time realm.environments.masses.plan_mass decides with the
#     object's own hint (mass_rule.object_hint) and the product of its per-axis spawn scale.
# No asset file is edited; masses are authored at spawn on the in-memory stage.
"""


def dump(data: dict) -> str:
    return HEADER + yaml.safe_dump(data, sort_keys=True, width=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed file, write nothing")
    ap.add_argument("--show", help="print one asset's measurement (key) and exit")
    args = ap.parse_args()
    if args.show:
        usd, _ = plan_assets()[args.show]
        bodies = measure(usd)
        print(yaml.safe_dump(dict(bodies=bodies, decision=review(bodies, default_hints().get(args.show) or [])),
                             sort_keys=True, width=120))
        return
    text = dump(build())
    if args.check:
        same = MASSES_PATH.exists() and MASSES_PATH.read_text() == text
        print("plan_masses.yaml is current" if same else "plan_masses.yaml differs: rerun without --check")
        sys.exit(0 if same else 1)
    MASSES_PATH.write_text(text)
    print(f"wrote {MASSES_PATH}")


if __name__ == "__main__":
    main()
