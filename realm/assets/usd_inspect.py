"""Measure a SimReady package (or any USD) with OpenUSD: its catalogue entry, and an articulation's link frames.

    python -m realm.assets.usd_inspect <pkg_dir> [<pkg_dir> ...] [--category C] [--pinned] [--write [YAML]]

The one definition of a package's ``extent``: the world-aligned bound of the root prim over the ``default`` and
``render`` purposes, scale 1, metres (``metersPerUnit`` applied). The CLI needs OpenUSD (``pip install usd-core``).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from realm.assets.catalog import (
    DEFAULT_CATALOG_PATH,
    LICENSE,
    REALM_CATEGORIES,
    REPO_ID,
    SCHEMA_VERSION,
    Catalog,
    CatalogEntry,
    derive_tags,
)

ROOT_USDS_JSON = os.path.join(".metadata", "com.nvidia.simready.root_usds.json")

# SimReady package-name prefix -> REALM category. Longest matching prefix wins; a name no prefix
# matches needs an explicit --category. Keep every value in catalog.REALM_CATEGORIES.
CATEGORY_BY_PREFIX = {
    "desk": "desk",
    "furniture_table": "table",
    "furniture_workbench": "workbench",
    "furniture_counter": "counter",
    "dishware_mug": "mug",
    "dishware_bowl": "bowl",
    "kitchenware_bowl": "bowl",
    "kitchenware_cup": "cup",
    "dishware_cup": "cup",
    "dishware_plastic_cup": "cup",
    "consumable_cup_paper": "cup",
    "food_beverage_coffeeCup": "cup",
    "dishware_glass": "glass",
    "dishware_glass_wine": "wineglass",
    "dishware_glass_wineFlute": "wineglass",
    "food_beverage_bottledWater": "bottle_of_water",
    "food_beverage_bottledDrink": "bottle",
    "food_beverage_beerBottle": "bottle",
    "food_beverage_ginBottle": "bottle",
    "food_beverage_rumBottle": "bottle",
    "food_beverage_vodkaBottle": "bottle",
    "food_beverage_whiskyBottle": "bottle",
    "food_beverage_champagneBottle": "bottle",
    "food_beverage_tequilaBottle": "bottle",
    "container_bottle": "bottle",
    "container_vial": "bottle",
    "bottle_laboratory": "bottle",
    "food_bottle_mustard": "condiment",
    "food_condiment_ketchup": "condiment",
    "food_processed_ketchup": "condiment",
    "food_processed_condiment": "condiment",
    "food_beverage_can": "can",
    "food_processed_cannedFood": "can",
    "food_canned": "can",
    "food_can_": "can",
    "food_processed_jam": "jar",
    "box_": "box",
    "food_box_": "box",
    "food_processed_boxedFood": "box",
    "food_packaged_box": "box",
    "food_processed_boxedCereal": "cereal",
    "food_processed_boxed_cereal": "cereal",
    "food_produce_banana": "banana",
    "food_banana": "banana",
    "food_produce_apple": "apple",
    "food_produce_orange": "orange",
    "food_produce_lemon": "lemon",
    "food_produce_lime": "lime",
    "food_produce_tomato": "tomato",
    "food_produce_potato": "potato",
    "food_produce_sweetPotato": "potato",
    "food_produce_pear": "pear",
    "food_produce_peach": "peach",
    "food_produce_mango": "mango",
    "food_produce_avocado": "avocado",
    "food_produce_kiwi": "kiwi",
    "food_produce_tangerine": "tangerine",
    "food_produce_onion": "onion",
    "food_produce_garlic": "garlic",
    "food_produce_cucumber": "cucumber",
    "food_produce_freshCarrot": "carrot",
    "food_produce_carrot": "carrot",
    "food_produce_bellPepper": "bell_pepper",
    "food_produce_mushroom": "mushroom",
    "food_produce_eggplant": "eggplant",
    "food_produce_strawberry": "strawberry",
    "food_produce_grape": "grape",
    "dishware_plastic_spoon": "spoon",
    "instrument_spoon": "spoon",
    "kitchenware_fork": "fork",
    "dishware_plastic_fork": "fork",
    "handTool_knife": "knife",
    "dishware_plastic_bigPlate": "plate",
    "dishware_plastic_smallPlate": "plate",
    "dishware_plastic_tray": "tray",
    "book_": "book",
    "cleaning_sponge": "sponge",
    "cleaning_towel": "towel",
    "cleaning_cloth": "towel",
    "consumable_microfiber_towel": "towel",
    "kitchenware_kettle": "kettle",
    "kitchenware_jug": "jug",
    "dishware_utah_teapot": "teapot",
    "dishware_thermos": "thermos",
    "kitchenware_cuttingBoard": "cutting_board",
    "food_processed_chips": "bag_of_chips",
    "food_processed_chocolate": "chocolate",
    "food_processed_milk": "milk",
    "food_processed_yogurt": "yogurt",
    "food_beverage_boxedDrink": "juice_box",
    "food_packaged_bread": "bread",
    "food_prepared_bread": "bread",
    "food_prepared_baguette": "bread",
    "food_prepared_bagel": "bagel",
    "food_prepared_croissant": "croissant",
    "food_prepared_donut": "donut",
    "food_prepared_cupcake": "cupcake",
    "food_prepared_bar": "granola_bar",
    "food_prepared_waffle": "waffle",
    "food_egg": "egg",
    "food_dairy_cheese": "cheese",
    "decor_candle": "candle",
    "computer_keyboard": "keyboard",
    "computer_mouse": "mouse",
    "accessory_eyeglasses": "eyeglasses",
    "cleaning_soapDispenser": "soap_dispenser",
    "cleaning_dishSoap": "soap_dispenser",
    "cleaning_barSoap": "bar_soap",
    "cleaning_windowSpray": "spray_bottle",
    "consumable_spray": "spray_bottle",
    "consumable_lubricant_silicone_wd40": "spray_bottle",
    "cleaning_wipes": "wipes",
    "cleaning_brush": "brush",
    "consumable_paperTowel": "paper_towel",
    "consumable_sugarPacket": "sugar_packet",
    "consumable_lightBulb": "light_bulb",
    "consumable_threadlocker": "bottle",
    "appliance_toaster": "toaster",
    "device_inhaler": "inhaler",
    "bandage_medical": "bandage",
    "disinfectant": "disinfectant",
    "bin_waste": "bin",
    "handTool_hammer": "hammer",
    "handTool_pliers": "pliers",
    "handTool_wrench": "wrench",
    "handTool_screwdriver": "screwdriver",
    "handTool_ratchet": "ratchet",
    "handTool_socket": "socket",
    "handTool_hexKey": "hex_key",
}


# Packages whose `semantics:labels:wikidata_class` is wrong or unusable as a noun (a sentence, a Latin
# species name, a mislabel). The catalogue stores the corrected label; the raw one is in the USD.
LABEL_OVERRIDES = {
    "dishware_mug_a01": "mug",                       # authored "bowl"
    "instrument_spoon_a01": "spoon",                 # authored "medical device"
    "food_produce_lemon_a03": "lemon",               # authored "bread"
    "food_produce_lime_a01": "lime",                 # authored "lemon"
    "food_produce_lime_b01": "lime",                 # authored "lemon"
    "food_produce_kiwi_a01": "kiwi",                 # authored "Actinidia deliciosa"
    "food_produce_cucumber_a01": "cucumber",         # authored "Cucumis sativus"
    "food_can_tomatoSoup_a01": "can of tomato soup",  # authored a paper title
    "device_inhaler_a01": "inhaler",                 # authored "medical device"
    "food_processed_yogurt_a01": "yogurt",           # authored a paper title
    "handTool_ratchet_a01": "ratchet",               # authored "reservoir"
    "food_egg_chicken_a01": "egg",                   # authored "egg as food"
    "food_egg_chicken_b01": "egg",
    "food_processed_chips_a01": "bag of chips",      # authored "product packaging"
    "food_processed_chips_b01": "bag of chips",
    "food_processed_chips_c01": "bag of chips",
    "food_beverage_boxedDrink_a01": "juice box",     # authored "Tetra Pak"
    "food_beverage_boxedDrink_b01": "juice box",
}


def guess_category(package: str) -> Optional[str]:
    """REALM category for a SimReady package name (longest matching prefix), or None."""
    best = None
    for prefix, cat in CATEGORY_BY_PREFIX.items():
        if package.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, cat)
    return None if best is None else best[1]


def root_usd_of(pkg_dir: str) -> str:
    """Relative path of the package's authoritative root layer (``root_usds.json`` entries[0])."""
    meta = os.path.join(pkg_dir, ROOT_USDS_JSON)
    if os.path.exists(meta):
        with open(meta) as f:
            entries = json.load(f).get("entries") or []
        if entries:
            return entries[0]
    # Fallback for a bare USD directory: the single top-level sm_*.usd[a] under simready_usd/.
    usd_dir = os.path.join(pkg_dir, "simready_usd")
    cand = [f for f in os.listdir(usd_dir) if re.match(r"sm_.*\.usd[ac]?$", f)] if os.path.isdir(usd_dir) else []
    if len(cand) == 1:
        return os.path.join("simready_usd", cand[0])
    raise FileNotFoundError(f"{pkg_dir}: no root_usds.json and no unique simready_usd/sm_*.usd")


def _first(value):
    if value is None:
        return None
    try:
        seq = list(value)
    except TypeError:
        return str(value)
    if not seq:
        return None
    return str(seq[0])


def _float_or_none(value):
    return None if value is None else float(value)


def compute_bounds(stage, prim, purposes=("default", "render")):
    """(extent, aabb_centre) of ``prim`` in stage units * metersPerUnit, over the given purposes."""
    from pxr import Usd, UsdGeom

    tokens = {"default": UsdGeom.Tokens.default_, "render": UsdGeom.Tokens.render,
              "proxy": UsdGeom.Tokens.proxy, "guide": UsdGeom.Tokens.guide}
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [tokens[p] for p in purposes], useExtentsHint=False)
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return None, None
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    mn, mx = rng.GetMin(), rng.GetMax()
    extent = [round(float(mx[i] - mn[i]) * mpu, 4) for i in range(3)]
    centre = [round(float(mx[i] + mn[i]) * 0.5 * mpu, 4) for i in range(3)]
    return extent, centre


def inspect_stage(usd_path: str) -> dict:
    """Facts about any USD file: extent, origin_offset, semantics, bodies, mass, joints, up axis."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"cannot open {usd_path}")
    root = stage.GetDefaultPrim()
    if not root or not root.IsValid():
        raise RuntimeError(f"{usd_path}: no default prim")
    extent, centre = compute_bounds(stage, root)
    label = _first(root.GetAttribute("semantics:labels:wikidata_class").Get())
    qcode = _first(root.GetAttribute("semantics:labels:wikidata_qcode").Get())
    doc = root.GetAttribute("omni:simready:documentation").Get()
    bodies, mass, density, joints, art_roots = [], None, None, [], []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_roots.append(prim.GetPath().pathString)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(prim.GetPath().pathString)
        if prim.HasAPI(UsdPhysics.MassAPI):
            attr = UsdPhysics.MassAPI(prim).GetMassAttr()
            if attr and attr.HasAuthoredValue() and attr.Get():
                mass = (mass or 0.0) + float(attr.Get())
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            attr = UsdPhysics.MaterialAPI(prim).GetDensityAttr()
            if attr and attr.HasAuthoredValue() and attr.Get() and density is None:
                density = float(attr.Get())
        j = UsdPhysics.Joint(prim)
        if j:
            info = {"path": prim.GetPath().pathString, "type": prim.GetTypeName(),
                    "body0": [p.pathString for p in j.GetBody0Rel().GetTargets()],
                    "body1": [p.pathString for p in j.GetBody1Rel().GetTargets()]}
            for cls in (UsdPhysics.RevoluteJoint, UsdPhysics.PrismaticJoint):
                typed = cls(prim)
                if typed:
                    info["axis"] = str(typed.GetAxisAttr().Get())
                    info["lower"], info["upper"] = (_float_or_none(a.Get()) for a in
                                                    (typed.GetLowerLimitAttr(), typed.GetUpperLimitAttr()))
            # The authored PhysX joint speed cap (deg/s revolute, m/s prismatic), None when the asset has
            # none: PhysX then runs the joint without a cap. Newton enforces it by realm.sim.newton_velocity_limit.
            cap = prim.GetAttribute("physxJoint:maxJointVelocity")
            info["max_velocity"] = float(cap.Get()) if cap and cap.HasAuthoredValue() and cap.Get() is not None else None
            joints.append(info)
    return {
        "usd_path": usd_path,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0),
        "default_prim": root.GetPath().pathString,
        "extent": extent,
        "origin_offset": centre,
        "label": label,
        "qcode": qcode,
        "doc": None if doc is None else str(doc),
        "bodies": bodies,
        "mass_kg": None if mass is None else round(mass, 4),
        "density": density,
        "joints": joints,
        "articulation_roots": art_roots,
        "variants": {vs: root.GetVariantSets().GetVariantSet(vs).GetVariantSelection()
                     for vs in root.GetVariantSets().GetNames()},
    }


def inspect_package(pkg_dir: str, category: Optional[str] = None, pinned: bool = False) -> CatalogEntry:
    """The catalogue entry of a downloaded SimReady package directory (``<root>/simready/<pkg>``)."""
    pkg_dir = os.path.abspath(pkg_dir.rstrip("/"))
    package = os.path.basename(pkg_dir)
    root_usd = root_usd_of(pkg_dir)
    facts = inspect_stage(os.path.join(pkg_dir, root_usd))
    category = category or guess_category(package)
    if category is None:
        raise ValueError(f"{package}: no REALM category known for this package name; pass --category")
    if category not in REALM_CATEGORIES:
        raise ValueError(f"{package}: category {category!r} is not in REALM_CATEGORIES")
    bodies = max(1, len(facts["bodies"]))
    label = LABEL_OVERRIDES.get(package, facts["label"])
    return CatalogEntry(
        package=package, category=category, label=label, qcode=facts["qcode"],
        root_usd=root_usd.replace(os.sep, "/"), extent=facts["extent"], origin_offset=facts["origin_offset"],
        mass_kg=facts["mass_kg"], tags=derive_tags(category, facts["extent"], facts["mass_kg"], bodies, pinned),
        bodies=bodies, density=facts["density"], doc=facts["doc"],
    )


def merge_into_yaml(entries: list, yaml_path: str = DEFAULT_CATALOG_PATH, generated: Optional[str] = None) -> Catalog:
    """Insert/replace ``entries`` in the catalogue YAML (keeps the header and the ``custom`` section)."""
    if os.path.exists(yaml_path):
        cat = Catalog.load(yaml_path)
    else:
        cat = Catalog([], meta={"repo": REPO_ID, "license": LICENSE, "schema_version": SCHEMA_VERSION})
    merged = {e.package: e for e in cat.entries()}
    for e in entries:
        pinned = "pinned" in merged[e.package].tags if e.package in merged else False
        if pinned and "pinned" not in e.tags:
            e.tags.append("pinned")
        merged[e.package] = e
    meta = dict(cat.meta)
    if generated:
        meta["generated"] = generated
    out = Catalog(merged.values(), custom=cat.custom, meta=meta)
    out.dump(yaml_path)
    return out


# Link frames from USD joint definitions, without a simulator.
def _frame(pos, quat):
    "4x4 transform of a USD joint-local position and ``Gf.Quat``."
    transform = np.eye(4)
    transform[:3, 3] = pos
    transform[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    return transform


def _joint_frames(joint):
    "(body0-side frame, inverse of the body1-side frame) of a ``UsdPhysics.Joint``."
    return (_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
            np.linalg.inv(_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())))


def _joint_axis(prim):
    return np.eye(3)["XYZ".index(prim.GetAttribute("physics:axis").Get())]


def _motion(revolute: bool, axis, value):
    "4x4 joint motion: a rotation about ``axis`` (revolute) or a translation along it."
    motion = np.eye(4)
    if revolute:
        motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
    else:
        motion[:3, 3] = axis * value
    return motion


def link_poses(path, positions):
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    joints = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            children = joint.GetBody1Rel().GetTargets()
            if children and joint.GetBody0Rel().GetTargets():
                joints[str(children[0])] = joint

    cache = {}

    def pose(link):
        if link in cache:
            return cache[link]
        if link not in joints:
            return np.eye(4)
        joint = joints[link]
        prim = joint.GetPrim()
        motion = np.eye(4)
        if not prim.IsA(UsdPhysics.FixedJoint):
            motion = _motion(prim.IsA(UsdPhysics.RevoluteJoint), _joint_axis(prim),
                             positions.get(prim.GetName(), 0.0))
        before, after = _joint_frames(joint)
        cache[link] = pose(str(joint.GetBody0Rel().GetTargets()[0])) @ before @ motion @ after
        return cache[link]

    return {prim.GetName(): pose(str(prim.GetPath()))
            for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkg_dirs", nargs="+", help="downloaded package directories (<root>/simready/<pkg>)")
    ap.add_argument("--category", default=None, help="REALM category override (applies to every pkg_dir)")
    ap.add_argument("--pinned", action="store_true", help="tag the entries as pinned (used by a task config)")
    ap.add_argument("--write", nargs="?", const=DEFAULT_CATALOG_PATH, default=None, metavar="YAML",
                    help="merge the entries into the catalogue YAML (default: the repo catalogue)")
    ap.add_argument("--raw", action="store_true", help="print the raw stage facts instead of the entry")
    ap.add_argument("--skip-failures", action="store_true", help="omit packages whose USD fails to compose")
    args = ap.parse_args(argv)

    entries, failures = [], []
    for d in args.pkg_dirs:
        try:
            if args.raw:
                print(json.dumps(inspect_stage(os.path.join(d, root_usd_of(d))), indent=None))
                continue
            e = inspect_package(d, category=args.category, pinned=args.pinned)
        except Exception as exc:
            failures.append((d, repr(exc)))
            print(json.dumps({"package": os.path.basename(d.rstrip('/')), "error": repr(exc)}), file=sys.stderr)
            if not args.skip_failures:
                return 1
            continue
        entries.append(e)
        print(json.dumps({"package": e.package, **e.to_dict()}))
    if args.write and entries:
        import datetime
        merge_into_yaml(entries, args.write, generated=datetime.date.today().isoformat())
        print(f"merged {len(entries)} entries into {args.write}", file=sys.stderr)
    return 1 if failures and not args.skip_failures else 0


if __name__ == "__main__":
    sys.exit(main())
