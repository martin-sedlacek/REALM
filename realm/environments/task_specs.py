"Bimanual task loading and the object list (realm.assets.wrappers) their objects name."

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import numpy as np

from realm import plan_math as pm
from realm.assets.registry import registry  # noqa: F401  (re-exported: the planner's import path)
from realm.assets.wrappers import extent
from realm.config.knobs import PlanKnobs
from realm.config.io import load_yaml
from realm.paths import REPO_ROOT

TASKS = REPO_ROOT / "realm/config/tasks"
#: The shared robots' native suites under ``TASKS`` (the DROID twins and the 1.x archive beside them are not).
SHARED_SUITES = ("ABC", "BIMANUAL", "DROID10", "G1", "G1D_DATA", "G1_B", "G1_ST", "GRASP_BENCH", "SPECIALIST", "UNIFOLM",
                 "YUBI_REAL2SIM")


def list_tasks():
    return sorted(str(p.relative_to(TASKS).with_suffix("")) for suite in SHARED_SUITES for p in (TASKS / suite).glob("*.yaml"))


def load_spec(name):
    if isinstance(name, dict):
        return _normalize(copy.deepcopy(name))
    path = Path(name)
    if not path.is_file():
        path = TASKS / str(name).removeprefix("bimanual/")       # "bimanual/SUITE/task": names saved before the flatten
        path = path if path.suffix == ".yaml" else path.with_suffix(".yaml")
    if not path.is_file():
        matches = sorted(p for suite in SHARED_SUITES for p in (TASKS / suite).glob(f"{name}.yaml"))
        if len(matches) != 1:
            raise ValueError(f"task {name!r} is missing or ambiguous; use SUITE/task")
        path = matches[0]
    return _normalize(copy.deepcopy(_parsed_text(path.read_text())))


@lru_cache(maxsize=128)
def _parsed_text(content):
    return load_yaml(content)


def _normalize(spec):
    for obj in spec["objects"]:
        quat = np.asarray(obj["orientation_torso_xyzw"], dtype=float)
        obj["orientation_torso_xyzw"] = (quat / pm.norm(quat)).tolist()
    return spec


def asset_key(asset):
    "The object-list row a task object's asset names (``{source: registry, key}``), else None."
    return asset["key"] if asset["source"] == "registry" else None


def object_label(obj):
    "The words a task object is called by: its asset's category, else its name, underscores as spaces."
    return obj["asset"].get("category", obj["name"]).replace("_", " ")


def main_object(spec):
    "The task spec's main object entry."
    return next(o for o in spec["objects"] if o["role"] == "main")


def scale_factor(name, factors):
    "The ``object_scale`` factor for object ``name``: the first ``prefix=factor`` whose prefix it starts with, else 1."
    return next((float(v) for k, v in factors.items() if name.startswith(k.strip())), 1.0)


def resizable_block(obj):
    "Whether ``block_size`` resizes ``obj``: a primitive cube named ``*_block``."
    return obj["name"].endswith("_block") and obj["asset"].get("primitive_type") == "Cube"


def resolve_object(o, knobs: PlanKnobs | None = None):
    knobs = knobs or PlanKnobs.from_env()
    o = dict(o, asset=dict(o["asset"]))
    swaps = dict(kv.split("=") for kv in knobs.asset_swap.split(",") if "=" in kv)
    key = asset_key(o["asset"])
    if key in swaps:
        o["asset"]["key"] = swaps[key]
        o["asset"]["category"] = registry()[swaps[key]]["category"]
        o["swapped_from"] = key
        key = swaps[key]
    r = registry().get(key)
    if r and r.get("articulated") and r.get("native_extent") and o.get("bounding_box") and knobs.artic_scale == "uniform":
        # an articulated model is scaled uniformly (the geometric mean of the per-axis ratios): its joints stay valid
        bbox = [float(v) for v in o["bounding_box"]]
        native = extent(r, bbox)
        ratios = [b / n for b, n in zip(bbox, native)]
        k = pm.power(ratios[0] * ratios[1] * ratios[2], 1.0 / 3.0)
        new = [round(n * k, 5) for n in native]
        o["realm_bounding_box"], o["bounding_box"] = bbox, new
        if "centre_z_above_table" in o:
            o["centre_z_above_table"] = float(o["centre_z_above_table"]) + (new[2] - bbox[2]) / 2
    return o


def for_embodiment(spec, robot):
    """The spec laid out for ``robot``: its ``per_embodiment[<arm family>]`` block (``objects: {name: {field:
    value}}``, e.g. a placement moved into that arm's reach; ``scene``) laid over the spec. A task's embodiment x
    task instance; specs without the block, or for another family, come back unchanged."""
    family = getattr(robot, "family", None)
    override = (spec.get("per_embodiment") or {}).get(family)
    if not override:
        return spec
    spec = copy.deepcopy(spec)
    spec["scene"] = {**(spec.get("scene") or {}), **(override.get("scene") or {})}  # e.g. a deeper table
    names = {o["name"]: o for o in spec["objects"]}
    for name, fields in (override.get("objects") or {}).items():
        if name not in names:
            raise ValueError(f"{spec['name']}: per_embodiment.{family} names no object {name!r}")
        names[name].update(fields)
    return spec


def prepare_spec(task, knobs: PlanKnobs | None = None):
    """The task spec with ``object_scale``, then ``asset_swap`` / ``artic_scale``, then ``block_size`` applied."""
    knobs = knobs or PlanKnobs.from_env()
    spec = load_spec(task)
    factors = dict(kv.split("=", 1) for kv in knobs.object_scale.split(",") if kv)
    for obj in spec["objects"]:
        factor = scale_factor(obj["name"], factors)
        if factor != 1.0:
            obj["bounding_box"] = [float(x) * factor for x in obj["bounding_box"]]
            obj["centre_z_above_table"] *= factor
            if "scale" in obj:
                obj["scale"] = [float(x) * factor for x in obj["scale"]]
    spec["objects"] = [resolve_object(obj, knobs) for obj in spec["objects"]]
    edge = knobs.block_size
    if edge:
        edge = float(edge)
        for obj in spec["objects"]:
            if resizable_block(obj):
                obj["bounding_box"] = [edge] * 3
                obj["centre_z_above_table"] = edge / 2
                if "scale" in obj:
                    obj["scale"] = [edge] * 3
    return spec
