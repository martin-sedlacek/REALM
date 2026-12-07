"""Shared-engine object/task perturbations, planned before any scene is constructed."""

from __future__ import annotations

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm
from realm.assets import semantics
from realm.config.shared import GRASPABLE_MAX_DIM
from realm.environments.capabilities import UnsupportedCell
from realm.environments.task_specs import asset_key, object_label, registry
from realm.environments.perturbations.out_of_domain import registry_extent, registry_pool, require_pool
from realm.environments.perturbations.receivers import allowed as receiver_allowed
from realm.environments.perturbations.vb_mobj import draw_scale_factors
from realm.environments.shared_reader import stage_named
from realm.placement import PlacementError

STRUCTURAL = frozenset(("VB-MOBJ", "VSB-NOBJ", "SB-NOUN", "SB-VRB"))
#: Task types whose main object may be any graspable object (SB-NOUN promotes another, VSB-NOBJ swaps it).
FREE_OBJECT_TASK_TYPES = ("pick", "put", "rotate", "stack", "push_to", "place_on_mark", "pick_from_open", "put_into_open")
#: VB-MOBJ / VSB-NOBJ: draws of a rescaled / swapped main object before the cell is unplannable (``_until_fits``).
STRUCTURAL_TRIES = 256
#: VB-MOBJ: the rescaled main object's extent is clipped to this range (m) per axis.
VB_MOBJ_EXTENT_RANGE = (0.01, 0.3)
#: SB-VRB: task types whose main object is the operated articulation (it cannot be picked or placed).
OPERATED_TASK_TYPES = ("push", "close_lid", "open_lid")
SB_VRB_PROMPTS = {"pick": "Pick up the {obj}.", "rotate": "Rotate the {obj}.",
                  "put": "Put the {obj} into the {target}.", "stack": "Stack the {obj} on the {target}."}


def _resize(main, new):
    "Set the main object's bounding box to ``new``, keeping its bottom on the table."
    old = np.asarray(main["bounding_box"], float)
    rotation = np.abs(Rotation.from_quat(main["orientation_torso_xyzw"]).as_matrix())
    main["centre_z_above_table"] += float(pm.matmul(rotation, new - old)[2] / 2)
    main["bounding_box"] = new.tolist()


def _until_fits(spec, draw, fits, what):
    """``draw(copy of spec)`` until ``fits`` accepts the result (A51.5: a resized or swapped main object that cuts a
    neighbour or the robot at reset is redrawn); a cell with no fitting draw in STRUCTURAL_TRIES cannot be planned."""
    for _ in range(STRUCTURAL_TRIES):
        out = copy.deepcopy(spec)
        draw(out)
        if fits is None or fits(out):
            return out
    raise PlacementError(f"{what}: no draw in {STRUCTURAL_TRIES} leaves the main object clear of its neighbours "
                         "and the robot")


def _rescale_main(spec, main, rng, fits):
    "VB-MOBJ: the main object rescaled per axis (an articulated one uniformly), redrawn until ``fits``."
    art = registry().get(asset_key(main["asset"]), {}).get("articulated")
    if art and any(j["type"] == "prismatic" for j in art["joints"].values()):
        raise UnsupportedCell("VB-MOBJ: resizing a prismatic mechanism changes its calibrated stroke")

    def rescale(out):
        factors = draw_scale_factors(rng)
        if art:
            factors[:] = pm.power(np.prod(factors), 1/3)
        moved = next(o for o in out["objects"] if o["role"] == "main")
        _resize(moved, np.clip(np.asarray(moved["bounding_box"], float) * factors, *VB_MOBJ_EXTENT_RANGE))

    return _until_fits(spec, rescale, fits, "VB-MOBJ")


def change_task(spec, kind, rng, fits=None):
    """``spec`` changed by the structural ``kind``; ``fits(new spec)``: whether its main object is clear of the
    scene at reset (VB-MOBJ / VSB-NOBJ redraw until it is)."""
    spec = copy.deepcopy(spec)
    main = next(o for o in spec["objects"] if o["role"] == "main")
    nouns = spec.setdefault("nouns", {})
    old_noun = nouns.get("object", main["name"].replace("_", " "))
    if kind == "VB-MOBJ":
        spec = _rescale_main(spec, main, rng, fits)
    elif kind == "VSB-NOBJ":
        # An out-of-domain model at its own size (shrunk to graspable); the pool is never widened.
        if spec["task_type"] not in FREE_OBJECT_TASK_TYPES or main.get("fixed_base"):
            raise UnsupportedCell("VSB-NOBJ: the task requires a specific mechanism or multi-object affordance")
        if old_noun not in spec["prompt"]:
            raise UnsupportedCell(f"VSB-NOBJ: the prompt does not name the main object ({old_noun!r})")
        entries = registry()
        choices = require_pool(registry_pool(entries, exclude_category=main["asset"].get("category")),
                               f"the registry pool for {spec.get('name', main['name'])}")

        def swap(out):
            replacement = choices[int(rng.integers(len(choices)))]
            category = entries[replacement]["category"]
            moved = next(o for o in out["objects"] if o["role"] == "main")
            _resize(moved, np.asarray(registry_extent(entries[replacement], GRASPABLE_MAX_DIM), float))
            moved.pop("scale", None)
            moved["asset"] = dict(source="registry", key=replacement, category=category)
            noun = category.replace("_", " ")
            out["prompt"] = out["prompt"].replace(old_noun, noun)
            out.setdefault("nouns", {})["object"] = noun

        spec = _until_fits(spec, swap, fits, "VSB-NOBJ")
    elif kind == "SB-NOUN":
        if spec["task_type"] not in FREE_OBJECT_TASK_TYPES:
            raise UnsupportedCell("SB-NOUN: the task requires a specific mechanism or multi-object affordance")
        named = stage_named(spec)   # A51.4: a stage's object is never the promoted one
        choices = [o for o in spec["objects"] if o["role"] == "distractor" and not o.get("fixed_base")
                   and object_label(o) != old_noun and o["name"] not in named]
        if not choices:
            raise UnsupportedCell("SB-NOUN: task has no movable distractor to promote")
        selected = choices[int(rng.integers(len(choices)))]
        selected["role"], main["role"] = "main", "distractor"
        noun = object_label(selected)
        spec["prompt"] = spec["prompt"].replace(old_noun, noun)
        nouns["object"] = noun

        def replace(value):
            if isinstance(value, list):
                return [replace(v) for v in value]
            if isinstance(value, dict):
                return {k: replace(v) for k, v in value.items()}
            return selected["name"] if value == main["name"] else value

        spec["rubric"] = replace(spec.get("rubric", {}))
    elif kind == "SB-VRB":
        if main.get("fixed_base") or spec["task_type"] in OPERATED_TASK_TYPES:
            raise UnsupportedCell("SB-VRB: the operated articulation cannot be picked, rotated or placed")
        target_obj = next((o for o in spec["objects"] if o["role"] == "target"), None)
        target_key = asset_key(target_obj["asset"]) if target_obj else None
        target_category = target_obj["asset"].get("category") if target_obj else None
        target_package = semantics.registry_package(target_key, registry().get(target_key, {}))
        choices = [task for task in ("pick", "rotate", "put", "stack")
                   if task != spec["task_type"] and (task in ("pick", "rotate") or (
                       target_obj is not None and receiver_allowed(target_package, target_category,
                                                                   "inside" if task == "put" else "on")))]
        task = choices[int(rng.integers(len(choices)))]
        prompt = SB_VRB_PROMPTS[task].format(obj=old_noun, target=nouns.get("target", "target"))
        spec["task_type"], spec["prompt"] = task, prompt
        spec["rubric"] = {"place_check": "on" if task == "stack" else "inside"}
    return spec
