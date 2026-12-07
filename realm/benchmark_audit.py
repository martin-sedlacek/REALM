"""Inspect benchmark capacity and flag language that needs scene-grounding review."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from realm.config.io import load_yaml
from realm.config.shared import DROID_SUITE

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ("orange", "pan", "houseplant", "cabinet", "plant", "pot", "banana", "apple",
           "bowl", "plate", "mug", "box", "spoon", "bottle", "marker", "cube")


def _words(text):
    return {word.rstrip("s") for word in re.findall(r"[a-z]+", text.lower())}


def missing_anchors(prompt, objects):
    """Conservative review hints, not a claim that a rendered description is valid."""
    present = _words(" ".join(objects))
    mentioned = _words(prompt)
    return [noun for noun in ANCHORS if noun in mentioned and noun not in present]


def audit():
    from realm.assets.catalog import Catalog
    from realm.environments.task_specs import list_tasks, load_spec

    tasks = ROOT / "realm/config/tasks"
    droid = list((tasks / DROID_SUITE).glob("*/default.yaml"))
    review = []
    fallback = []

    def inspect(task, objects, variants):
        for index, prompt in enumerate(variants.get("S-MO", [])):
            missing = missing_anchors(prompt, objects)
            if missing:
                review.append(dict(task=task, variant=index, prompt=prompt,
                                   possible_absent_referents=missing, scene_objects=objects))

    for path in sorted(droid):
        cfg = load_yaml(path.read_text())
        objects = [str(o.get("semantic_class", o["name"])).replace("_", " ") for o in cfg["objects"]]
        inspect(str(path.relative_to(ROOT)), objects, cfg.get("cached_semantic_perturbations", {}))
    shared = list_tasks()
    for task in shared:
        spec = load_spec(task)
        objects = [o["name"].replace("_", " ") + " " + o["asset"].get("category", "") for o in spec["objects"]]
        variants = spec.get("prompt_variants", {})
        inspect(task, objects, variants)
        if not variants:
            fallback.append(task)
    tree = ast.parse((ROOT / "realm/inference/client.py").read_text())
    adapters = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "ADAPTERS" for t in n.targets))
    return dict(
        original_parity_verified=False,
        capacity=dict(droid_tasks=len(droid), shared_tasks=len(shared), simready_assets=len(Catalog.load()),
                      archived_droid100_configs=len(list((tasks / "_legacy_1x/REALM_DROID100").glob("*/default.yaml"))),
                      droid_policy_adapters=[ast.literal_eval(key) for key in adapters.keys]),
        semantic_review=review,
        generated_semantic_tasks=fallback,
        limitations=[
            "S-MO anchor hints are lexical; colors, materials, relations and uniqueness still need rendered review.",
            "Shared generated variants retain explicit object nouns; they do not establish original indirect-reference difficulty.",
            "VSB-NOBJ draws out-of-domain objects by each object-list row's `domain` (copied from the 1.x split); a native SimReady split is open.",
            "Archived tasks and the original 1.x object distribution are not executable equivalents of this asset port.",
            "Physics, policy rankings and real-to-sim generalization require new GPU-cluster and hardware evidence.",
        ],
    )
