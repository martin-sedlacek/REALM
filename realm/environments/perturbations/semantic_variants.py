"""Task-grounded semantic variants for tasks without cached human-authored alternatives."""

from __future__ import annotations

import numpy as np

from realm import plan_math as pm
from realm.environments.task_specs import main_object, object_label

PURPOSES = {
    "bottle": "storing and dispensing liquid", "beaker": "holding or measuring liquid",
    "cup": "drinking", "mug": "drinking", "bowl": "serving food", "plate": "serving food",
    "tray": "carrying or collecting items", "box": "storing items", "drawer": "storing items",
    "cabinet": "storing items", "pen": "writing", "pencil": "writing", "marker": "making marks",
    "spoon": "scooping food", "toothbrush": "cleaning teeth", "floss": "cleaning between teeth",
    "shoe": "protecting a foot", "switch": "switching a device on or off",
}


#: A main object whose longest side is more than this many times its shortest is "elongated".
ELONGATED_ASPECT = 2


def variants(spec, kind):
    cached = spec.get("prompt_variants", {}).get(kind)
    if cached:
        return cached
    nouns = spec.get("nouns", {})
    main = main_object(spec)
    category = object_label(main)
    obj = nouns.get("object") or category
    prompt = spec["prompt"].rstrip(". ")
    verb = nouns.get("verb") or prompt.split()[0]
    shape = "elongated" if max(main["bounding_box"]) > ELONGATED_ASPECT * min(main["bounding_box"]) else "compact"
    if kind == "S-LANG":
        return [f"Please {prompt[0].lower() + prompt[1:] }.", f"Your task: {prompt}."]
    if kind == "S-PROP":
        return [prompt.replace(obj, f"{shape} {obj}") + ".",
                f"{prompt}. The {obj} is the {shape} item."]
    if kind == "S-MO":
        others = [o for o in spec["objects"] if o is not main]
        if not others:
            return [f"{prompt}. The {obj} is on the tabletop."]
        anchor = min(others, key=lambda o: pm.norm(np.subtract(main["xy_torso"], o["xy_torso"])))
        dx, dy = np.subtract(main["xy_torso"], anchor["xy_torso"])
        if abs(dx) > abs(dy):
            relation = "in front of" if dx > 0 else "behind"
        else:
            relation = "to the left of" if dy > 0 else "to the right of"
        return [f"{prompt}. The {obj} starts {relation} the {object_label(anchor)}, relative to the robot."]
    if kind == "S-AFF":
        purpose = next((text for noun, text in PURPOSES.items() if noun in category),
                       f"the requested {verb.lower()} operation")
        return [f"{prompt}. Use the {obj}, the item for {purpose}."]
    if kind == "S-INT":
        return [f"{prompt}. The {obj} belongs to the {category} category and has a {shape} shape."]
    raise ValueError(f"unknown semantic perturbation {kind!r}")
