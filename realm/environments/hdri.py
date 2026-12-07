"""HDRI scene (the default since 1.1.0): per-task assets and how they become scene objects.

HDRI mode (`--hdri_background`, on by default; `--no-hdri_background` for the house) replaces the house scene with a bare `Scene` lit by a dome light textured with
an HDRI captured from the wrist-camera position in that house, plus the house furniture and lights
the task actually sees, spawned as ordinary objects. Each supported task has a directory
``custom_assets/hdri_dataset/<task>/`` with:

- ``hdri_wc.exr``        the dome texture (latlong, 4096x2048, half float, DWAB-compressed)
- ``dome_light.yaml``    the house skybox light's intensity and color
- ``light_objects.yaml`` the house lights near the task, as LightObject configs
- ``objects.yaml``       the house furniture/objects near the task; ``role: furniture`` -> fixed

The house's own objects are not part of a plain Scene, so in HDRI mode they are regular objects
that perturbations would otherwise move. Every name returned here is added to the environment's
immutables, and V-SC / VB-POSE set them aside before placing (see ``env.hdri_names``).

Import-light on purpose (no omnigibson), so host-side tests can exercise it.
"""
import os

import yaml

#: HDRI mode is the default scene from 1.1.0 on. One constant so the CLI, evaluate(),
#: evaluate_vectorized() and both environment classes cannot disagree.
DEFAULT_HDRI_BACKGROUND = True

#: The task set the HDRI assets were captured for; other sets (IMPACT, other) must use the house.
HDRI_TASK_SET = "REALM_DROID10"

HDRI_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "custom_assets", "hdri_dataset")

#: Captured light intensities are scaled to this percentage before use (tuned by eye against the
#: house scene). Lights and dome keep the exact float expressions the mode was tuned with:
#: `x *= PERCENT / 100` for lights, `x * PERCENT / 100` for the dome.
HDRI_INTENSITY_PERCENT = 65

#: Dome light used when a task directory has no dome_light.yaml.
DEFAULT_DOME_INTENSITY = 1000.0
DEFAULT_DOME_COLOR = (1.0, 1.0, 1.0)


def hdri_task_dir(task, task_set=HDRI_TASK_SET):
    """The asset directory for `task` in `task_set`; raises if HDRI mode has no assets for it.

    Raising, not falling back to the house, is deliberate: a silent fallback would mix the two scene
    conditions in one results table.
    """
    path = os.path.join(HDRI_ROOT, task)
    if task_set != HDRI_TASK_SET or not os.path.isfile(os.path.join(path, "hdri_wc.exr")):
        available = sorted(d for d in os.listdir(HDRI_ROOT) if os.path.isdir(os.path.join(HDRI_ROOT, d)))
        raise FileNotFoundError(
            f"HDRI mode (the default since 1.1.0) has no assets for {task_set}/{task}. Pass "
            f"--no-hdri_background (hdri_background=False) to use the house scene. "
            f"HDRI assets exist for {HDRI_TASK_SET}: {available}")
    return path


def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or []


def hdri_scene_objects(task, existing_names, task_set=HDRI_TASK_SET):
    """Object configs HDRI mode adds for `task`: (extra objects, lights).

    Objects whose name is already in `existing_names` (the task's own objects) are skipped. The
    ``role`` key is dropped; ``role: furniture`` objects get ``fixed_base: True``. Light
    intensities are scaled to HDRI_INTENSITY_PERCENT.
    """
    task_dir = hdri_task_dir(task, task_set)
    existing = set(existing_names)

    extra = []
    for obj in _load_yaml(os.path.join(task_dir, "objects.yaml")):
        if obj["name"] in existing:
            continue
        item = {k: v for k, v in obj.items() if k != "role"}
        if obj.get("role") == "furniture":
            item["fixed_base"] = True
        extra.append(item)

    lights = _load_yaml(os.path.join(task_dir, "light_objects.yaml"))
    for light in lights:
        light["intensity"] *= HDRI_INTENSITY_PERCENT / 100
    return extra, lights


def hdri_dome(task, task_set=HDRI_TASK_SET):
    """(texture path, intensity, color) of the dome light for `task`, intensity already scaled."""
    task_dir = hdri_task_dir(task, task_set)
    intensity, color = DEFAULT_DOME_INTENSITY, DEFAULT_DOME_COLOR
    dome_cfg = os.path.join(task_dir, "dome_light.yaml")
    if os.path.exists(dome_cfg):
        dome = _load_yaml(dome_cfg)[0]
        intensity, color = dome["intensity"], tuple(dome["color"])
    return os.path.join(task_dir, "hdri_wc.exr"), intensity * HDRI_INTENSITY_PERCENT / 100, tuple(color)
