"""HDRI background mode: assets present, maps kept small, object/light construction pinned.

Host-safe: reads YAML and EXR headers only; nothing imports omnigibson.
"""
import os
import struct

import pytest
import yaml

from tests._paths import eval_const_list
from realm.environments import hdri
from realm.evaluation_cli import build_evaluation_parser

SUPPORTED_TASKS = eval_const_list("SUPPORTED_TASKS")
TASK_FILES = {"hdri_wc.exr", "dome_light.yaml", "light_objects.yaml", "objects.yaml"}

#: The maps ship as 4096x2048 half-float DWAB (2.8-5.4 MB each). The cap catches a map committed
#: as float32 / lossless (25-68 MB) before it lands in git history.
MAX_EXR_BYTES = 8_000_000

_EXR_COMPRESSION = ["NONE", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB"]
_EXR_PIXEL_TYPE = ["uint", "half", "float"]


def exr_header(path):
    """{'channels': {name: pixel type}, 'compression': str, 'size': (w, h)} from an EXR header."""
    with open(path, "rb") as f:
        assert struct.unpack("<i", f.read(4))[0] == 20000630, f"{path} is not an OpenEXR file"
        f.read(4)
        out = {}
        while True:
            name = b"".join(iter(lambda: f.read(1), b"\0"))
            if not name:
                return out
            b"".join(iter(lambda: f.read(1), b"\0"))   # attribute type name
            value = f.read(struct.unpack("<i", f.read(4))[0])
            if name == b"channels":
                channels, i = {}, 0
                while value[i:i + 1] != b"\0":
                    j = value.index(b"\0", i)
                    channels[value[i:j].decode()] = _EXR_PIXEL_TYPE[struct.unpack("<i", value[j + 1:j + 5])[0]]
                    i = j + 17
                out["channels"] = channels
            elif name == b"compression":
                out["compression"] = _EXR_COMPRESSION[value[0]]
            elif name == b"dataWindow":
                x0, y0, x1, y1 = struct.unpack("<4i", value)
                out["size"] = (x1 - x0 + 1, y1 - y0 + 1)


@pytest.mark.parametrize("task", SUPPORTED_TASKS)
def test_every_supported_task_has_exactly_its_hdri_assets(task):
    assert set(os.listdir(hdri.hdri_task_dir(task))) == TASK_FILES


@pytest.mark.parametrize("task", SUPPORTED_TASKS)
def test_hdri_map_is_4k_half_dwab_and_small(task):
    path = os.path.join(hdri.HDRI_ROOT, task, "hdri_wc.exr")
    header = exr_header(path)
    assert header["size"] == (4096, 2048)
    assert header["compression"] == "DWAB"
    assert header["channels"] == {"B": "half", "G": "half", "R": "half"}
    assert os.path.getsize(path) <= MAX_EXR_BYTES


def test_no_stray_files_in_hdri_root():
    assert sorted(os.listdir(hdri.HDRI_ROOT)) == sorted(SUPPORTED_TASKS)


def test_task_without_assets_fails_clearly():
    with pytest.raises(FileNotFoundError, match="no assets for REALM_DROID10/pour_from_bottle"):
        hdri.hdri_scene_objects("pour_from_bottle", [])


@pytest.mark.parametrize("task", SUPPORTED_TASKS)
def test_scene_objects_match_the_tuned_construction(task):
    task_dir = hdri.hdri_task_dir(task)
    saved = yaml.safe_load(open(os.path.join(task_dir, "objects.yaml")))
    raw_lights = yaml.safe_load(open(os.path.join(task_dir, "light_objects.yaml")))
    existing = [saved[0]["name"]]                       # pretend the task already loads one of them

    extra, lights = hdri.hdri_scene_objects(task, existing)

    expected_extra = []
    for o in saved:
        if o["name"] in existing:
            continue
        item = {k: v for k, v in o.items() if k != "role"}
        if o.get("role") == "furniture":
            item["fixed_base"] = True
        expected_extra.append(item)
    assert extra == expected_extra
    for got, raw in zip(lights, raw_lights, strict=True):
        assert got["intensity"] == raw["intensity"] * (65 / 100)    # bit-exact vs the tuned code
        assert {k: v for k, v in got.items() if k != "intensity"} == {k: v for k, v in raw.items() if k != "intensity"}


@pytest.mark.parametrize("task", SUPPORTED_TASKS)
def test_dome_light_matches_the_tuned_construction(task):
    raw = yaml.safe_load(open(os.path.join(hdri.HDRI_ROOT, task, "dome_light.yaml")))[0]
    texture, intensity, color = hdri.hdri_dome(task)
    assert texture == os.path.join(hdri.HDRI_ROOT, task, "hdri_wc.exr")
    assert intensity == raw["intensity"] * 65 / 100                 # bit-exact vs the tuned code
    assert color == tuple(raw["color"])


@pytest.mark.parametrize("vectorized", [False, True])
def test_hdri_is_the_default_and_can_be_turned_off(vectorized):
    base = ["--model_type", "debug", "--model_name", "debug", "--port", "8000", "--experiment_name", "t"]
    parser = build_evaluation_parser(vectorized=vectorized)
    assert hdri.DEFAULT_HDRI_BACKGROUND is True
    assert parser.parse_args(base).hdri_background is True
    assert parser.parse_args(base + ["--hdri_background"]).hdri_background is True
    assert parser.parse_args(base + ["--no-hdri_background"]).hdri_background is False


@pytest.mark.parametrize("path", ["realm/eval.py", "realm/vector_eval.py",
                                  "realm/environments/env_dynamic.py"])
def test_every_entry_point_defaults_to_the_shared_constant(path):
    """evaluate(), evaluate_vectorized() and RealmEnvironmentDynamic read the one constant (AST, no import)."""
    import ast
    from tests._paths import PROJECT_ROOT
    tree = ast.parse((PROJECT_ROOT / path).read_text())
    defaults = [d for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                for a, d in zip(f.args.args[::-1], f.args.defaults[::-1]) if a.arg == "hdri_background"]
    assert defaults and all(isinstance(d, ast.Name) and d.id == "DEFAULT_HDRI_BACKGROUND" for d in defaults)


def test_other_task_sets_are_refused_not_given_droid10_rooms():
    with pytest.raises(FileNotFoundError, match="--no-hdri_background"):
        hdri.hdri_dome("pick_spoon", task_set="IMPACT")
