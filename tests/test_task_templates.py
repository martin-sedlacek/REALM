"""Content-keyed task templates preserve normalization, freshness and caller ownership."""

from __future__ import annotations

import copy
import json
import os

import numpy as np
import pytest
import yaml

from realm.config.knobs import BimanualKnobs
from realm.config.io import load_yaml
from realm.environments import task_specs


@pytest.mark.parametrize("name", task_specs.list_tasks())
def test_task_template_matches_uncached_normalization(name):
    content = (task_specs.TASKS / (name + ".yaml")).read_text()
    expected = task_specs._normalize(load_yaml(content))
    assert json.dumps(task_specs.load_spec(name)) == json.dumps(expected)


def test_task_mutations_and_knobs_cannot_change_a_cached_template():
    name = "G1/put_fruit_on_plate"
    expected = task_specs.load_spec(name)
    first = task_specs.load_spec(name)
    first["objects"][0]["bounding_box"][0] = 1000.
    first["objects"][0]["asset"]["source"] = "changed"
    first["objects"].append({})
    assert task_specs.load_spec(name) == expected
    prefix = expected["objects"][0]["name"]
    scaled = task_specs.prepare_spec(name, BimanualKnobs(object_scale=prefix + "=2"))
    assert scaled["objects"][0]["bounding_box"] != expected["objects"][0]["bounding_box"]
    assert task_specs.load_spec(name) == expected
    assert task_specs.prepare_spec(name) == task_specs.prepare_spec(copy.deepcopy(expected))


def test_task_content_edits_take_effect_with_identical_size_and_mtime(tmp_path):
    path = tmp_path / "task.yaml"
    original = "objects: [{orientation_torso_xyzw: [0, 0, 0, 2]}]\nprompt: first\n"
    updated = original.replace("0, 0, 0, 2", "0, 0, 2, 0").replace("first", "other")
    path.write_text(original)
    stamp = path.stat()
    first = task_specs.load_spec(path)
    path.write_text(updated)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert path.stat().st_size == stamp.st_size and path.stat().st_mtime_ns == stamp.st_mtime_ns
    second = task_specs.load_spec(path)
    assert second != first and second["prompt"] == "other"
    assert second == task_specs._normalize(load_yaml(updated))


def test_dictionary_inputs_keep_their_original_normalization_and_ownership():
    spec = dict(objects=[dict(orientation_torso_xyzw=[1., 2., 3., 4.])])
    expected = task_specs._normalize(copy.deepcopy(spec))
    assert task_specs.load_spec(spec) == expected
    assert spec["objects"][0]["orientation_torso_xyzw"] == [1., 2., 3., 4.]
    actual = task_specs.load_spec(spec)
    actual["objects"][0]["orientation_torso_xyzw"][0] = 999
    assert task_specs.load_spec(spec) == expected


def test_invalid_task_content_retains_parser_errors_and_can_be_fixed(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text("objects: [\n")
    with pytest.raises(yaml.YAMLError) as expected:
        load_yaml(path.read_text())
    for _ in range(2):
        with pytest.raises(type(expected.value)) as actual:
            task_specs.load_spec(path)
        assert str(actual.value) == str(expected.value)
    path.write_text("objects: [{orientation_torso_xyzw: [0, 0, 0, 1]}]\n")
    assert task_specs.load_spec(path)["objects"][0]["orientation_torso_xyzw"] == [0., 0., 0., 1.]


def test_task_template_cache_is_bounded(tmp_path):
    path = tmp_path / "task.yaml"
    for index in range(140):
        path.write_text(f"objects: []\nprompt: cache-size-{index}\n")
        assert task_specs.load_spec(path)["prompt"] == f"cache-size-{index}"
    cache = task_specs._parsed_text.cache_info()
    assert cache.maxsize == cache.currsize == 128


def test_cached_parsing_keeps_normalization_under_the_callers_error_settings(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text("objects: [{orientation_torso_xyzw: [0, 0, 0, 0]}]\n")
    with np.errstate(invalid="ignore"):
        first = task_specs.load_spec(path)
    assert np.isnan(first["objects"][0]["orientation_torso_xyzw"]).all()
    with np.errstate(invalid="raise"):
        with pytest.raises(FloatingPointError):
            task_specs.load_spec(path)
