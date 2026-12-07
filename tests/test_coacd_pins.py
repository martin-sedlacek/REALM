"""CoACD pins: the alarm that Newton's object pieces moved (``tooling/physics/coacd_pins.py``). Host, numpy.

Newton's task-object pieces are built once per collider cache and reused, never committed (decided 2026-11-22);
``tests/golden/coacd_pins.json`` pins one digest per component. Here, offline:

* the parameters that shape the pieces are still the pinned ones;
* every pinned component found in this machine's collider cache has its pinned pieces (skips when none is there);
* inside the simulator image, the installed CoACD is the one the pins were made with;
* the check itself, on a fake cache: a changed piece, a missing component and a changed parameter are reported.

The full check builds every component cold in the simulator image (about 7 min on 8 CPUs):
``scripts/run_apptainer.sh python -m tooling.physics.coacd_pins --census --rebuild``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tooling.physics import coacd_pins as cp

FULL_CHECK = "scripts/run_apptainer.sh python -m tooling.physics.coacd_pins --census --rebuild"


@pytest.fixture(scope="module")
def pins():
    table = cp.load_pins() if cp.PINS_PATH.exists() else {}
    if not table.get("components"):
        pytest.skip(f"{cp.PINS_PATH.name} pins no component yet; fill it with {FULL_CHECK} --write")
    return table


def test_pinned_parameters_are_realms(pins):
    problems = cp.parameter_problems(pins)
    assert not problems, "\n".join(problems + [cp.REPIN])


def test_cached_components_match_pins(pins):
    from realm.sim.colliders.ladder import collider_cache_dir

    root = collider_cache_dir()
    result = cp.check_pieces(pins, lambda key: cp.read_cached(root, key) if root else None)
    if not result["matched"] and not result["changed"]:
        pytest.skip(f"none of the {len(pins['components'])} pinned components is in the collider cache {root} "
                    f"(the first Newton build fills it); full check: {FULL_CHECK}")
    assert not result["changed"], "\n".join(result["changed"] + [cp.REPIN])


def test_installed_coacd_is_the_pinned_one(pins):
    version = cp.coacd_version()
    if version is None:
        pytest.skip("CoACD is not installed here (simulator image only)")
    assert version == pins["coacd"], (f"CoACD {version} is installed, the pins were made with {pins['coacd']}; "
                                      f"run {FULL_CHECK}. {cp.REPIN}")


# ------------------------------------------------------------------------------------------------
# The check on a fake cache.
# ------------------------------------------------------------------------------------------------
def _tetra(shift=0.0):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 0.05 + shift
    return v, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)


def _write(root, key, pieces):
    np.savez(root / f"coacd_{key}.npz", count=len(pieces), **{f"v{i}": v for i, (v, _) in enumerate(pieces)},
             **{f"f{i}": f for i, (_, f) in enumerate(pieces)})


@pytest.fixture
def fake(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    _write(root, "a" * 40, [_tetra(), _tetra(0.1)])
    _write(root, "b" * 40, [_tetra(0.2)])
    table = cp.pin_table({"a" * 40: "mug", "b" * 40: "spoon"}, lambda key: cp.read_cached(root, key), "1.0.7")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps(table))
    return root, pins, table


def test_unchanged_cache_matches(fake):
    root, pins, table = fake
    result = cp.check_pieces(table, lambda key: cp.read_cached(root, key))
    assert result == dict(matched=["a" * 40, "b" * 40], missing=[], changed=[])
    assert table["components"]["a" * 40]["pieces"] == 2
    assert cp.main(["--pins", str(pins), "--cache", str(root)]) == 0


def test_one_changed_bit_is_reported(fake, capsys):
    root, pins, table = fake
    v, f = _tetra(0.2)
    v[3, 2] = np.nextafter(v[3, 2], 1.0)
    _write(root, "b" * 40, [(v, f)])
    result = cp.check_pieces(table, lambda key: cp.read_cached(root, key))
    assert result["matched"] == ["a" * 40] and len(result["changed"]) == 1
    assert result["changed"][0].startswith("spoon bbbbbbbbbbbb: pinned 1 pieces")
    assert cp.main(["--pins", str(pins), "--cache", str(root)]) == 1
    out = capsys.readouterr().out
    assert "CHANGED spoon" in out and "--census --rebuild --write" in out


def test_missing_component_is_not_a_failure(fake):
    root, pins, table = fake
    (root / f"coacd_{'a' * 40}.npz").unlink()
    result = cp.check_pieces(table, lambda key: cp.read_cached(root, key))
    assert result == dict(matched=["b" * 40], missing=["a" * 40], changed=[])
    assert cp.main(["--pins", str(pins), "--cache", str(root)]) == 0


def test_changed_parameter_is_reported(fake):
    _, _, table = fake
    assert cp.parameter_problems(table) == []
    changed = dict(table, parameters=dict(table["parameters"], max_pieces=64))
    assert cp.parameter_problems(changed) == ["parameter max_pieces: pinned 64, now 32"]


def test_write_needs_every_component(tmp_path):
    with pytest.raises(SystemExit, match="no pieces for mug"):
        cp.pin_table({"c" * 40: "mug"}, lambda key: None)


def test_partial_pins_list_the_unbuilt(fake):
    root, _, _ = fake
    table = cp.pin_table({"a" * 40: "mug", "c" * 40: "vase"}, lambda key: cp.read_cached(root, key), partial=True)
    assert list(table["components"]) == ["a" * 40] and table["unbuilt"] == {"c" * 40: "vase"}


def test_digest_covers_vertices_triangles_and_order():
    a, b = _tetra(), _tetra(0.1)
    assert cp.pieces_digest([a, b]) != cp.pieces_digest([b, a])
    assert cp.pieces_digest([a]) != cp.pieces_digest([(a[0], a[1][:, ::-1])])
    assert cp.pieces_digest([a]) == cp.pieces_digest([(a[0], a[1].astype(np.int32))])
