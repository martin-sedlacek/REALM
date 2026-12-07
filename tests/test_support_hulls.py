"""The robot-support hull rule (``support_hulls`` / ``spawn_normalize.reduce_support_hulls``).

Host: the pure rule on hand-made meshes with CoACD injected, a second support named only by a robot definition's
``support`` data, the exact outside distance, the disk cache, and the shipped derived files
(``realm/sim/colliders/derived``): each one's key is the current rule's, its pieces are within the limits, and its
asset is the shipped one. Container (pxr, coacd and the asset tree): every shipped support, composed as a build
composes it, decomposed again from scratch (CoACD on one thread in a child process) and fitted; every fitted piece lies
inside its full piece, no full-piece vertex lies more than the tolerance (Euclidean) outside the fitted pieces, no
fitted piece is over PhysX's GPU convex limits (0 CPU-fallback pieces), and the result reproduces the shipped file.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest
import yaml

from realm.robots.definition import load_definition, parse_definition
from realm.sim.colliders.geometry import fit_hull, hull_distance, hull_extent_ratio, hull_mesh, mesh_components
from realm.sim.colliders.ladder import precise_min_depth
from realm.sim.colliders.newton_coacd import (SUPPORT_CACHE_VERSION, SUPPORT_DERIVED_DIR, load_support,
                                              support_decomposition, support_hash, support_hulls, support_key,
                                              support_params)


def _outside(full_vertices, pieces) -> float:
    "Largest Euclidean distance (m) of a full-piece vertex outside the union of ``pieces``."
    return float(np.min([hull_distance(full_vertices, piece) for piece in pieces], axis=0).max())


def _inside(vertices, full) -> bool:
    return float(hull_distance(vertices, hull_mesh(full)).max()) <= 1e-9


def _slab(samples=4000, seed=1, size=(0.4, 0.2, 0.02), radius=0.005):
    u = np.random.default_rng(seed).normal(size=(samples, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    core = np.asarray(size) - radius
    return hull_mesh(np.clip(u * 10, -1, 1) * core + u * radius)


def _box(lo, hi):
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    return hull_mesh(pts)


def _mesh(*parts):
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return _Mesh(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + o for p, o in zip(parts, offsets)]))


class _Mesh:
    def __init__(self, vertices, indices):
        self.vertices, self.indices = np.asarray(vertices, float), np.asarray(indices, int).reshape(-1)


#: A rule as a definition's ``support`` carries it (``realm.robots.definition._support``).
RULE = {"package": "synthetic", "hull_tolerance_m": 0.0005, "max_hull_vertices": 64, "max_hull_faces": 64,
        "max_hull_extent_ratio": 50.0,
        "decomposition": {"threshold": 0.05, "mcts_nodes": 20, "mcts_iterations": 5, "mcts_max_depth": 1,
                          "merge": True, "seed": 0, "max_pieces": 32}}


def _never(component, cap, settings):
    pytest.fail("a convex component follows its hull, without CoACD")


def test_mesh_components_weld_seams_and_split_disjoint_parts():
    a, b = _box([0, 0, 0], [1, 1, 1]), _box([3, 0, 0], [4, 1, 1])
    parts = mesh_components(np.r_[a[0], b[0]], np.r_[a[1], b[1] + len(a[0])])
    assert [len(v) for v, _ in parts] == [8, 8]
    # a UV seam: corner 0 duplicated under a second index on some faces stays one component
    seam_points = np.r_[a[0], a[0][:1]]
    seam_faces = a[1].copy()
    rows = np.flatnonzero((seam_faces == 0).any(axis=1))[1:]
    seam_faces[rows] = np.where(seam_faces[rows] == 0, len(a[0]), seam_faces[rows])
    welded = mesh_components(seam_points, seam_faces)
    assert len(welded) == 1 and len(welded[0][0]) == 8


def test_hull_distance_is_euclidean_beyond_edges_and_corners():
    cube = _box([0, 0, 0], [1, 1, 1])
    points = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 1.5], [2.0, 2.0, 0.5], [2.0, 2.0, 2.0]])
    np.testing.assert_allclose(hull_distance(points, cube), [0.0, 0.5, np.sqrt(2.0), np.sqrt(3.0)], atol=1e-12)


def test_hull_extent_ratio_is_physx_internal_extent_over_internal_radius():
    "PhysX's GPU check (GuCookingConvexMeshBuilder.cpp ComputeInternalExtent): a 1.2 x 0.1 x 0.018 m box is 66.7."
    box = _box([-0.6, -0.05, -0.009], [0.6, 0.05, 0.009])[0]
    assert hull_extent_ratio(box) == pytest.approx(0.6 / 0.009)
    assert hull_extent_ratio(box + [3.0, 2.0, 1.0]) == pytest.approx(0.6 / 0.009)
    assert hull_extent_ratio(box * [0.5, 1.0, 1.0]) == pytest.approx(0.3 / 0.009)     # frame scale matters


def test_every_piece_is_a_sub_hull_within_the_tolerance():
    slab, box = _slab(), _box([1.0, 1.0, 1.0], [1.05, 1.05, 1.05])
    rule = dict(RULE, max_hull_vertices=255, max_hull_faces=255, max_hull_extent_ratio=1e9)
    groups = support_decomposition(_never, _mesh(slab, box), rule, depth=0.010)
    assert [len(fitted) for _, fitted in groups] == [1, 1]
    for source, ((full_v, _), [(v, f)]) in zip((slab, box), groups):
        assert len(full_v) == len(np.unique(source[1]))
        assert {tuple(p) for p in v} <= {tuple(p) for p in full_v}   # its own vertices: inside the full hull
        assert _outside(full_v, [(v, f)]) <= 0.0005
        assert f.shape[1] == 3 and f.max() < len(v)
    assert len(groups[0][1][0][0]) < len(groups[0][0][0]) / 10 and len(groups[1][1][0][0]) == 8


def test_a_piece_over_the_hull_limits_is_split_inside_its_hull():
    limits = dict(max_hull_vertices=64, max_hull_faces=64, max_hull_extent_ratio=1e9)
    slab = _slab(samples=6000, size=(0.4, 0.4, 0.04), radius=0.02)
    pieces = fit_hull(slab[0], 0.0005, limits)
    assert len(pieces) > 1
    assert all(len(v) <= 64 and len(f) <= 64 for v, f in pieces)
    assert all(_inside(v, slab[0]) for v, _ in pieces)
    assert _outside(slab[0][np.unique(slab[1])], pieces) <= 0.0005
    with pytest.raises(ValueError, match=r"keeps \d+ vertices \(limit 8\), \d+ faces \(limit 8\) and extent ratio"):
        fit_hull(slab[0], 0.0005, dict(limits, max_hull_vertices=8, max_hull_faces=8), max_splits=1)


def test_an_oblong_piece_is_cut_along_its_length_in_the_cooked_frame():
    "A 1.2 m x 18 mm plank (ratio 66.7) under a limit of 50: cut across its length, each part under 50."
    limits = dict(max_hull_vertices=64, max_hull_faces=64, max_hull_extent_ratio=50.0)
    plank = _box([-0.6, -0.05, -0.009], [0.6, 0.05, 0.009])[0]
    pieces = fit_hull(plank, 0.0005, limits)
    assert len(pieces) == 2 and all(hull_extent_ratio(v) < 50 for v, _ in pieces)
    assert _outside(plank, pieces) <= 1e-12 and all(_inside(v, plank) for v, _ in pieces)
    # authored at half scale along x (the engine cooks points / scale): 1.2 m reads as 2.4 m, ratio 133 -> 4 parts
    scaled = fit_hull(plank, 0.0005, limits, frame_scale=(0.5, 1.0, 1.0))
    assert len(scaled) == 4 and all(hull_extent_ratio(v / [0.5, 1.0, 1.0]) < 50 for v, _ in scaled)


def test_a_concave_component_goes_through_coacd_and_slivers_are_dropped():
    arms = [_box([0, 0, 0], [0.16, 0.03, 0.03]), _box([0, 0.03, 0], [0.05, 0.13, 0.03]),
            _box([0.11, 0.03, 0], [0.16, 0.13, 0.03])]
    u = _Mesh(np.concatenate([p for p, _ in arms]), np.concatenate([f + 8 * i for i, (_, f) in enumerate(arms)]))
    sliver = _box([0, 0, 0], [0.01, 0.01, 1e-9])
    calls = []

    def run(component, cap, settings):
        calls.append((cap, settings["seed"]))
        return arms + [sliver]

    groups = support_decomposition(run, u, RULE, depth=0.010)
    assert calls == [(32, 0)] * len(mesh_components(u.vertices, u.indices.reshape(-1, 3)))
    assert len(groups) == 3 * len(calls) and all(len(f[0]) == 8 and len(p) == 1 for f, p in groups)


def test_a_second_support_named_only_by_a_definition(monkeypatch, tmp_path):
    "The rule is the definition's data: another package, tolerance and limits, no code; cached by geometry + rule."
    monkeypatch.setenv("REALM_COLLIDER_CACHE", str(tmp_path))
    with open(load_definition("droid").source_path) as handle:
        raw = yaml.safe_load(handle)
    raw["support"] = dict(raw["support"], package="bench_b02", hull_tolerance_m=0.001, max_hull_vertices=32,
                          max_hull_faces=48)
    rule = parse_definition(raw).support
    assert rule["package"] == "bench_b02" and rule["max_hull_faces"] == 48
    # a bench: a rounded top and four legs, five components
    top = _slab(samples=5000, size=(0.25, 0.12, 0.02), radius=0.01)
    legs = [_box([x, y, -0.4], [x + 0.03, y + 0.03, -0.02]) for x in (-0.24, 0.21) for y in (-0.11, 0.08)]
    mesh = _mesh(top, *legs)
    groups = support_decomposition(_never, mesh, rule, depth=0.010)
    assert len(groups) == 5 and len(groups[0][1]) > 1          # the top needs more than 48 faces: split
    for (full_v, _), pieces in groups:
        assert all(len(v) <= 32 and len(f) <= 48 for v, f in pieces)
        assert all(_inside(v, full_v) for v, _ in pieces)
        assert _outside(full_v, pieces) <= 0.001
    # no shipped file for it: built, then cached under (geometry, rule); another tolerance is another key
    built, source = support_hulls(_never, mesh, rule, depth=0.010)
    again, cached = support_hulls(_never, mesh, rule, depth=0.010)
    assert (source, cached) == ("built", "cached")
    assert support_hash(built) == support_hash(again) == support_hash([p for _, f in groups for p in f])
    assert support_key(mesh, rule, 0.010) != support_key(mesh, dict(rule, hull_tolerance_m=0.0005), 0.010)
    assert support_key(mesh, rule, 0.010) != support_key(mesh, rule, 0.010, frame_scale=(1.0, 1.0, 2.0))
    assert len(os.listdir(tmp_path)) == 1


def _manifest() -> dict:
    with open(os.path.join(SUPPORT_DERIVED_DIR, "supports.json")) as handle:
        return json.load(handle)


def _droid_supports() -> dict:
    "{package: rule} of the DROID definition (tooling/physics/derive_support_colliders.py derives every support)."
    rule = load_definition("droid").support
    return {rule["package"]: rule}


def test_shipped_support_files_match_the_current_rules():
    """Each support a definition names ships a derived file whose key is the current rule's; a changed rule, depth or
    format without rerunning tooling/physics/derive_support_colliders.py fails here, not silently at the first build."""
    manifest = _manifest()
    assert sorted(manifest) == sorted(_droid_supports())
    files = sorted(f for f in os.listdir(SUPPORT_DERIVED_DIR) if f.startswith("support_"))
    assert files == sorted(f"support_{entry['key']}.npz" for entry in manifest.values())
    for package, rule in _droid_supports().items():
        entry = manifest[package]
        params = support_params(rule, precise_min_depth("newton"), entry["params"]["frame_scale"])
        assert params == entry["params"], (package, "rerun tooling/physics/derive_support_colliders.py")
        assert params["version"] == SUPPORT_CACHE_VERSION
        key = hashlib.sha256((entry["geometry"] + json.dumps(params, sort_keys=True)).encode()).hexdigest()
        assert key == entry["key"]
        path = os.path.join(SUPPORT_DERIVED_DIR, f"support_{key}.npz")
        pieces, source = load_support(path)
        assert (len(pieces), len(set(source.tolist())), sum(len(v) for v, _ in pieces), support_hash(pieces)) == (
            entry["pieces"], entry["source_pieces"], entry["vertices"], entry["hash"])
        assert os.path.getsize(path) == entry["bytes"] < 1_000_000
        scale = np.asarray(entry["params"]["frame_scale"])
        assert all(len(v) <= rule["max_hull_vertices"] and len(f) <= rule["max_hull_faces"]
                   and hull_extent_ratio(v / scale) < rule["max_hull_extent_ratio"] for v, f in pieces)


def test_shipped_support_files_come_from_the_shipped_assets():
    "The asset each file was derived from is the one in the asset tree (skipped without one)."
    from realm.assets.catalog import Catalog

    catalog = Catalog.load()
    for package, entry in _manifest().items():
        try:
            path = os.path.join(catalog.package_dir(package), entry["asset"]["usd"])
        except Exception as exc:  # noqa: BLE001 - no asset tree here
            pytest.skip(f"{package}: {exc}")
        if not os.path.exists(path):
            pytest.skip(f"{path} not here (set REALM_ASSET_ROOT)")
        with open(path, "rb") as handle:
            assert hashlib.sha256(handle.read()).hexdigest() == entry["asset"]["sha256"], (package, "asset changed")


@pytest.mark.parametrize("engine", ["newton", "physx"])
@pytest.mark.parametrize("package", ["desk_a01"])
def test_shipped_supports(package, engine, monkeypatch, tmp_path):
    "Regenerating a shipped support here reproduces its file bit for bit; a build would load that file."
    pytest.importorskip("pxr")
    pytest.importorskip("coacd")
    from realm.assets.catalog import Catalog
    from realm.sim.colliders.coacd_run import run_coacd
    from tooling.physics.derive_support_colliders import compose_support

    catalog = Catalog.load()
    try:
        path = catalog.resolve_usd(package)
    except Exception as exc:  # noqa: BLE001 - no asset tree here
        pytest.skip(f"{package}: {exc}")
    if not os.path.exists(path):
        pytest.skip(f"{path} not here (set REALM_ASSET_ROOT)")
    monkeypatch.setenv("REALM_COLLIDER_CACHE", str(tmp_path))
    rule, entry = _droid_supports()[package], _manifest()[package]
    mesh, scale, _ = compose_support(package, load_definition("droid").base_height, catalog, engine)
    assert support_key(mesh, rule, precise_min_depth("newton"), scale) == entry["key"]
    groups = support_decomposition(run_coacd, mesh, rule, frame_scale=scale)
    fitted, worst, over = [], 0.0, 0
    for (full_v, _), pieces in groups:
        assert all(_inside(v, full_v) for v, _ in pieces)
        worst = max(worst, _outside(full_v, pieces))
        # PhysX's GPU convex limits (GuCookingConvexMesh.cpp): a piece over one is a CPU-fallback piece
        over += sum(len(v) > rule["max_hull_vertices"] or len(f) > rule["max_hull_faces"]
                    or hull_extent_ratio(v / scale) >= rule["max_hull_extent_ratio"] for v, f in pieces)
        fitted += pieces
    counts = (len(groups), len(fitted), sum(len(v) for v, _ in fitted), support_hash(fitted))
    print(f"SUPPORT {package} {engine} pieces/fitted/fitted vertices/hash {counts} max outside "
          f"{worst * 1e3:.4f} mm, over the hull limits {over}")
    assert worst <= rule["hull_tolerance_m"] and over == 0      # 0 PhysX CPU-fallback pieces
    # the alarm: this machine's decomposition is the shipped one (if it is not, the shipped file still decides)
    assert counts == (entry["source_pieces"], entry["pieces"], entry["vertices"], entry["hash"]), counts
    shipped, source = support_hulls(run_coacd, mesh, rule, frame_scale=scale)
    assert source == "shipped" and support_hash(shipped) == entry["hash"]
