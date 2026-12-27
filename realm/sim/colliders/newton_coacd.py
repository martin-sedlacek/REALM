"""Newton's convex decomposition: CoACD pieces capped, slivers dropped, cached on disk.

Every CoACD call Newton's USD importer makes runs in a fresh single-threaded child process
(:mod:`realm.sim.colliders.coacd_run`), as threaded or in-simulator CoACD is not reproducible. A pool of such children
prebuilds a batch's components into the cache, and the importer's calls read them back in its own order.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from realm.sim.colliders.geometry import (compact_hull, concavity_depth, fit_hull, hull_mesh, mesh_components,
                                          piece_thickness)
from realm.sim.colliders.ladder import (MAX_DECOMPOSITION_PIECES, PRECISE_MIN_DEPTH_M, collider_cache_dir,
                                        collider_rules_mode, coacd_workers, precise_min_depth)
import contextlib


#: Thinnest convex piece kept (m): 1.5 m/s crosses 3 mm in one 480 Hz substep; thinner pieces went NaN.
MIN_PIECE_THICKNESS_M = 0.003

#: The fewest pieces the thickness rule merges down to.
MIN_DECOMPOSITION_PIECES = 4

#: Smallest convex piece Newton keeps from a ``convexDecomposition`` (mesh units, m^3: 1 mm^3).
NEWTON_MIN_PIECE_VOLUME = 1e-9

#: Surface samples of the per-component hull test in :func:`merge_pieces`.
COMPONENT_CONCAVITY_SAMPLES = 4000

#: Salt of the disk-cache key; change it when the cached pieces' meaning changes.
CACHE_VERSION = b"coacd-v5"

#: The CoACD settings Newton's importer passes besides ``threshold`` and ``max_convex_hull``
#: (``ModelBuilder.approximate_meshes``). :func:`importer_requests` predicts its calls from them; a missed prediction
#: only costs a serial child build.
NEWTON_COACD_SETTINGS = dict(mcts_nodes=20, mcts_iterations=5, mcts_max_depth=1, merge=False)

#: Pieces built or read in this process, by cache key (the pool's results when no cache directory is writable).
_PIECES: dict = {}

#: Metres per mesh unit of the components the importer is decomposing now, by :func:`geometry_key` (set around each
#: ``approximate_meshes`` call by :func:`install_importer`; Newton passes the mesh in its own units).
_SCALES: dict = {}


def child_run(mesh, cap: int, settings: dict) -> list:
    "CoACD of ``mesh`` with at most ``cap`` pieces and ``settings`` in a fresh one-thread child process (simulator image)."
    from realm.sim.colliders.coacd_run import run_coacd

    return run_coacd(mesh, cap, settings)


def _child(mesh, kwargs: dict) -> list:
    "One CoACD call as Newton makes it (``coacd.run_coacd(mesh, **kwargs)``), in a child process."
    settings = {k: v for k, v in kwargs.items() if k != "max_convex_hull"}
    return [(np.asarray(v, float), np.asarray(f, int)) for v, f in
            child_run(mesh, int(kwargs.get("max_convex_hull", -1)), settings)]


def filtered_request(mesh, kwargs: dict, mode: str | None = None, depth: float | None = None, scale=None):
    """(cache key or None, compute) of one importer CoACD call under the collider rules ``mode``.

    ``auto``: the component's hull when it follows the component within the Newton depth in metres (``scale``: metres
    per mesh unit, per axis), else capped CoACD pieces (:func:`capped_pieces`), cached by key. ``legacy``: CoACD as
    called, slivers dropped. ``off``: CoACD as called. Every CoACD call runs in a child process."""
    mode = collider_rules_mode() if mode is None else mode
    if mode == "off":
        return None, lambda: _child(mesh, kwargs)
    if mode != "auto":
        return None, lambda: [p for p in _child(mesh, kwargs) if piece_volume(*p) >= NEWTON_MIN_PIECE_VOLUME]
    depth = precise_min_depth("newton") if depth is None else depth
    scale = _SCALES.get(geometry_key(mesh), (1.0, 1.0, 1.0)) if scale is None else scale
    hull = component_hull(mesh, depth, scale)
    if hull is not None:
        # A flat component's hull has no volume and MuJoCo refuses it.
        return None, lambda: [hull] if piece_volume(*hull) >= NEWTON_MIN_PIECE_VOLUME else []
    kwargs = dict(kwargs, merge=True, max_convex_hull=decomposition_cap(kwargs.get("max_convex_hull")))

    def compute():
        return capped_pieces(lambda m, cap: _child(m, dict(kwargs, max_convex_hull=cap)), mesh, kwargs["max_convex_hull"])

    # A depth other than 15 mm keys its own cache entries.
    extra = () if depth == PRECISE_MIN_DEPTH_M else (("realm_component_depth", depth),)
    return cache_key(mesh, extra, kwargs), compute


def geometry_key(mesh) -> str:
    "sha1 of a component's vertices (float64) and triangles (int64): which component a scale belongs to."
    return hashlib.sha1(np.ascontiguousarray(mesh.vertices, np.float64).tobytes()
                        + np.ascontiguousarray(np.asarray(mesh.indices).reshape(-1), np.int64).tobytes()).hexdigest()


def cache_key(mesh, args, kwargs) -> str | None:
    "Cache key of a component (``.vertices``, ``.indices``) with these settings; None for an empty mesh."
    vertices = np.ascontiguousarray(getattr(mesh, "vertices", np.zeros((0, 3))), np.float64)
    faces = np.ascontiguousarray(getattr(mesh, "indices", np.zeros((0, 3))), np.int64)
    if not vertices.size:
        return None
    return hashlib.sha1(vertices.tobytes() + faces.tobytes() + repr((args, sorted(kwargs.items()))).encode()
                        + CACHE_VERSION).hexdigest()


def run_filtered(mesh, *args, **kwargs) -> list:
    """``coacd.run_coacd`` as Newton's importer sees it under REALM (:func:`install_importer`)."""
    if args:
        raise TypeError("Newton's importer passes CoACD settings as keywords only")
    key, compute = filtered_request(mesh, kwargs)
    if key is None:
        return compute()
    # Slivers CoACD returns are dropped after the cache.
    return [part for part in _cached_pieces(key, compute) if piece_volume(*part) >= NEWTON_MIN_PIECE_VOLUME]


def importer_requests(builder, shape_indices, remeshing_kwargs: dict, split) -> list:
    """[(shape, component, kwargs, metres per mesh unit)] the importer's CoACD calls for ``shape_indices``
    (``approximate_meshes(method="coacd")``): each shape's mesh split by Newton's ``split`` (``split_mesh_components``),
    with Newton's settings (:data:`NEWTON_COACD_SETTINGS`) and the shape's scale (``shape_scale``)."""
    out = []
    threshold = builder.default_mesh_approximation_cfg.coacd_threshold
    for shape in shape_indices:
        mesh = builder.shape_source[shape]
        if mesh is None:
            continue
        kwargs = dict(NEWTON_COACD_SETTINGS, threshold=threshold, max_convex_hull=getattr(mesh, "maxhullvert", -1))
        kwargs.update(remeshing_kwargs or {})
        scale = tuple(float(x) for x in builder.shape_scale[shape])
        for vertices, faces in split(mesh):
            out.append((shape, SimpleNamespace(vertices=np.asarray(vertices), indices=np.asarray(faces)), kwargs, scale))
    return out


def scale_groups(requests, depth: float | None = None) -> list:
    """[(shapes, {geometry key: scale})]: the ``approximate_meshes`` calls that give every shape its own hull test in
    metres. Newton decomposes a mesh once per call whatever the shapes' scales, so one call (all shapes, in order)
    unless some component's hull test differs between the scales it appears at; then one call per scale, in the
    order the scales first appear."""
    depth = precise_min_depth("newton") if depth is None else depth
    decisions, by_scale = {}, {}
    for shape, mesh, _, scale in requests:
        key = geometry_key(mesh)
        decisions.setdefault(key, set()).add(component_hull(mesh, depth, scale) is not None)
        group = by_scale.setdefault(scale, ([], {}))
        if shape not in group[0]:
            group[0].append(shape)
        group[1][key] = scale
    if all(len(d) == 1 for d in decisions.values()):
        shapes = list(dict.fromkeys(shape for shape, *_ in requests))
        return [(shapes, {k: v for _, scales in by_scale.values() for k, v in scales.items()})]
    return list(by_scale.values())


def pool_map(computes, workers: int | None = None) -> list:
    """[compute() for compute in computes], at most ``workers`` (default :func:`coacd_workers`) at a time; results
    in the order given, whatever the completion order. Each CoACD call is its own one-thread child process."""
    computes = list(computes)
    workers = max(1, min(coacd_workers() if workers is None else workers, len(computes) or 1))
    if workers == 1:
        return [compute() for compute in computes]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda compute: compute(), computes))


def prefetch(requests, workers: int | None = None) -> dict:
    """Build the CoACD pieces of the importer calls ``requests`` (:func:`importer_requests` rows) that are neither in
    this process nor in the cache, in a pool (:func:`pool_map`, by key order), and store them by key. Components
    whose hull follows them in metres need no CoACD. Prints one line; returns counts."""
    started = time.perf_counter()
    todo, known, hulls = {}, 0, 0
    for _, mesh, kwargs, scale in requests:
        key, compute = filtered_request(mesh, kwargs, mode="auto", scale=scale)
        if key is None:
            hulls += 1
        elif key in todo:
            continue
        elif _lookup(key) is not None:
            known += 1
        else:
            todo[key] = compute
    keys = sorted(todo)
    workers = max(1, min(coacd_workers() if workers is None else workers, len(keys) or 1))
    for key, pieces in zip(keys, pool_map([todo[k] for k in keys], workers)):
        _store(key, pieces)
    counts = dict(components=known + len(keys), cached=known, built=len(keys), hulls=hulls, workers=workers,
                  seconds=round(time.perf_counter() - started, 1))
    if keys:
        print(f"coacd: {counts['components']} components, {known} cached, {len(keys)} built by {workers} one-thread "
              f"child processes in {counts['seconds']} s ({hulls} kept as hulls)", flush=True)
    return counts


def _cache_path(key: str):
    root = collider_cache_dir()
    return os.path.join(root, f"coacd_{key}.npz") if root else None


def _lookup(key: str):
    "Pieces under ``key``: this process's, else the cache's; None when neither has them."
    if key in _PIECES:
        return _PIECES[key]
    path = _cache_path(key)
    if path is None:
        return None
    try:
        with np.load(path) as data:
            pieces = [(data[f"v{i}"], data[f"f{i}"]) for i in range(int(data["count"]))]
    except (OSError, KeyError, ValueError):
        return None
    _PIECES[key] = pieces
    return pieces


def _store(key: str, pieces) -> None:
    "Keep ``pieces`` under ``key`` in this process and, when writable, in the cache (atomically)."
    _PIECES[key] = pieces
    path = _cache_path(key)
    if path is None:
        return
    try:
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, count=len(pieces), **{f"v{i}": np.asarray(v) for i, (v, _) in enumerate(pieces)},
                 **{f"f{i}": np.asarray(f) for i, (_, f) in enumerate(pieces)})
        os.replace(tmp, path)
    except OSError:
        pass


def _cached_pieces(key: str, compute):
    "Pieces under ``key`` (:func:`_lookup`), else ``compute()``, stored."
    pieces = _lookup(key)
    if pieces is None:
        print(f"coacd: component {key[:12]} built serially (not predicted for the pool)", flush=True)
        pieces = compute()
        _store(key, pieces)
    return pieces


def piece_volume(vertices, faces) -> float:
    "Volume of a closed piece (m^3): the absolute sum of its triangles' signed tetrahedra about the origin."
    v, f = np.asarray(vertices, float), np.asarray(faces, int).reshape(-1, 3)
    return abs(float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum())) / 6.0


def decomposition_cap(requested) -> int:
    "The CoACD piece cap REALM runs with: ``requested`` (``max_convex_hull``) capped at MAX_DECOMPOSITION_PIECES."
    cap = int(requested or -1)
    return min(cap, MAX_DECOMPOSITION_PIECES) if cap > 0 else MAX_DECOMPOSITION_PIECES


def component_hull(mesh, depth: float, scale=(1.0, 1.0, 1.0)):
    """(vertices, triangles) of the hull of component ``mesh`` (its own units) when it follows the component within
    ``depth`` metres (``scale``: metres per unit, per axis; :func:`concavity_depth`, 4000 samples), else None."""
    v, f = (np.asarray(getattr(mesh, k), float) for k in ("vertices", "indices"))
    if len(v) < 4:
        return None
    metres = v.reshape(-1, 3) * np.asarray(scale, float).reshape(1, 3)
    if concavity_depth(metres, f.reshape(-1, 3).astype(int), samples=COMPONENT_CONCAVITY_SAMPLES) > depth:
        return None
    hull = hull_mesh(v)
    return None if hull is None else (hull[0], hull[1])


def capped_pieces(run, mesh, cap: int, min_thickness: float = MIN_PIECE_THICKNESS_M,
                  min_pieces: int = MIN_DECOMPOSITION_PIECES, min_volume: float = NEWTON_MIN_PIECE_VOLUME) -> list:
    """CoACD pieces of ``mesh`` (``run(mesh, cap)``), slivers dropped, the cap halved while a piece is thinner than
    ``min_thickness`` (never below ``min_pieces``)."""
    while True:
        out = [part for part in run(mesh, cap) if piece_volume(*part) >= min_volume]
        if not out or min(piece_thickness(p) for p, _ in out) >= min_thickness or cap <= min_pieces:
            return out
        cap //= 2


def merge_pieces(run, mesh, cap: int, depth: float, min_thickness: float = MIN_PIECE_THICKNESS_M,
                 min_pieces: int = MIN_DECOMPOSITION_PIECES, min_volume: float = NEWTON_MIN_PIECE_VOLUME) -> list:
    """[(vertices, faces)] component ``mesh`` (in metres) collides as: its hull (:func:`component_hull`), else capped
    CoACD pieces (:func:`capped_pieces`)."""
    hull = component_hull(mesh, depth)
    if hull is not None:
        return [hull]
    return capped_pieces(run, mesh, cap, min_thickness, min_pieces, min_volume)


#: Salt of the support key; change it when the support pieces' meaning or file format changes.
SUPPORT_CACHE_VERSION = "support-v2"

#: Shipped derived colliders: ``support_<key>.npz`` per shipped support (``tooling/physics/derive_support_colliders.py``)
#: and ``supports.json``, what each was derived from. A build loads a file whose key matches; anything else is built.
SUPPORT_DERIVED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "derived")

#: Decimals of the world scale a support is decomposed at: CoACD's pieces change with the input's last bits, and the
#: composed scale carries float noise (a float or double scale op, the env's placement) at about 1e-7.
SUPPORT_SCALE_DECIMALS = 6


def support_frame(raw_points, world_scale):
    """(points in metres, frame scale) a support collider is decomposed in: its authored points times its world scale
    rounded to ``SUPPORT_SCALE_DECIMALS``, so every composition of the same asset and scale gives the same bits."""
    scale = np.round(np.asarray(world_scale, float).reshape(3), SUPPORT_SCALE_DECIMALS)
    return np.asarray(raw_points, float).reshape(-1, 3) * scale, scale


def support_hash(pieces) -> str:
    "sha256 (first 16 hex) of the fitted pieces' vertices (float64, in order): one support build's identity."
    return hashlib.sha256(b"".join(np.ascontiguousarray(v, np.float64).tobytes() for v, _ in pieces)).hexdigest()[:16]


def geometry_digest(mesh) -> str:
    "sha256 of a support collider's geometry as decomposed (``support_frame`` points, float64; triangles, int64)."
    return hashlib.sha256(np.ascontiguousarray(mesh.vertices, np.float64).tobytes()
                          + np.ascontiguousarray(np.asarray(mesh.indices).reshape(-1), np.int64).tobytes()).hexdigest()


def support_params(rule: dict, depth: float, frame_scale) -> dict:
    """Every parameter that shapes a support's pieces: the definition's ``support`` rule without the package name, the
    concavity depth, the sliver volume, the frame the engine cooks the pieces in, the format version."""
    return dict({k: v for k, v in rule.items() if k != "package"}, depth=float(depth),
                frame_scale=[round(float(s), 12) for s in frame_scale],
                min_piece_volume=NEWTON_MIN_PIECE_VOLUME, version=SUPPORT_CACHE_VERSION)


def support_key(mesh, rule: dict, depth: float, frame_scale=(1.0, 1.0, 1.0)) -> str:
    "Key of a support's pieces (shipped file and cache): sha256 of :func:`geometry_digest` and :func:`support_params`."
    params = json.dumps(support_params(rule, depth, frame_scale), sort_keys=True)
    return hashlib.sha256((geometry_digest(mesh) + params).encode()).hexdigest()


def support_decomposition(run, mesh, rule: dict, depth: float | None = None, frame_scale=(1.0, 1.0, 1.0)) -> list:
    """[(full piece, [fitted pieces])] a robot support's mesh collider (``mesh.vertices`` / ``mesh.indices``, its own
    frame, metres) collides as on both engines. ``rule`` is the robot definition's ``support``.

    Each connected component is decomposed as Newton does (:func:`merge_pieces`, with the rule's ``decomposition``
    settings), pieces under ``NEWTON_MIN_PIECE_VOLUME`` are dropped, and each piece is :func:`fit_hull`-ed to the
    rule's limits (PhysX's GPU convex limits: 64 vertices, 64 faces, extent ratio 100)."""
    depth = precise_min_depth("newton") if depth is None else depth
    settings = rule["decomposition"]
    components = [SimpleNamespace(vertices=vertices, indices=faces.reshape(-1))
                  for vertices, faces in mesh_components(mesh.vertices, np.asarray(mesh.indices).reshape(-1, 3))]
    # One component per pool slot (each CoACD call its own one-thread child); results in component order.
    decomposed = pool_map([lambda c=c: merge_pieces(lambda m, cap: run(m, cap, settings), c,
                                                    int(settings["max_pieces"]), depth) for c in components])
    out = []
    for pieces in decomposed:
        for v, f in pieces:
            if piece_volume(v, f) >= NEWTON_MIN_PIECE_VOLUME:
                v = np.asarray(v, float)
                out.append((compact_hull((v, np.asarray(f, int))),
                            fit_hull(v, rule["hull_tolerance_m"], rule, frame_scale)))
    return out


def save_support(path: str, groups) -> None:
    "Write a support's fitted pieces (and each one's source piece) as ``path`` (npz, compressed), atomically."
    fitted = [piece for _, pieces in groups for piece in pieces]
    arrays = dict(count=len(fitted), source=np.repeat(np.arange(len(groups)), [len(p) for _, p in groups]))
    for j, (v, f) in enumerate(fitted):
        arrays.update({f"v{j}": np.asarray(v, np.float64), f"f{j}": np.asarray(f, np.int32)})
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_support(path: str):
    "(fitted pieces [(vertices, triangles)], each one's source piece) from :func:`save_support`, or None."
    try:
        with np.load(path) as data:
            return [(data[f"v{j}"], data[f"f{j}"].astype(int)) for j in range(int(data["count"]))], data["source"]
    except (OSError, KeyError, ValueError):
        return None


def support_hulls(run, mesh, rule: dict, depth: float | None = None, frame_scale=(1.0, 1.0, 1.0)):
    """(fitted pieces, where they came from) of a robot support's mesh collider (:func:`support_decomposition`).

    By :func:`support_key`: the shipped derived file (``SUPPORT_DERIVED_DIR``, "shipped"), else the collider cache
    ("cached"), else built by ``run`` and cached ("built")."""
    depth = precise_min_depth("newton") if depth is None else depth
    name = f"support_{support_key(mesh, rule, depth, frame_scale)}.npz"
    root = collider_cache_dir()
    for source, folder in (("shipped", SUPPORT_DERIVED_DIR), ("cached", root)):
        loaded = load_support(os.path.join(folder, name)) if folder else None
        if loaded is not None:
            return loaded[0], source
    groups = support_decomposition(run, mesh, rule, depth, frame_scale)
    if root:
        with contextlib.suppress(OSError):
            save_support(os.path.join(root, name), groups)
    return [piece for _, pieces in groups for piece in pieces], "built"


def install_importer() -> None:
    """Route Newton's importer through REALM's CoACD (once per Newton process): ``coacd.run_coacd`` becomes
    :func:`run_filtered`, and ``ModelBuilder.approximate_meshes(method="coacd")`` first prebuilds the batch's
    components in the pool (:func:`prefetch`). Hull tests are in metres at each shape's scale; a batch is split by scale
    only when a component's test differs between scales (:func:`scale_groups`)."""
    import coacd
    import newton
    from newton._src.utils.mesh import split_mesh_components

    if not getattr(coacd.run_coacd, "_realm_filtered", False):
        run_filtered._realm_filtered = True
        coacd.run_coacd = run_filtered
    approximate = newton.ModelBuilder.approximate_meshes
    if getattr(approximate, "_realm_prefetch", False):
        return

    # Newton's signature (builder.py:8248): the named options are not CoACD settings, the rest (remeshing_kwargs) are.
    def approximate_meshes(self, method="convex_hull", shape_indices=None, raise_on_failure=False,
                           keep_visual_shapes=False, **remeshing_kwargs):
        options = dict(raise_on_failure=raise_on_failure, keep_visual_shapes=keep_visual_shapes, **remeshing_kwargs)
        if method != "coacd" or shape_indices is None or collider_rules_mode() != "auto":
            return approximate(self, method, shape_indices, **options)
        requests = importer_requests(self, shape_indices, remeshing_kwargs, split_mesh_components)
        prefetch(requests)
        done = set()
        for shapes, scales in scale_groups(requests):
            _SCALES.clear()
            _SCALES.update(scales)
            try:
                done |= set(approximate(self, method, shapes, **options) or ())
            finally:
                _SCALES.clear()
        return done

    approximate_meshes._realm_prefetch = True
    newton.ModelBuilder.approximate_meshes = approximate_meshes
