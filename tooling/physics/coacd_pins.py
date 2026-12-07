"""Pinned CoACD pieces of every object Newton decomposes: an alarm when a CoACD build, library or parameter change
moves a hull. Newton's task-object pieces are generated once per collider cache and reused, never committed
(decided 2026-11-22); ``tests/golden/coacd_pins.json`` holds one digest per component so that a change shows.

    python -m tooling.physics.coacd_pins                          # fast: the collider cache against the pins
    python -m tooling.physics.coacd_pins --census                 # + which components the plans send through CoACD
    python -m tooling.physics.coacd_pins --census --rebuild       # full: build every one cold, check (container)
    python -m tooling.physics.coacd_pins --census --rebuild --write   # re-pin after a reviewed change

Fast (numpy): every pinned component found in the collider cache (``--cache``, default ``$REALM_COLLIDER_CACHE``)
must have its pinned pieces; the parameters that shape them must equal the pinned ones. ``tests/test_coacd_pins.py``
runs this in ``make check``.

``--census`` (pxr, newton, warp on CPU, the asset roots; the simulator image has them): every object the plans spawn
on Newton (every twin task x kind x seed 0 / 1234 / 2026 on DROID, every built object-list row at its native size), composed as the spawners compose it, REALM's Newton collider rules
applied, read by Newton's own USD importer with REALM's prediction of its CoACD calls
(:func:`realm.sim.colliders.newton_coacd.importer_requests`); a component whose hull test fails in metres at its
shape's scale is a CoACD component, under its cache key. Reports components that are not pinned or no longer used.
Building object wrappers goes to the wrapper cache as a run does. ``--rebuild`` (CoACD): builds every component in a
fresh temporary cache with REALM's pool (one-thread child processes, ``REALM_COLLIDER_COACD_WORKERS``), about 7 min
on 8 CPUs, instead of reading the existing cache. ``--write`` replaces the pins with what was read or built (every
component must have pieces).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: The committed pins.
PINS_PATH = PROJECT_ROOT / "tests" / "golden" / "coacd_pins.json"

#: Plan seeds of the census: the matrix's.
SEEDS = (0, 1234, 2026)

#: Rollouts per DROID wave: the evaluation's (structural kinds plan one per wave).
WAVE = 8

#: What to do when a check fails; every failure message ends with it.
REPIN = ("A CoACD build, library or parameter change moved Newton's object colliders. Review the change "
         "(wiki/Containers.md#coacd-pins), then re-pin in the simulator image: scripts/run_apptainer.sh python -m "
         "tooling.physics.coacd_pins --census --rebuild --write")


def parameters() -> dict:
    "Every REALM setting that shapes a cached component's pieces (the cache key holds the CoACD call's settings only)."
    from realm.sim.colliders import ladder
    from realm.sim.colliders import newton_coacd as nc

    return dict(cache_version=nc.CACHE_VERSION.decode(), coacd_settings=dict(sorted(nc.NEWTON_COACD_SETTINGS.items())),
                max_pieces=ladder.MAX_DECOMPOSITION_PIECES, min_pieces=nc.MIN_DECOMPOSITION_PIECES,
                min_piece_thickness_m=nc.MIN_PIECE_THICKNESS_M, min_piece_volume=nc.NEWTON_MIN_PIECE_VOLUME,
                newton_depth_m=ladder.NEWTON_PRECISE_MIN_DEPTH_M, concavity_samples=nc.COMPONENT_CONCAVITY_SAMPLES)


def coacd_version():
    "The installed CoACD's version, or None where it is not installed (the host)."
    from importlib import metadata

    try:
        return metadata.version("coacd")
    except metadata.PackageNotFoundError:
        return None


def pieces_digest(pieces) -> str:
    "sha256 of a component's pieces, in order: each piece's vertices (float64) and triangles (int64)."
    h = hashlib.sha256()
    for v, f in pieces:
        h.update(np.ascontiguousarray(v, np.float64).tobytes())
        h.update(np.ascontiguousarray(np.asarray(f).reshape(-1), np.int64).tobytes())
    return h.hexdigest()


def load_pins(path=PINS_PATH) -> dict:
    return json.loads(Path(path).read_text())


def read_cached(root, key: str):
    "Pieces REALM's cache holds under ``key`` (``coacd_<key>.npz``), or None."
    path = os.path.join(str(root), f"coacd_{key}.npz")
    try:
        with np.load(path) as data:
            return [(data[f"v{i}"], data[f"f{i}"]) for i in range(int(data["count"]))]
    except (OSError, KeyError, ValueError):
        return None


def parameter_problems(pins: dict, current: dict | None = None) -> list:
    "One line per pinned parameter that differs from REALM's current value."
    current = parameters() if current is None else current
    pinned = pins.get("parameters", {})
    return [f"parameter {k}: pinned {pinned.get(k)!r}, now {current.get(k)!r}"
            for k in sorted(set(pinned) | set(current)) if pinned.get(k) != current.get(k)]


def check_pieces(pins: dict, pieces_of) -> dict:
    """{"matched": [...], "missing": [...], "changed": [lines]} of every pinned component; ``pieces_of(key)`` gives its
    pieces or None (not built)."""
    out = dict(matched=[], missing=[], changed=[])
    for key, row in sorted(pins.get("components", {}).items()):
        pieces = pieces_of(key)
        if pieces is None:
            out["missing"].append(key)
            continue
        digest = pieces_digest(pieces)
        if digest == row["digest"] and len(pieces) == row["pieces"]:
            out["matched"].append(key)
        else:
            out["changed"].append(f"{row.get('object', '?')} {key[:12]}: pinned {row['pieces']} pieces "
                                  f"{row['digest'][:12]}, now {len(pieces)} pieces {digest[:12]}")
    return out


def pin_table(components: dict, pieces_of, version=None, partial: bool = False) -> dict:
    """Pins of ``components`` ({key: object label}) from ``pieces_of(key)``. Every component must have pieces, unless
    ``partial``: those without are listed under ``unbuilt`` (known, not pinned yet)."""
    rows, unbuilt = {}, {}
    for key, label in sorted(components.items()):
        pieces = pieces_of(key)
        if pieces is None:
            if not partial:
                raise SystemExit(f"coacd_pins: no pieces for {label} {key[:12]}: build them (--rebuild) before --write")
            unbuilt[key] = label
            continue
        rows[key] = dict(object=label, pieces=len(pieces), digest=pieces_digest(pieces))
    return dict(about="CoACD pieces of every component Newton's importer decomposes, by cache key; "
                      "regenerate with python -m tooling.physics.coacd_pins --census --rebuild --write",
                coacd=version, parameters=parameters(), components=rows, unbuilt=unbuilt)


# ------------------------------------------------------------------------------------------------
# Census (pxr, newton): which components the plans send through CoACD, under which cache key.
# ------------------------------------------------------------------------------------------------
def _add(items, usd, scale, static):
    "One spawn item, labelled by its asset: a wrapper's directory (``<asset>/model.usda``), else the file's name."
    scale = tuple(round(float(s), 6) for s in scale)
    path = Path(usd)
    items.setdefault((usd, scale, static), path.parent.name if path.stem == "model" else path.stem)


def _refused(plan) -> bool:
    "A cell the planner refuses by declaration (not a failure)."
    return isinstance(plan, str) and (plan == "declared refusal" or plan.startswith("UnsupportedCell"))


def twin_cells(seeds=SEEDS, tasks=None, kinds=None):
    """Yield (task, kind, seed, ScenePlan or reason) for every active twin task x kind x seed on DROID."""
    from realm.config.shared import COMPATIBILITY_MATRIX, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.planner import build_plan, load_task_config
    from tooling.common import twin_config
    from tooling.gallery import cells

    for task in tasks or cells.tasks()[0]:
        cfg = twin_config(task)
        task_type = load_task_config(cfg)["task_type"]
        for kind in kinds or cells.kinds():
            if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()) or (
                    kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]):
                yield task, kind, None, "declared refusal"
                continue
            for seed in seeds:
                plan = None
                for n in (WAVE, 1):
                    try:
                        plan = build_plan(cfg, kind, n, np.random.default_rng(seed), seed=seed, run_ids=list(range(n)))
                        break
                    except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
                        plan = f"{type(exc).__name__}: {exc}"
                yield task, kind, seed, plan


def spawn_items(seeds=SEEDS) -> tuple:
    """({(usd, scale, static): asset label}, refused cells, [failures]) of every object the plans spawn: twin plans on DROID
    and every built object-list row at its native size."""
    from realm.assets.catalog import Catalog
    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built
    from realm.sim.object_usd import usd_path_of
    from realm.sim.wrapper_usd import wrapper_file

    items, failures, refused = {}, [], 0
    catalog, reg = Catalog.load(), registry()
    for task, kind, seed, plan in twin_cells(seeds):
        if _refused(plan):
            refused += 1
        elif not hasattr(plan, "env_specs"):
            failures.append(f"twin {task} {kind} {seed}: {plan}")
        else:
            for obj in (o for spec in plan.env_specs for o in spec.objects if o.kind != "primitive"):
                _add(items, usd_path_of(obj, catalog), obj.scale, bool(obj.fixed_base and not obj.is_articulated))
    for key, row in sorted(reg.items()):
        if is_built(row):
            _add(items, wrapper_file(key, row), (1.0, 1.0, 1.0), False)
    return items, refused, failures


def _stage(usd, scale):
    "The asset referenced at ``/World/obj`` with its spawn scale and Newton's SimReady variants, as the spawners do."
    from pxr import Gf, Usd, UsdGeom

    from realm.sim.spawn_rules import SIMREADY_VARIANTS, carries_simready_variants

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    obj = UsdGeom.Xform.Define(stage, "/World/obj")
    obj.GetPrim().GetReferences().AddReference(usd)
    if any(abs(s - 1.0) > 1e-9 for s in scale):
        obj.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*scale))
    for p in Usd.PrimRange(obj.GetPrim()):
        if carries_simready_variants(p.GetVariantSets().GetNames(), "newton"):
            for name, choice in SIMREADY_VARIANTS["newton"].items():
                p.GetVariantSets().GetVariantSet(name).SetVariantSelection(choice)
    return stage, obj.GetPrim()


def importer_components(usd: str, scale, static: bool) -> list:
    """[(cache key, vertices, faces, kwargs, shape scale)] of the CoACD calls Newton's importer makes for one spawned object under
    REALM's route (a component kept as its hull has no key and is left out)."""
    import newton
    from newton._src.utils.mesh import split_mesh_components

    from realm.sim import colliders as C
    from realm.sim.colliders import newton_coacd as nc

    stage, prim = _stage(usd, scale)
    C.apply_collider_rules(prim, engine="newton", static=static or None)
    if not any((p.GetAttribute("physics:approximation").Get() if p.GetAttribute("physics:approximation") else None)
               == "convexDecomposition" for p in C.mesh_colliders(prim)):
        return []
    stage.SetDefaultPrim(prim)
    calls = []

    def record(self, method="convex_hull", shape_indices=None, raise_on_failure=False, keep_visual_shapes=False,
               **remeshing_kwargs):
        if method == "coacd" and shape_indices is not None:
            calls.extend(nc.importer_requests(self, shape_indices, remeshing_kwargs, split_mesh_components))
        return set()

    with tempfile.TemporaryDirectory(prefix="realm-coacd-pins-") as tmp:
        flat = os.path.join(tmp, "obj.usda")
        stage.Flatten().Export(flat)
        original = newton.ModelBuilder.approximate_meshes
        newton.ModelBuilder.approximate_meshes = record
        try:
            newton.ModelBuilder().add_usd(flat)
        finally:
            newton.ModelBuilder.approximate_meshes = original
    out = []
    for _, mesh, kwargs, shape_scale in calls:
        key, _ = nc.filtered_request(mesh, kwargs, mode="auto", scale=shape_scale)
        if key is not None:
            out.append((key, np.asarray(mesh.vertices, float), np.asarray(mesh.indices), kwargs, shape_scale))
    return out


def _census_one(item):
    (usd, scale, static), label = item
    try:
        return label, importer_components(usd, scale, static), None
    except Exception as exc:  # noqa: BLE001 - reported per object, never silently dropped
        return label, [], f"{label} ({usd}): {type(exc).__name__}: {exc}"[:400]


def census(jobs: int, seeds=SEEDS) -> tuple:
    """({key: (label, vertices, faces, kwargs, shape scale)}, [problems]) of every CoACD component the plans' objects send."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    items, refused, problems = spawn_items(seeds)
    print(f"coacd_pins: {len(items)} spawn items; {refused} cells refused by declaration, {len(problems)} failed",
          flush=True)
    components = {}
    with ProcessPoolExecutor(max(1, jobs)) as pool:
        for label, rows, error in pool.map(_census_one, sorted(items.items()), chunksize=1):
            if error:
                problems.append(error)
            for key, *row in rows:
                components.setdefault(key, (label, *row))
    return components, problems


def rebuild(components: dict, root: str) -> dict:
    """Build every census component into the empty cache ``root`` as Newton's importer does
    (:func:`realm.sim.colliders.newton_coacd.prefetch`: REALM's pool of one-thread child processes); its counts."""
    from types import SimpleNamespace

    from realm.sim.colliders import newton_coacd as nc

    os.environ["REALM_COLLIDER_CACHE"] = root
    nc._PIECES.clear()
    requests = [(i, SimpleNamespace(vertices=v, indices=np.asarray(f).reshape(-1)), kwargs, scale)
                for i, (_, v, f, kwargs, scale) in enumerate(components[k] for k in sorted(components))]
    counts = nc.prefetch(requests)
    if counts["hulls"]:
        raise SystemExit(f"coacd_pins: {counts['hulls']} census components passed the hull test on rebuild")
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pins", default=str(PINS_PATH))
    parser.add_argument("--cache", help="collider cache to read (default: REALM_COLLIDER_CACHE or ~/.cache/realm/colliders)")
    parser.add_argument("--census", action="store_true", help="find the components the plans decompose (pxr, newton)")
    parser.add_argument("--rebuild", action="store_true", help="build every census component cold (CoACD)")
    parser.add_argument("--keep", help="with --rebuild: build into this directory (kept) instead of a temporary one")
    parser.add_argument("--write", action="store_true", help="replace the pins with what was read or built")
    parser.add_argument("--partial", action="store_true",
                        help="with --write: pin what the cache holds, list the rest as unbuilt")
    parser.add_argument("--coacd", help="with --write: the CoACD version that built the cache (default: the installed)")
    parser.add_argument("--jobs", type=int, default=8, help="census processes")
    args = parser.parse_args(argv)
    if (args.rebuild or args.write) and not args.census:
        parser.error("--rebuild and --write need --census")
    pins = load_pins(args.pins) if Path(args.pins).exists() else dict(components={})
    failed = False
    for line in parameter_problems(pins):
        print(f"CHANGED {line}")
        failed = True

    components, scratch = None, None
    if args.census:
        found, problems = census(args.jobs)
        components = found
        for line in problems:
            print(f"census: {line}")
        print(f"coacd_pins: {len(found)} CoACD components", flush=True)
    if args.rebuild:
        version = coacd_version()
        if version is None:
            parser.error("--rebuild needs CoACD (the simulator image)")
        if args.keep:
            os.makedirs(args.keep, exist_ok=True)
            root = args.keep
        else:
            scratch = tempfile.TemporaryDirectory(prefix="realm-coacd-pins-")
            root = scratch.name
        rebuild(components, root)
    else:
        from realm.sim.colliders.ladder import collider_cache_dir

        root = args.cache or collider_cache_dir()
    try:
        def pieces_of(key):
            return read_cached(root, key) if root else None

        if args.write:
            table = pin_table({k: v[0] for k, v in components.items()}, pieces_of, args.coacd or coacd_version(),
                              args.partial)
            Path(args.pins).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
            print(f"coacd_pins: wrote {len(table['components'])} components to {args.pins}")
            return 0
        result = check_pieces(pins, pieces_of)
        for line in result["changed"]:
            print(f"CHANGED {line}")
        failed |= bool(result["changed"])
        if components is not None:
            pinned, unbuilt = set(pins.get("components", {})), pins.get("unbuilt", {})
            new = sorted(set(components) - pinned - set(unbuilt))
            gone = sorted(pinned - set(components))
            for key in sorted(set(components) & set(unbuilt)):
                print(f"UNBUILT {unbuilt[key]} {key[:12]} (known, not pinned yet)")
            for key in new:
                print(f"NOT PINNED {components[key][0]} {key[:12]}")
            for key in gone:
                print(f"NOT USED {pins['components'][key].get('object', '?')} {key[:12]}")
            failed |= bool(new or gone)
        version, pinned_version = coacd_version(), pins.get("coacd")
        if version is not None and pinned_version is not None and version != pinned_version:
            print(f"NOTE coacd {version} installed, pins made with {pinned_version}")
        print(f"coacd_pins: {len(result['matched'])} match, {len(result['changed'])} changed, "
              f"{len(result['missing'])} not in {root}")
        if failed:
            print(REPIN)
        return 1 if failed else 0
    finally:
        if scratch is not None:
            scratch.cleanup()


if __name__ == "__main__":
    sys.exit(main())
