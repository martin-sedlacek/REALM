"""Measure which assets are open containers and where their inner floor is: realm/config/objects/top_profiles.yaml.

    uv run --with usd-core python tooling/placement/top_profiles.py            # rewrite the file
    uv run --with usd-core python tooling/placement/top_profiles.py --check    # compare, write nothing
    uv run --with usd-core python tooling/placement/top_profiles.py --show registry/kitchenware_tray_a01

The planner rests objects on a support's bounding-box top, which for an open container is not its floor. Per asset a
plan can name (catalogue packages, registry rows, the packages behind stand-ins) this records, in its own frame at scale
1: ``top`` (a GRID x GRID height map over render mesh and every possible collider), ``basin`` (per-cell water depth)
and ``round``. Assets with enough basin area are containers and get a ``top`` map; ``open_above_scale`` is the scale
below which the collider ladder closes them. Deterministic, byte for byte.
"""
from __future__ import annotations

import argparse
import heapq
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from realm.environments.resting import PROFILES_PATH, profile_key
from realm.common.paths import host_asset_root
from realm.sim.colliders import COARSE_APPROXIMATIONS, PRECISE_MIN_DEPTH_M, concavity_depth, hull_mesh

ASSET_ROOT = host_asset_root(os.environ)
THIRD_PARTY = ASSET_ROOT / "realm/assets/third_party/hf/nvidia__simready-assets"
#: {profile key: logical wrapper path} of the registry stand-ins :func:`assets` lists (its files are built).
LOGICAL = {}

GRID = 24                  # cells per side of the top map
MIN_BASIN_DEPTH_M = 0.005  # a cell this deep (at scale 1) is part of a basin
MIN_BASIN_AREA = 0.10      # basin cells / footprint cells that make an asset a container
ROUND_TOL = 0.03           # plan view inside the inscribed ellipse grown by this fraction
EXTENT_TOL = 0.002         # measured extent vs the catalogue / registry extent (m)


def _mesh_triangles(prim, cache, mpu):
    "(points, (n, 3) triangle indices) of a Mesh prim in metres, the default prim's own transform included."
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get() or [], float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
    index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
    if not len(points) or not len(counts):
        return None, None
    world = (np.c_[points, np.ones(len(points))] @ np.asarray(cache.GetLocalToWorldTransform(prim)))[:, :3] * mpu
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    faces = []
    for k in range(1, int(counts.max()) - 1):          # fan triangulation, one pass per fan step
        sel = counts > k + 1
        faces.append(np.stack([index[start[sel]], index[start[sel] + k], index[start[sel] + k + 1]], axis=1))
    return world, np.concatenate(faces)


def surfaces(usd_path: Path):
    """(render triangles, collider triangles or None, hull scale) of the asset under its default prim, metres.

    Collider: per enabled mesh collider the mesh, or its convex hull where the collider ladder may close it. ``hull scale``:
    the largest scale at which the ladder closes a part (PRECISE_MIN_DEPTH_M / its concavity depth; 0 when none).
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None or not stage.GetDefaultPrim():
        raise RuntimeError(f"{usd_path}: cannot open / no default prim")
    cache = UsdGeom.XformCache()
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    render, collider, hull_scale = [], [], 0.0
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        visible = (img.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
                   and img.ComputeVisibility() != UsdGeom.Tokens.invisible)
        collides = (prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False)
        if not visible and not collides:
            continue
        points, faces = _mesh_triangles(prim, cache, mpu)
        if points is None:
            continue
        if visible:
            render.append(points[faces])
        if collides:
            attr = prim.GetAttribute("physics:approximation")
            approximation = (attr.Get() if attr and attr.HasValue() else None) or "none"
            depth = concavity_depth(points, faces)
            hull = hull_mesh(points) if approximation in COARSE_APPROXIMATIONS or depth <= PRECISE_MIN_DEPTH_M else None
            if hull is not None:
                collider.append(hull[0][hull[1]])
            else:
                collider.append(points[faces])
                if depth > PRECISE_MIN_DEPTH_M:
                    hull_scale = max(hull_scale, PRECISE_MIN_DEPTH_M / depth)
    if not render:
        raise RuntimeError(f"{usd_path}: no render mesh")
    return np.concatenate(render), (np.concatenate(collider) if collider else None), hull_scale


def top_map(tris: np.ndarray, lo, hi, grid: int = GRID) -> np.ndarray:
    """Per footprint cell of the box ``lo``..``hi``, the surface's highest z above lo[2] (0 where empty)."""
    size = np.maximum(hi - lo, 1e-9)
    step = min(size[0], size[1]) / grid / 2
    heights = np.zeros((grid, grid))
    edge = np.max(np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2), axis=1)
    level = np.minimum(np.ceil(edge / step).astype(int) + 1, 400)
    for k in np.unique(level):
        t = tris[level == k]
        a, b = np.meshgrid(np.arange(k + 1) / k, np.arange(k + 1) / k, indexing="ij")
        keep = a + b <= 1 + 1e-9
        a, b = a[keep], b[keep]
        for chunk in np.array_split(t, max(1, len(t) * len(a) // 2_000_000)):
            p = (chunk[:, None, 0] + a[None, :, None] * (chunk[:, None, 1] - chunk[:, None, 0])
                 + b[None, :, None] * (chunk[:, None, 2] - chunk[:, None, 0])).reshape(-1, 3)
            u, v = (p[:, 0] - lo[0]) / size[0] * grid, (p[:, 1] - lo[1]) / size[1] * grid
            inside = (u >= -1e-9) & (u <= grid + 1e-9) & (v >= -1e-9) & (v <= grid + 1e-9)
            i = np.clip(u[inside].astype(int), 0, grid - 1)
            j = np.clip(v[inside].astype(int), 0, grid - 1)
            np.maximum.at(heights, (i, j), p[inside, 2] - lo[2])
    return heights


def basin_depth(heights: np.ndarray) -> np.ndarray:
    """Water each cell holds (priority flood from the border): level reachable without climbing, minus height."""
    n, m = heights.shape
    level = np.full((n, m), np.inf)
    heap = []
    for i in range(n):
        for j in range(m):
            if i in (0, n - 1) or j in (0, m - 1):
                level[i, j] = heights[i, j]
                heapq.heappush(heap, (heights[i, j], i, j))
    while heap:
        h, i, j = heapq.heappop(heap)
        if h > level[i, j]:
            continue
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < m:
                new = max(h, heights[a, b])
                if new < level[a, b]:
                    level[a, b] = new
                    heapq.heappush(heap, (new, a, b))
    return level - heights


def measure(usd_path: Path) -> dict:
    tris, collider, hull_scale = surfaces(usd_path)
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)          # the render box: the frame ObjectSpec.extent is in
    size = hi - lo
    heights = top_map(tris, lo, hi)
    render_floor = heights.copy()
    if collider is not None:                 # never below a collider the asset can spawn with
        heights = np.minimum(np.maximum(heights, top_map(collider, lo, hi)), size[2])
    depth = basin_depth(heights)
    basin = depth >= MIN_BASIN_DEPTH_M
    centre = (lo + hi) / 2
    reach = ((pts[:, 0] - centre[0]) / (size[0] / 2)) ** 2 + ((pts[:, 1] - centre[1]) / (size[1] / 2)) ** 2
    percent = np.minimum(np.ceil(heights / max(size[2], 1e-9) * 100 - 1e-6), 100).astype(int)
    return {"extent": [round(float(v), 4) for v in size], "container": bool(basin.mean() >= MIN_BASIN_AREA),
            "basin_area": round(float(basin.mean()), 3),
            "basin_depth": round(float(depth[basin].max()), 4) if basin.any() else 0.0,
            "floor": round(float(heights[basin].min()), 4) if basin.any() else None,
            "collider_over_render": round(float((heights - render_floor)[basin].max()), 4) if basin.any() else 0.0,
            "hull_scale": round(float(hull_scale), 3), "colliders": collider is not None,
            "round": bool(reach.max() <= (1 + ROUND_TOL) ** 2), "top": percent}


def top_rows(top) -> list:
    "The ``top`` map as text rows, one per cell along x, as the YAML records it."
    return [" ".join(f"{v:3d}" for v in row) for row in top]


def key_of_path(usd_path: str):
    "The profile key of a ``usd``-kind object at ``usd_path`` (None when it is no stand-in or package)."
    return profile_key(SimpleNamespace(kind="usd", asset=None, usd_path=usd_path))


def assets() -> dict:
    """{profile key: (usd path, expected extent or None)} of every asset a plan can name, sorted by key."""
    from realm.assets.catalog import Catalog

    out = {}
    for entry in Catalog.load():
        out[entry.package] = (ASSET_ROOT / "simready" / entry.package / entry.root_usd, entry.extent)
    from realm.assets.registry import registry
    from realm.assets.wrappers import is_built, logical_path
    from realm.sim.wrapper_usd import wrapper_file

    for name, item in registry().items():
        if not is_built(item):  # a row naming its own file (REALM's cabinet)
            continue
        key = key_of_path(str(ASSET_ROOT / "realm" / logical_path(name)))
        out[key] = (Path(wrapper_file(name, item, root=ASSET_ROOT / "realm")), item.get("native_extent"))
        LOGICAL[key] = ASSET_ROOT / "realm" / logical_path(name)
        pkg = item.get("package")
        if pkg and pkg not in out:
            for base in (ASSET_ROOT / "simready", THIRD_PARTY):
                src = base / pkg / "simready_usd" / f"sm_{pkg}_01.usd"
                if src.exists():
                    out[pkg] = (src, None)
                    break
    return dict(sorted(out.items()))


def build(verbose=True) -> dict:
    containers, round_keys, skipped = {}, [], []
    for key, (usd, expected) in assets().items():
        if not usd.exists():
            skipped.append(f"{key}: missing {usd.relative_to(ASSET_ROOT)}")
            continue
        try:
            m = measure(usd)
        except RuntimeError as exc:
            skipped.append(f"{key}: {str(exc).replace(str(usd), str(LOGICAL.get(key, usd))).replace(str(ASSET_ROOT) + '/', '')}")
            continue
        if expected is not None and np.abs(np.asarray(m["extent"]) - np.asarray(expected, float)).max() > EXTENT_TOL:
            skipped.append(f"{key}: measured extent {m['extent']} is not the recorded {[float(v) for v in expected]}")
            continue
        if m["round"]:
            round_keys.append(key)
        if m["container"]:
            containers[key] = {"extent": m["extent"], "floor_m": m["floor"], "basin_depth_m": m["basin_depth"],
                               "basin_area": m["basin_area"], "collider_over_render_m": m["collider_over_render"],
                               "open_above_scale": m["hull_scale"],
                               "top": top_rows(m["top"])}
        if verbose:
            print(f"{key:44s} {'container' if m['container'] else '-':9s} {'round' if m['round'] else '-':5s} "
                  f"basin {m['basin_area']:.2f} depth {m['basin_depth']:.3f} open_above_scale {m['hull_scale']:.2f} "
                  f"collider_over_render {m['collider_over_render']:.4f} {'' if m['colliders'] else 'no-collider-mesh'}", flush=True)
    for line in skipped:
        print("SKIPPED " + line, flush=True)
    return {"grid": GRID, "min_basin_depth_m": MIN_BASIN_DEPTH_M, "min_basin_area": MIN_BASIN_AREA,
            "round_tol": ROUND_TOL, "containers": containers, "round": round_keys, "skipped": skipped}


HEADER = ("# Generated by tooling/placement/top_profiles.py from the render and collider meshes -- rerun it rather\n"
          "# than editing. containers: assets whose top holds a basin; `top` is the highest surface point per\n"
          "#   footprint cell in percent of the bounding-box height (row = cell along the asset's x, entries along\n"
          "#   its y; 0 = empty); below `open_above_scale` the collider ladder closes the asset with one hull.\n"
          "# round: assets whose plan view lies in the ellipse inscribed in their footprint.\n"
          "# skipped: assets that could not be measured; they rest objects on their box top.\n"
          "# Used by realm/environments/resting.py: what an object planned on another one rests on.\n")


def dump(data: dict) -> str:
    return HEADER + yaml.safe_dump(data, sort_keys=False, width=200, default_flow_style=None)


def check_or_write(path: Path, text: str, check: bool, label: str) -> None:
    """Write ``text`` to ``path``; with ``check``, print whether it differs and exit 0 or 1."""
    if check:
        same = path.exists() and path.read_text() == text
        print(f"{label} " + ("unchanged" if same else "DIFFER from " + str(path)))
        raise SystemExit(0 if same else 1)
    path.write_text(text)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the committed file, write nothing")
    ap.add_argument("--show", help="print one asset's measurement (profile key or a USD path) and exit")
    a = ap.parse_args()
    if a.show:
        usd = Path(a.show) if a.show.endswith((".usd", ".usda")) else assets()[a.show][0]
        m = measure(usd)
        print({k: v for k, v in m.items() if k != "top"})
        print("\n".join(top_rows(m["top"])))
        return
    check_or_write(PROFILES_PATH, dump(build()), a.check, "TOP_PROFILES")


if __name__ == "__main__":
    main()
