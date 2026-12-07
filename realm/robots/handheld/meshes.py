"""Device meshes the vendors ship with their URDFs (STL, binary or ASCII; Wavefront OBJ), read into vertices and
triangles so the pair's USD (``realm.sim.handheld_usd``) can author them inline. Host-only numpy; a USD mesh file is
referenced instead, never read here. Meshes are read from the device's ``mesh_root`` on the host that runs, never
copied into the tree.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

USD_SUFFIXES = (".usd", ".usda", ".usdc")
READ_SUFFIXES = (".stl", ".obj")


def read_stl(path) -> tuple:
    "(vertices (V, 3), triangles (F, 3)) of an STL file, binary or ASCII; vertices are not merged."
    data = Path(path).read_bytes()
    if len(data) >= 84:
        count = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * count == len(data):     # binary: 50 bytes per facet
            facets = np.frombuffer(data, dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)),
                                                         ("attr", "<u2")]), count=count, offset=84)
            vertices = facets["v"].reshape(-1, 3).astype(np.float64)
            return vertices, np.arange(len(vertices)).reshape(-1, 3)
    text = data.decode("ascii", errors="replace")
    vertices = [[float(v) for v in line.split()[1:4]] for line in text.splitlines()
                if line.strip().startswith("vertex")]
    if not vertices or len(vertices) % 3:
        raise ValueError(f"{path}: not an STL file (binary size or ASCII vertex count does not match)")
    vertices = np.asarray(vertices, np.float64)
    return vertices, np.arange(len(vertices)).reshape(-1, 3)


def read_obj(path) -> tuple:
    "(vertices, triangles) of a Wavefront OBJ (``v`` and ``f`` lines; polygons fanned into triangles)."
    vertices, faces = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            index = [int(p.split("/")[0]) for p in parts[1:]]
            index = [i - 1 if i > 0 else len(vertices) + i for i in index]
            faces += [[index[0], index[k], index[k + 1]] for k in range(1, len(index) - 1)]
    if not vertices or not faces:
        raise ValueError(f"{path}: no vertices or faces")
    return np.asarray(vertices, np.float64), np.asarray(faces, np.int64)


def read_mesh(path) -> tuple:
    "(vertices, triangles) of an STL or OBJ mesh file."
    suffix = Path(path).suffix.lower()
    if suffix == ".stl":
        return read_stl(path)
    if suffix == ".obj":
        return read_obj(path)
    raise ValueError(f"{path}: a mesh is USD ({USD_SUFFIXES}, referenced) or {READ_SUFFIXES} (read)")


def bounds(vertices, scale=(1.0, 1.0, 1.0)) -> tuple:
    "(lower, upper) of a mesh's scaled vertices: what a spec's mesh ``size`` should hold."
    v = np.asarray(vertices, float) * np.asarray(scale, float)
    return v.min(axis=0), v.max(axis=0)
