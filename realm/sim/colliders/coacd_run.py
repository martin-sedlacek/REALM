"""CoACD as REALM runs it (robot supports and every Newton importer call): in a fresh process, on one thread.

CoACD's result depends on its thread count and on the process around it. Four fresh multi-threaded decompositions of
the DROID desk gave 145, 146, 147 and 147 pieces, all different. Single-threaded runs in a plain Python process were
bit-identical (6 of 6), but inside a simulator process the same input and seed gave different pieces from one run to
the next. So :func:`run_coacd` runs each call in a child Python process (``python -m realm.sim.colliders.coacd_run``)
with CoACD's OpenMP runtime held to one thread. Simulator image only (``coacd``); the host imports
:mod:`realm.sim.colliders.newton_coacd` instead.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import glob
import json
import os
import subprocess
import sys
import tempfile

import coacd
import numpy as np


def _openmp():
    "The OpenMP runtime CoACD's extension runs on: the wheel's vendored libgomp, else the system one."
    vendored = sorted(glob.glob(os.path.join(os.path.dirname(os.path.realpath(coacd.__file__)), os.pardir,
                                             "coacd.libs", "libgomp*.so*")))
    path = os.path.realpath(vendored[0]) if vendored else ctypes.util.find_library("gomp")
    if not path:
        raise RuntimeError("CoACD's OpenMP runtime not found: a support decomposition would not be reproducible")
    return ctypes.CDLL(path)


def _decompose(vertices, faces, cap: int, settings: dict) -> list:
    "CoACD in this process on one OpenMP thread: [(vertices, triangles)]."
    omp = _openmp()
    omp.omp_set_num_threads(1)
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(vertices, float), np.asarray(faces, int).reshape(-1, 3)),
                            max_convex_hull=cap, **{k: v for k, v in settings.items() if k != "max_pieces"})
    return [(np.asarray(v, float), np.asarray(f, int)) for v, f in parts]


def run_coacd(mesh, cap: int, settings: dict) -> list:
    """[(vertices, triangles)] CoACD pieces of ``mesh`` (``.vertices``, ``.indices``), at most ``cap``, with the
    definition's ``decomposition`` settings (``max_pieces`` is the caller's cap), in a fresh single-threaded process."""
    with tempfile.TemporaryDirectory(prefix="realm-coacd-") as tmp:
        source, result = os.path.join(tmp, "in.npz"), os.path.join(tmp, "out.npz")
        np.savez(source, vertices=np.asarray(mesh.vertices, float), faces=np.asarray(mesh.indices, int).reshape(-1, 3),
                 cap=int(cap), settings=json.dumps(settings, sort_keys=True))
        done = subprocess.run([sys.executable, "-m", "realm.sim.colliders.coacd_run", source, result],
                              capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"CoACD child process failed ({done.returncode}): {done.stderr[-2000:]}")
        with np.load(result) as data:
            return [(data[f"v{i}"], data[f"f{i}"]) for i in range(int(data["count"]))]


def main(argv) -> None:
    "Child process: decompose ``argv[0]`` (npz: vertices, faces, cap, settings) into ``argv[1]``."
    with np.load(argv[0]) as data:
        parts = _decompose(data["vertices"], data["faces"], int(data["cap"]), json.loads(str(data["settings"])))
    np.savez(argv[1], count=len(parts), **{f"v{i}": v for i, (v, _) in enumerate(parts)},
             **{f"f{i}": f for i, (_, f) in enumerate(parts)})


if __name__ == "__main__":
    main(sys.argv[1:])
