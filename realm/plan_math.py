"""Plan-building arithmetic that gives the same bits on every x86-64 host (planner decision A40).

numpy chooses CPU-specific code when it loads: its bundled OpenBLAS picks SkylakeX kernels on an AVX-512 node and
Haswell kernels on an AVX2 one (``np.linalg.inv`` differs in the last bits), and on AVX-512 numpy evaluates ``exp`` and
``log`` with its own vector code instead of the C library's (``libm``). A plan value computed that way depends on the
host, and so does the plan hash. Every value that reaches a plan is therefore computed with the operations below or
with operations that are exact elementwise IEEE arithmetic:

- allowed directly: ``+ - * /``, ``sqrt``, ``abs``, min / max / clip, floor / round, comparisons, ``np.cross``,
  ``np.add.reduce`` / ``sum`` / ``mean`` / ``prod`` (one fixed summation order on every host), ``np.einsum`` without
  ``optimize`` (baseline code, no BLAS), ``x ** 2`` / ``x ** 0.5`` (numpy squares / takes the square root),
  ``np.hypot`` (libm), numpy's random generators;
- through this module: matrix products (:func:`matmul`, reduction length at most :data:`EXACT_REDUCTION`; longer ones
  :func:`exact_matmul`), vector dot products and norms (:func:`dot`, :func:`norm`), inverses and linear solves
  (:func:`inv`, :func:`solve`, :func:`dls_gain`), and the transcendental functions (:func:`exp`, :func:`log`,
  :func:`sin`, :func:`cos`, :func:`tan`, :func:`arcsin`, :func:`arccos`, :func:`arctan`, :func:`arctan2`,
  :func:`power`), which evaluate libm per element. On an AVX2 host numpy's float64 loops for these functions ARE libm
  and OpenBLAS's ``ddot`` below 16 elements is the sequential sum used here, so moving a call here keeps the plans an
  AVX2 host made (the goldens were generated on one).

``tests/test_host_arithmetic.py`` fails when plan-building code uses ``np.linalg``, ``@`` / ``np.dot`` / ``np.matmul``
outside this module, or a SIMD-dispatched ufunc; ``wiki/Reproducibility.md`` has the measurements. Runtime code
(controllers, the simulator, metrics) is out of scope: it is not part of a plan.
"""
from __future__ import annotations

import math

import numpy as np

#: Longest reduction (inner dimension) a BLAS-backed product in plan code may have. Up to this length the product is
#: one fused multiply-add chain per output element in index order on every kernel set numpy's OpenBLAS picks on an
#: x86-64-v3 or newer CPU (FMA: Haswell and Zen kernels agree bit for bit on a login node; the SkylakeX check is in
#: wiki/Reproducibility.md); longer reductions use blocks and vector accumulators whose layout depends on the kernel.
EXACT_REDUCTION = 4

_np_matmul = np.matmul


def matmul(a, b) -> np.ndarray:
    """``a @ b`` for a reduction length of at most :data:`EXACT_REDUCTION` (3-vectors, rotations, 4x4 transforms):
    numpy's own product, bit for bit, after checking the length. Longer reductions: :func:`exact_matmul`."""
    a, b = np.asarray(a), np.asarray(b)
    k = a.shape[-1]
    if k > EXACT_REDUCTION:
        raise ValueError(f"plan_math.matmul: reduction length {k} > {EXACT_REDUCTION} depends on the host's BLAS "
                         "kernels; use plan_math.exact_matmul")
    return _np_matmul(a, b)


def exact_matmul(a, b) -> np.ndarray:
    """``a @ b`` for 2-D ``a`` (m, k) and 1-D (k,) or 2-D (k, p) ``b``, summed over k in index order with elementwise
    products: no BLAS. The last bits differ from numpy's fused product; use it where the reduction is longer than
    :data:`EXACT_REDUCTION`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    vector = b.ndim == 1
    b2 = b[:, None] if vector else b
    if a.ndim != 2 or b2.ndim != 2 or a.shape[1] != b2.shape[0]:
        raise ValueError(f"plan_math.exact_matmul: shapes {a.shape} and {b.shape} do not multiply")
    out = a[:, 0, None] * b2[0][None, :]
    for i in range(1, a.shape[1]):
        out = out + a[:, i, None] * b2[i][None, :]
    return out[:, 0] if vector else out


def dot(a, b) -> float:
    """Dot product of two 1-D vectors, summed in index order from 0.0 (OpenBLAS ``ddot`` below 16 elements does the
    same, so this keeps numpy's value there)."""
    xs, ys = np.asarray(a, float).ravel().tolist(), np.asarray(b, float).ravel().tolist()
    if len(xs) != len(ys):
        raise ValueError(f"plan_math.dot: lengths {len(xs)} and {len(ys)} differ")
    total = 0.0
    for x, y in zip(xs, ys):
        total += x * y
    return total


def norm(x, axis=None):
    """``np.linalg.norm(x)`` (2-norm of the flattened ``x``) or ``np.linalg.norm(x, axis=axis)`` without BLAS. With
    ``axis`` numpy already reduces elementwise; this is its expression, so the value is unchanged."""
    if axis is None:
        return math.sqrt(dot(x, x))
    x = np.asarray(x, float)
    return np.sqrt(np.add.reduce(x * x, axis=axis))


def inv(a) -> np.ndarray:
    """Inverse of a square matrix by Gauss-Jordan elimination with partial pivoting (first largest pivot), every row
    operation elementwise and in a fixed order: no LAPACK."""
    a = np.array(a, dtype=float)
    n = a.shape[0]
    if a.shape != (n, n):
        raise ValueError(f"plan_math.inv: not a square matrix: {a.shape}")
    return _gauss_jordan(a, np.eye(n))


def solve(a, b) -> np.ndarray:
    """``x`` with ``a @ x = b`` (``b`` 1-D or 2-D) by Gauss-Jordan elimination with partial pivoting: no LAPACK."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    vector = b.ndim == 1
    x = _gauss_jordan(a, b[:, None] if vector else b)
    return x[:, 0] if vector else x


def _gauss_jordan(a, rhs):
    n = a.shape[0]
    for i in range(n):
        p = i + int(np.argmax(np.abs(a[i:, i])))
        if a[p, i] == 0.0:
            raise np.linalg.LinAlgError("Singular matrix")
        if p != i:
            a[[i, p]], rhs[[i, p]] = a[[p, i]], rhs[[p, i]]
        pivot = a[i, i]
        a[i], rhs[i] = a[i] / pivot, rhs[i] / pivot
        for j in range(n):
            if j != i:
                f = a[j, i]
                a[j], rhs[j] = a[j] - f * a[i], rhs[j] - f * rhs[i]
    return rhs


def dls_gain(jacobian, damping) -> np.ndarray:
    """Damped-least-squares gain ``J^T (J J^T + damping^2 I)^-1`` with :func:`exact_matmul` and :func:`inv`."""
    J = np.asarray(jacobian, float)
    return exact_matmul(J.T, inv(exact_matmul(J, J.T) + damping ** 2 * np.eye(J.shape[0])))


def _libm(fn, *args):
    "``fn`` (a ``math`` function) per element; a Python float for scalar arguments, else an array of the broadcast shape."
    if all(np.ndim(v) == 0 for v in args):
        return fn(*(float(v) for v in args))
    arrays = np.broadcast_arrays(*(np.asarray(v, float) for v in args))
    flat = [v.ravel().tolist() for v in arrays]
    return np.array([fn(*vals) for vals in zip(*flat)], dtype=float).reshape(arrays[0].shape)


def exp(x):
    return _libm(math.exp, x)


def log(x):
    return _libm(math.log, x)


def sin(x):
    return _libm(math.sin, x)


def cos(x):
    return _libm(math.cos, x)


def tan(x):
    return _libm(math.tan, x)


def arcsin(x):
    return _libm(math.asin, x)


def arccos(x):
    return _libm(math.acos, x)


def arctan(x):
    return _libm(math.atan, x)


def arctan2(y, x):
    return _libm(math.atan2, y, x)


def power(x, y):
    "``x ** y`` through libm ``pow`` (a Python float ``**`` and a numpy scalar's are libm already; arrays are not)."
    return _libm(math.pow, x, y)
