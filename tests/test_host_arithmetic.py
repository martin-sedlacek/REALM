"""Plans are the same bits on every host: plan-building math goes through ``realm/plan_math.py`` (planner decision A40).

numpy picks CPU-specific code at load time (OpenBLAS SkylakeX vs Haswell kernels; numpy's own AVX-512 ``exp`` /
``log`` instead of libm), so a plan value computed with ``np.linalg``, a long BLAS product or a SIMD-dispatched ufunc
depends on the host: the golden plan hashes once passed on an AVX2 login node and failed on an AVX-512 compute node.

- ``test_plan_math_digests``: ``realm.plan_math`` gives fixed bits (digests written on a login node, AVX2; they must hold on
  every x86-64 host -- run this file on a compute node before merging a change to plan arithmetic);
- ``test_plan_math_values``: it computes what numpy computes (to rounding);
- ``test_plan_code_uses_no_host_arithmetic``: plans every twin-matrix cell at seed 0 (every robot, task and kind) and
  every native task of G1D and YAM_crank_bimanual_aligned_pd_control (every kind) with numpy's host-dependent entry points trapped and the
  executed functions traced, then reads the source of every function that ran. It fails on ``np.linalg.*``, ``@`` /
  ``np.dot`` / ``np.matmul`` / ``.dot()`` (use ``pm.matmul`` / ``pm.dot`` / ``pm.norm``), ``np.exp`` / ``log`` / ``sin``
  / ``cos`` / ``tan`` / ``arcsin`` / ``arccos`` / ``arctan`` / ``arctan2`` / ``power`` and their kin, and ``x ** y`` for
  an exponent numpy does not turn into an exact square / square root (use ``pm.power``).

    uv run python -m pytest -q tests/test_host_arithmetic.py
    uv run python tests/test_host_arithmetic.py --digests      # print the digests (to update them, deliberately)
    uv run python tests/test_host_arithmetic.py                # print the audit's findings
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from realm import plan_math as pm  # noqa: E402

#: numpy ufuncs with CPU-dispatched (SIMD) float64 loops, or whose value may come from one: never on a plan value.
SIMD_UFUNCS = ("exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "arcsin", "arccos",
               "arctan", "arctan2", "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh", "power", "float_power",
               "cbrt")
#: BLAS-backed products: only through ``pm.matmul`` (reduction length checked) or ``pm.dot`` / ``pm.norm``.
BLAS_PRODUCTS = ("dot", "matmul", "inner", "vdot", "tensordot")
#: ``x ** e`` numpy evaluates exactly for an array ``x`` (square, square root, reciprocal, identity, one).
EXACT_EXPONENTS = (2, 0.5, 1, -1, 0)
#: Source trees whose executed functions are read.
SCANNED = ("realm", "tooling")
PLAN_MATH = str(PROJECT_ROOT / "realm" / "plan_math.py")
#: Library calls on the plan path that reach a trapped entry point, and why their result is no plan value. A library's
#: product with a reduction of at most ``pm.EXACT_REDUCTION`` is pm.matmul's own case and needs no entry.
LIBRARY_CALLS = {
    ("np.linalg.det", "scipy/spatial/transform/_rotation.py"):
        "Rotation.from_matrix checks det > 0 (a proper rotation); the determinant is not used further",
}

#: Written on a login node (AVX2, glibc 2.34) with ``--digests``; must hold on an AVX-512 GPU node too.
DIGESTS = {
    "inv": "9af79902a599954b",
    "solve": "5634f646deb27ab5",
    "dls_gain": "b068d45cc7efb6ac",
    "exact_matmul": "5eb275651beafd0d",
    "dot": "d8e9d03df446441d",
    "norm": "18c6ea748b359ca7",
    "libm": "b33e999fa7c1880d",
}


# ------------------------------------------------------------------------------------------------
# plan_math itself
# ------------------------------------------------------------------------------------------------
def _digest(values) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(np.ascontiguousarray(np.asarray(v, float)).tobytes())
    return h.hexdigest()[:16]


def digests() -> dict:
    rng = np.random.default_rng(2026)
    square = [rng.standard_normal((n, n)) + n * np.eye(n) for n in (2, 3, 4, 6, 7) for _ in range(8)]
    x = rng.uniform(0.01, 3.0, 4000)
    y = rng.uniform(-3.0, 3.0, 4000)
    unit = rng.uniform(-1.0, 1.0, 4000)
    vectors = [rng.standard_normal(n) for n in range(1, 41) for _ in range(4)]
    return {
        "inv": _digest(pm.inv(a) for a in square),
        "solve": _digest(pm.solve(a, rng.standard_normal(len(a))) for a in square),
        "dls_gain": _digest(pm.dls_gain(rng.standard_normal((k, 7)), 0.02) for k in (3, 6, 9) for _ in range(16)),
        "exact_matmul": _digest(pm.exact_matmul(rng.standard_normal((7, 9)), rng.standard_normal((9, 7)))
                                for _ in range(16)),
        "dot": _digest(pm.dot(v, v[::-1]) for v in vectors),
        "norm": _digest([pm.norm(v) for v in vectors] + [pm.norm(rng.standard_normal((50, 3)), axis=1)]),
        "libm": _digest([pm.exp(y), pm.log(x), pm.sin(y), pm.cos(y), pm.tan(y), pm.arcsin(unit), pm.arccos(unit),
                         pm.arctan(y), pm.arctan2(y, unit), pm.power(x, y)]),
    }


def test_plan_math_digests():
    assert digests() == DIGESTS


def test_plan_math_values():
    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 6):
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)
        np.testing.assert_allclose(pm.inv(a), np.linalg.inv(a), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pm.solve(a, b), np.linalg.solve(a, b), rtol=1e-12, atol=1e-12)
    J = rng.standard_normal((6, 7))
    np.testing.assert_allclose(pm.dls_gain(J, 0.02), J.T @ np.linalg.inv(J @ J.T + 0.02 ** 2 * np.eye(6)), atol=1e-12)
    a, b = rng.standard_normal((5, 9)), rng.standard_normal((9, 3))
    np.testing.assert_allclose(pm.exact_matmul(a, b), a @ b, atol=1e-12)
    np.testing.assert_allclose(pm.exact_matmul(a, b[:, 0]), a @ b[:, 0], atol=1e-12)
    assert pm.matmul(a[:, :4], b[:4]).tolist() == (a[:, :4] @ b[:4]).tolist()
    with pytest.raises(ValueError, match="reduction length"):
        pm.matmul(a, b)
    v = rng.standard_normal(7)
    assert pm.dot(v, v) == pytest.approx(float(v @ v), rel=1e-15) and pm.norm(v) == pytest.approx(np.linalg.norm(v))
    m = rng.standard_normal((4, 3))
    assert pm.norm(m, axis=1).tolist() == np.linalg.norm(m, axis=1).tolist()
    for fn, ref in (("exp", math.exp), ("sin", math.sin), ("arctan", math.atan)):
        assert getattr(pm, fn)(0.3) == ref(0.3) and isinstance(getattr(pm, fn)(0.3), float)
    assert pm.arctan2([1.0, -1.0], 0.5).tolist() == [math.atan2(1.0, 0.5), math.atan2(-1.0, 0.5)]
    assert pm.power(np.array([[2.0, 3.0]]), 1 / 3).shape == (1, 2)
    with pytest.raises(np.linalg.LinAlgError):
        pm.inv(np.zeros((3, 3)))


# ------------------------------------------------------------------------------------------------
# the audit: trap numpy's host-dependent entry points, trace what runs, read its source
# ------------------------------------------------------------------------------------------------
_HITS: set = set()
_RAN: set = set()


def _where(frame) -> str:
    "``file:line`` of the innermost repository frame (and the direct caller, when that is a library)."
    direct = frame
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(str(PROJECT_ROOT)) and "/.venv/" not in name and name != PLAN_MATH:
            here = f"{Path(name).relative_to(PROJECT_ROOT)}:{frame.f_lineno}"
            return here if frame is direct else f"{here} (via {Path(direct.f_code.co_filename).name}:{direct.f_lineno})"
        frame = frame.f_back
    return f"outside the repository ({direct.f_code.co_filename}:{direct.f_lineno})"


def _library_call_allowed(label, caller, args) -> bool:
    "A trapped call made by a library (not this repository): a short product, or a listed call."
    filename = caller.f_code.co_filename
    if filename.startswith(str(PROJECT_ROOT)) and "/.venv/" not in filename:
        return False
    if label in ("np.dot", "np.matmul", "np.inner") and len(args) >= 2 and np.ndim(args[0]) >= 1:
        return np.shape(args[0])[-1] <= pm.EXACT_REDUCTION
    return any(label == call and filename.endswith(suffix) for call, suffix in LIBRARY_CALLS)


def _trap(owner, name, label):
    original = getattr(owner, name)

    def trapped(*args, **kwargs):
        caller = sys._getframe(1)
        if caller.f_code.co_filename != PLAN_MATH and not _library_call_allowed(label, caller, args):
            _HITS.add(f"{label}: {_where(caller)}")
        return original(*args, **kwargs)

    setattr(owner, name, trapped)


def _trace(frame, event, arg):
    if event == "call":
        code = frame.f_code
        if code.co_filename.startswith(str(PROJECT_ROOT)) and "/.venv/" not in code.co_filename:
            _RAN.add((code.co_filename, code.co_firstlineno, code.co_name))
    return None


def _install():
    for name in SIMD_UFUNCS + BLAS_PRODUCTS:
        _trap(np, name, f"np.{name}")
    for name in np.linalg.__all__:
        value = getattr(np.linalg, name)
        if callable(value) and not isinstance(value, type):
            _trap(np.linalg, name, f"np.linalg.{name}")
    sys.settrace(_trace)


def _plan(cell):
    "Plan one cell (a twin-matrix cell or a native task) and return what it trapped and ran."
    _HITS.clear()
    _RAN.clear()
    robot, task, kind, native = cell
    try:
        if native:
            from realm.environments.shared_planner import build_plan
            from realm.environments.task_specs import load_spec
            from tests._registered import profiles

            build_plan(load_spec(task), profiles()[robot](), np.random.default_rng(0), [0], kind, "studio")
        else:
            from tooling.physics.twin_matrix import plan_cell

            plan_cell(robot, task, kind, 0)
    except Exception:  # noqa: BLE001 - a refused or failing native cell still ran its planning code
        pass
    return set(_HITS), set(_RAN)


def cells() -> list:
    from realm.environments.task_specs import list_tasks
    from tests._registered import registered
    from tooling.gallery.cells import kinds, tasks
    from tooling.physics.twin_matrix import ROBOTS

    twin = [(r, t, k, False) for r in ROBOTS for t in tasks()[0] for k in kinds()]
    native = [(r, t, k, True) for r in registered("G1D", "YAM_crank_bimanual_aligned_pd_control") for t in list_tasks() for k in kinds()]
    return twin + native


def run_audit(jobs=None) -> tuple:
    "(trapped calls, executed functions) over :func:`cells`, planned on a spawn pool."
    from tests.test_plan_golden import jobs_default

    jobs = jobs_default() if jobs is None else jobs
    hits, ran = set(), set()
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"), initializer=_install) as pool:
        for h, r in pool.map(_plan, cells(), chunksize=8):
            hits |= h
            ran |= r
    return hits, ran


def _first_line(node) -> int:
    return min([d.lineno for d in node.decorator_list] + [node.lineno])


def _own_nodes(node):
    "Every node of ``node``'s own body: nested functions are skipped (they are scanned if they ran)."
    stack = list(ast.iter_child_nodes(node))
    while stack:
        sub = stack.pop()
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # what runs where the function is defined: decorators and default values
            stack.extend(sub.decorator_list + sub.args.defaults + [d for d in sub.args.kw_defaults if d is not None])
            continue
        yield sub
        stack.extend(ast.iter_child_nodes(sub))


def violation(node) -> str:
    "Why ``node`` is host-dependent plan arithmetic, or ''."
    numpy_names = ("np", "numpy")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return "`@` (use pm.matmul)"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        e, b = node.right, node.left
        exact = isinstance(e, ast.Constant) and not isinstance(e.value, bool) and e.value in EXACT_EXPONENTS
        ints = all(isinstance(v, ast.Constant) and type(v.value) is int for v in (b, e))
        return "" if exact or ints else "`x ** y` (use pm.power)"
    if isinstance(node, ast.Attribute):
        if node.attr == "linalg":
            return "np.linalg (use pm.inv / pm.solve / pm.norm)"
        if isinstance(node.value, ast.Name) and node.value.id in numpy_names and node.attr in SIMD_UFUNCS:
            return f"np.{node.attr} (use pm.{node.attr if hasattr(pm, node.attr) else '<libm function>'})"
        if isinstance(node.value, ast.Name) and node.value.id in numpy_names and node.attr in BLAS_PRODUCTS:
            return f"np.{node.attr} (use pm.matmul / pm.dot)"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dot" and not (
            isinstance(node.func.value, ast.Name) and node.func.value.id in ("pm", "plan_math")):
        return "`.dot()` (use pm.dot / pm.matmul)"
    if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("numpy"):
        bad = [a.name for a in node.names if a.name in SIMD_UFUNCS + BLAS_PRODUCTS + ("linalg",)]
        if bad or (node.module or "").startswith("numpy.linalg"):
            return f"from {node.module} import {', '.join(bad or [a.name for a in node.names])}"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "einsum" and any(
            k.arg == "optimize" for k in node.keywords):
        return "np.einsum(optimize=...) (may dispatch to BLAS)"
    return ""


def scan(ran) -> list:
    """``file:line function: why`` for every host-dependent operation in an executed function (and the module-level
    code of every file one ran in)."""
    by_file = {}
    for filename, first, name in ran:
        if filename != PLAN_MATH and any(filename.startswith(str(PROJECT_ROOT / s) + "/") for s in SCANNED):
            by_file.setdefault(filename, set()).add((first, name))
    found = []
    for filename, wanted in sorted(by_file.items()):
        tree = ast.parse(Path(filename).read_text(), filename)
        rel = Path(filename).relative_to(PROJECT_ROOT)
        scopes = [("<module>", tree)]
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (_first_line(node), node.name) in wanted:
                scopes.append((node.name, node))
        for name, scope in scopes:
            for node in _own_nodes(scope):
                why = violation(node)
                if why:
                    found.append(f"{rel}:{node.lineno} {name}: {why}")
    return sorted(set(found))


@pytest.mark.slow
def test_plan_code_uses_no_host_arithmetic():
    """Every function that builds a plan uses plan_math for products, inverses, norms and transcendental functions,
    and no planning call reaches numpy's host-dependent entry points."""
    hits, ran = run_audit()
    assert len(ran) > 100, "the trace saw almost nothing: did planning run?"
    found = scan(ran)
    assert not hits and not found, ("host-dependent arithmetic on the plan path (realm/plan_math.py):\n  "
                                    + "\n  ".join(sorted(hits) + found))


def test_scan_rules():
    def why(src):
        return [violation(n) for n in ast.walk(ast.parse(src)) if violation(n)]

    assert why("a @ b") and why("np.linalg.norm(v)") and why("x.dot(y)") and why("np.exp(x)")
    assert why("x ** (1 / 3)") and why("from numpy import arctan2") and why("np.matmul(a, b)")
    assert not why("x ** 2") and not why("2 ** 63") and not why("pm.dot(a, b)") and not why("np.sqrt(x)")
    assert not why("np.einsum('ij,ij->i', a, b)") and not why("math.exp(x)") and not why("np.hypot(a, b)")


if __name__ == "__main__":
    if "--digests" in sys.argv:
        for key, value in digests().items():
            print(f'    "{key}": "{value}",')
    else:
        hits, ran = run_audit()
        print("\n".join(sorted(hits) + scan(ran)) or "no host-dependent plan arithmetic")
