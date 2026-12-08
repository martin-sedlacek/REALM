"""The thin-floor receiver rule (realm.sim.colliders.thin_floor), pure: the offset and the thickness reading."""
import numpy as np
import pytest

from realm.sim.colliders import thin_floor as T


def _cuboid(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return c[np.array(faces)]


def _open_box(floor, wall, w=0.2, h=0.1):
    return np.concatenate([_cuboid([0, 0, 0], [w, w, floor]), _cuboid([0, 0, 0], [wall, w, h]),
                           _cuboid([w - wall, 0, 0], [w, w, h]), _cuboid([0, 0, 0], [w, wall, h]),
                           _cuboid([0, w - wall, 0], [w, w, h])])


def test_offset():
    dt = 1 / 120
    assert pytest.approx(1.7155, abs=1e-3) == T.V_REF_MPS and T.MARGIN_M == 0.0025
    assert T.receiver_contact_offset(0.00176, dt) == pytest.approx(0.01504, abs=1e-5)       # the box: 15.0 mm
    assert T.receiver_contact_offset(0.0018, dt) == pytest.approx(T.V_REF_MPS * dt - 0.0018 + T.MARGIN_M)
    assert T.receiver_contact_offset(T.THIN_X_M, dt) is None and T.receiver_contact_offset(None, dt) is None
    assert T.receiver_contact_offset(0.001, dt, current=0.05) == 0.05


def test_thickness():
    assert T.floor_wall_thickness(_open_box(0.002, 0.003))["thickness"] == pytest.approx(0.002)
    assert T.floor_wall_thickness(_open_box(0.006, 0.001))["thickness"] == pytest.approx(0.001)
    plate = T.floor_wall_thickness(_cuboid([0, 0, 0], [0.2, 0.2, 0.005]))
    assert plate["floor"] == pytest.approx(0.005) and plate["wall"] is None


def test_only_physx_authors():
    assert T.AUTHORS_OFFSET == {"physx": True, "newton": False}


def test_no_module_scope_physxschema_import():
    """PhysxSchema is Kit's (absent on kitless Newton): no realm/ module imports it at module scope (the A-R45 cell
    put_banana Newton failed at import when spawn_normalize did)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "realm"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "pxr" and any(
                    a.name == "PhysxSchema" for a in node.names):
                offenders.append(f"{path.relative_to(root.parent)}:{node.lineno}")
    assert offenders == []


def test_shipped_constants():
    "The maintainer's constants (2026-11-29): X 7 mm, margin 2.5 mm, V_REF 1.716 m/s, no cap."
    import inspect

    assert T.THIN_X_M == 0.007 and T.MARGIN_M == 0.0025 and round(T.V_REF_MPS, 3) == 1.716
    assert "cap" not in inspect.signature(T.receiver_contact_offset).parameters
