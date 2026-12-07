"""Robot plugins take ``knobs`` as their first dataclass field (Python 3.9 has no ``kw_only``), so a positional
argument such as ``G1Robot("G1D")`` would silently become the knobs. Every construction of a plugin class in
``realm/`` and ``tests/`` passes keywords only."""
from __future__ import annotations

import ast
from pathlib import Path

from realm.config.knobs import BimanualKnobs
from realm.robots import g1, unitree_g1, yam
from realm.robots.manipulator import SharedSuiteRobot
from realm.robots.manipulators import ROBOTS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FACTORY_MODULES = (g1, yam, unitree_g1)


def _plugin_classes():
    found, todo = set(), [SharedSuiteRobot]
    while todo:
        cls = todo.pop()
        found.add(cls.__name__)
        todo.extend(cls.__subclasses__())
    return found


def _class_names(func):
    "Names a call's callee may be: ``Name``, ``module.Name`` or either branch of ``(A if c else B)``."
    if isinstance(func, ast.Name):
        return {func.id}
    if isinstance(func, ast.Attribute):
        return {func.attr}
    if isinstance(func, ast.IfExp):
        return _class_names(func.body) | _class_names(func.orelse)
    return set()


def positional_constructions(paths, classes, root=PROJECT_ROOT):
    "(file:line, callee names) of every call of a plugin class with a positional argument."
    found = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Call) and node.args and _class_names(node.func) & classes:
                found.append((f"{path.relative_to(root)}:{node.lineno}", sorted(_class_names(node.func))))
    return found


def test_plugin_classes_are_constructed_with_keywords_only():
    classes = _plugin_classes()
    assert {"G1Robot", "G1GripperRobot", "YamRobot", "YamGripperRobot", "UnitreeG1Robot"} <= classes
    paths = [*(PROJECT_ROOT / "realm").rglob("*.py"), *(PROJECT_ROOT / "tests").rglob("*.py")]
    assert positional_constructions(paths, classes) == []


def test_the_check_catches_a_positional_name(tmp_path):
    (tmp_path / "bad.py").write_text('make = lambda: (A if True else G1Robot)("G1D")\nok = G1Robot(name="G1D")\n')
    assert positional_constructions([tmp_path / "bad.py"], {"G1Robot"}, tmp_path) == [("bad.py:1", ["A", "G1Robot"])]


def test_every_factory_keeps_the_knobs_it_is_given():
    knobs = BimanualKnobs(cam_crop=True)
    for registry in (ROBOTS, *(getattr(module, name) for module in FACTORY_MODULES
                               for name in ("ROBOTS", "GRIPPER_ROBOTS") if hasattr(module, name))):
        for key, factory in registry.items():
            robot = factory(knobs=knobs)
            assert robot.knobs is knobs and robot.key == key, key
