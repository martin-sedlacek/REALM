"""YUBI_EVAL: YUBI-Real2Sim's headline success tests (realm.environments.ladder._yubi_eval), pinned by value."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from realm.environments.ladder import _yubi_eval
from realm.environments.task_specs import load_spec


class Scene:
    "Inputs for one env: main / target poses, the main box, the main->target contact and robot touch."

    main_name, target_name = "main", "target"

    def __init__(self, main_pos, main_box, target_pos=(0.0, 0.0, 0.0), supported=True, touching=False):
        self.p = {"main": np.asarray(main_pos, float)[None], "target": np.asarray(target_pos, float)[None]}
        self.b, self.s, self.t = np.asarray(main_box, float)[None], supported, touching

    def position(self, name):
        return self.p[name]

    def rotation(self, name):
        return np.eye(3)[None]

    def box(self, name):
        return self.b

    def supported(self):
        return np.array([self.s])

    def touching(self, name=None):
        return np.array([self.t])


def _check(spec, scene):
    return bool(_yubi_eval(scene, None, SimpleNamespace(opts=spec["rubric"]), None)[0])


def test_the_cup_counts_touching_the_plate_over_its_disc_and_not_below_it_in_any_orientation():
    spec = load_spec("YUBI_REAL2SIM/cup_on_plate")
    cup = lambda dx, z0: Scene([dx, 0, z0], [[dx - 0.036, -0.036, z0], [dx + 0.036, 0.036, z0 + 0.085]])  # noqa: E731
    assert _check(spec, cup(0.0, 0.0189))
    assert _check(spec, cup(0.08, 0.0189))                 # its middle 80 mm out: still over the 90 mm disc
    assert not _check(spec, cup(0.10, 0.0189))             # off the disc
    assert not _check(spec, cup(0.0, -0.01))               # sunk through the plate
    lying = Scene([0, 0, 0.02], [[-0.042, -0.036, 0.0189], [0.042, 0.036, 0.0909]])  # tipped over, on the plate
    assert _check(spec, lying)
    held = Scene([0, 0, 0.02], [[-0.036, -0.036, 0.0189], [0.036, 0.036, 0.104]], touching=True)
    assert _check(spec, held)                              # no release asked
    assert not _check(spec, Scene([0, 0, 0.05], [[-0.036, -0.036, 0.05], [0.036, 0.036, 0.135]], supported=False))


def test_the_object_counts_let_go_inside_the_box_cavity_only():
    spec = load_spec("YUBI_REAL2SIM/pack_tape_right")
    lo, hi = (np.asarray(v) for v in spec["rubric"]["yubi"]["cavity"])
    centre = (lo + hi) / 2
    inside = lambda **kw: Scene(centre, [centre - 0.01, centre + 0.01], **kw)  # noqa: E731
    assert _check(spec, inside())
    assert not _check(spec, inside(touching=True))         # still held
    out = Scene(centre + [0, 0, hi[2]], [centre - 0.01, centre + 0.01])
    assert not _check(spec, out)
