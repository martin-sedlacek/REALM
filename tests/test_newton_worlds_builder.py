"""Newton builders of two slot variants padded to one shape layout and composed into worlds: the
model passes MuJoCo's separate-worlds checks and an ArticulationView-equivalent shape count, and the
padding adds no mass. Needs ``newton`` (the container); CPU is enough."""

from __future__ import annotations

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

from realm.sim.newton_world_layout import PAD_LABEL, SHAPE_LISTS  # noqa: E402
from realm.sim.newton_world_shapes import builder_shape_fields, uniform_variant_shapes  # noqa: E402


def hull(builder, body, offset, label):
    e = 0.04
    verts = np.array([[0, 0, 0], [e, 0, 0], [0, e, 0], [0, 0, e]], np.float32) + np.asarray(offset, np.float32)
    mesh = newton.Mesh(verts, np.array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3], np.int32))
    return builder.add_shape(body=body, type=newton.GeoType.CONVEX_MESH, src=mesh, label=label)


def variant(source, pieces, visual):
    b = newton.ModelBuilder()
    body = b.add_body(label=f"{source}/body")
    for k in range(visual):
        cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, density=0.0)
        b.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, cfg=cfg, label=f"{source}/visual_{k}")
    for k in range(pieces):
        hull(b, body, (0.05 * k, 0, 0), f"{source}/piece_{k}")
        b.shape_material_mu[-1] = 0.5 + 0.01 * k                    # distinct per-piece friction to follow
        b.shape_material_mu_static[-1] = 0.6 + 0.01 * k
    b.add_shape_collision_filter_pair(b.shape_count - 1, b.shape_count - 2)
    return b


def test_padded_variants_compose_into_identical_worlds():
    a, b = variant("/src/a", pieces=2, visual=1), variant("/src/b", pieces=5, visual=0)
    mass_a, mass_b = a.body_mass[0], b.body_mass[0]
    remaps = uniform_variant_shapes({"/src/a": a, "/src/b": b})
    assert set(remaps) == {"/src/a", "/src/b"}
    assert a.shape_count == b.shape_count == 6
    assert list(a.shape_type) == list(b.shape_type)
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    assert [f & collide for f in a.shape_flags] == [f & collide for f in b.shape_flags]
    assert (a.body_mass[0], b.body_mass[0]) == (mass_a, mass_b)
    pads = [i for i, label in enumerate(a.shape_label) if PAD_LABEL in label]
    assert len(pads) == 3 and all(a.shape_collision_group[i] == 0 for i in pads)   # 1 visual + 5 pieces
    assert sum(PAD_LABEL in label for label in b.shape_label) == 1                     # b's missing visual
    # real shapes keep their own data after the reorder
    assert [lab.rsplit("/", 1)[-1] for lab in a.shape_label if PAD_LABEL not in lab] == ["visual_0", "piece_0", "piece_1"]
    assert sorted(i for s in a.body_shapes.values() for i in s) == list(range(6))
    labels = {i: lab for i, lab in enumerate(a.shape_label)}
    pair = a.shape_collision_filter_pairs[0]
    assert {labels[pair[0]], labels[pair[1]]} == {"/src/a/piece_0", "/src/a/piece_1"}

    world = newton.ModelBuilder()
    world.add_ground_plane()                     # global: every real colliding piece pairs with it
    for source in (a, b, a):
        world.begin_world()
        world.add_builder(source)
        world.end_world()
    model = world.finalize(device="cpu")
    in_world = model.shape_world.numpy() >= 0
    counts = np.bincount(model.shape_world.numpy()[in_world], minlength=3)
    assert counts.tolist() == [6, 6, 6]
    types = model.shape_type.numpy()[in_world].reshape(3, 6)
    assert (types == types[0]).all()
    from newton.solvers import SolverMuJoCo
    SolverMuJoCo._validate_model_for_separate_worlds(None, model)
    pads = {i for i, label in enumerate(model.shape_label) if PAD_LABEL in label}
    pairs = model.shape_contact_pairs.numpy() if model.shape_contact_pairs is not None else np.empty((0, 2))
    assert len(pairs) >= 2 + 5 + 2                       # every real piece pairs with the ground
    assert pads and not any(int(i) in pads or int(j) in pads for i, j in pairs)       # never in a contact pair


def test_variants_already_alike_are_untouched():
    a, b = variant("/src/a", pieces=3, visual=1), variant("/src/b", pieces=3, visual=1)
    before = {src: {name: list(getattr(v, name)) for name in SHAPE_LISTS} for src, v in (("a", a), ("b", b))}
    pairs = list(a.shape_collision_filter_pairs)
    a.shape_future_coefficient = [0.0] * a.shape_count      # never inspected: a homogeneous slot is not reordered
    assert uniform_variant_shapes({"/src/a": a, "/src/b": b}) == {}
    for src, v in (("a", a), ("b", b)):
        assert {name: list(getattr(v, name)) for name in SHAPE_LISTS} == before[src]
    assert a.shape_collision_filter_pairs == pairs


def test_every_probed_per_shape_field_is_reordered_with_the_shapes():
    assert {"shape_material_mu", "shape_material_mu_static", "shape_label"} <= builder_shape_fields()
    a, b = variant("/src/a", pieces=2, visual=1), variant("/src/b", pieces=5, visual=0)
    rows = {name: dict(zip(a.shape_label, getattr(a, name))) for name in SHAPE_LISTS}  # label -> value, pre-order
    uniform_variant_shapes({"/src/a": a, "/src/b": b})
    for name in SHAPE_LISTS:
        values = getattr(a, name)
        assert len(values) == a.shape_count, name
        for label, value in zip(a.shape_label, values):
            if PAD_LABEL not in label:
                assert value is rows[name][label] or value == rows[name][label], (name, label)
    friction = {lab: (mu, ms) for lab, mu, ms in zip(a.shape_label, a.shape_material_mu, a.shape_material_mu_static)}
    assert friction["/src/a/piece_1"] == (0.51, 0.61) and friction["/src/a/piece_0"] == (0.5, 0.6)
    pads = [i for i, label in enumerate(a.shape_label) if PAD_LABEL in label]
    assert all(a.shape_material_mu_static[i] is None for i in pads)          # padding: static follows mu
    model = a.finalize(device="cpu")
    mu, ms = model.shape_material_mu.numpy(), model.shape_material_mu_static.numpy()
    index = {lab: i for i, lab in enumerate(model.shape_label)}
    assert np.isclose(ms[index["/src/a/piece_1"]], 0.61) and np.isclose(mu[index["/src/a/piece_1"]], 0.51)


def test_an_unknown_per_shape_field_fails_with_its_name(monkeypatch):
    add_shape = newton.ModelBuilder.add_shape

    def add_shape_of_a_future_newton(self, *args, **kwargs):     # a new per-shape array, whatever its name
        self.__dict__.setdefault("future_coefficient", []).append(0.0)
        return add_shape(self, *args, **kwargs)

    monkeypatch.setattr(newton.ModelBuilder, "add_shape", add_shape_of_a_future_newton)
    builder_shape_fields.cache_clear()
    try:
        assert "future_coefficient" in builder_shape_fields()
        a, b = variant("/src/a", pieces=2, visual=1), variant("/src/b", pieces=5, visual=0)
        with pytest.raises(NotImplementedError, match="future_coefficient"):
            uniform_variant_shapes({"/src/a": a, "/src/b": b})
    finally:
        builder_shape_fields.cache_clear()
