"""R3.7 with pxr and the asset: franka.usd's inertials are the host fixture's, and the simulated arm has no link5 sign.

Skips without pxr or without the Nucleus franka.usd under the asset root. If this fails after an asset update,
regenerate wiki/r15/controller-model.md (command at its top) and the fixture in tests/test_inertial_compare.py."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from tests.test_inertial_compare import UNAUTHORED, USD_FIXTURE
from tooling.robots import inertial_compare as ic

pytest.importorskip("pxr")


@pytest.fixture(scope="module")
def usd_path():
    path = ic.default_usd_path()
    if not path.is_file():
        pytest.skip(f"Nucleus asset not available: {path}")
    return path


@pytest.fixture(scope="module")
def rows(usd_path):
    return ic.read_usd_inertials(usd_path)


def test_asset_is_the_measured_one(usd_path):
    model = json.loads(ic.OCCUPANCY.read_text())
    assert hashlib.sha256(usd_path.read_bytes()).hexdigest() == model["sha256"]


def test_authored_inertials_equal_the_fixture(rows):
    assert sorted(name for name, row in rows.items() if not row["authored"]) == sorted(UNAUTHORED)
    for name, (mass, com, diagonal, axes) in USD_FIXTURE.items():
        row = rows[name]
        assert row["mass"] == mass and row["com"] == list(com) and row["diagonal"] == list(diagonal), name
        assert row["axes_wxyz"] == (None if axes is None else list(axes)), name


def test_simulated_franka_links_are_point_masses_at_the_link_origin(rows):
    for name in ic.ARM + ("panda_hand",):
        assert rows[name]["com"] == [0.0, 0.0, 0.0], name
        assert max(rows[name]["diagonal"]) < 1e-5, name
    assert rows["panda_link5"]["com"][0] == 0.0


def test_usd_chain_from_the_asset(rows):
    from realm.robots.definition import load_definition

    chain, check = ic.usd_chain(ic.usd_parts(rows, ic.engine_fill()), json.loads(ic.OCCUPANCY.read_text()),
                                load_definition("droid").joint_frame_overrides)
    assert check["rotation"] < 1e-6 and check["offset_m"] < 1e-6 and check["axis"] < 1e-6
    assert np.isfinite(chain["inertia"]).all() and chain["com"][4, 0] == 0.0
    assert np.allclose(ic.chain_for("usd")["mass"], chain["mass"])
