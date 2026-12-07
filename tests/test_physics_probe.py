"""Physics diagnostics must drop onto the current support, including turned and round tops."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from realm.placement import support_top
from tooling.physics.settle_probe import MAX_DIM, probe_grid


@pytest.mark.parametrize('yaw,disc', [(0.,False), (.7,False), (0.,True)])
def test_probe_footprints_stay_on_support_and_do_not_overlap(yaw, disc):
    top = support_top([.7205,.0523,.4068], [.8397,.7893,.781], yaw=yaw, disc=disc)
    slots = probe_grid(top)
    assert slots
    for x,y in slots:
        assert top.holds(x,y,MAX_DIM/2,MAX_DIM/2)
    for a,b in combinations(slots,2):
        assert max(abs(a[0]-b[0]),abs(a[1]-b[1])) >= MAX_DIM + .009
    centre = np.array([.7205,.0523])
    assert np.linalg.norm(np.array(slots[0])-centre) == pytest.approx(
        min(np.linalg.norm(np.array(xy)-centre) for xy in slots))


def test_too_small_support_has_no_probe_slots():
    assert probe_grid(support_top([0,0,0], [.05,.1,.01])) == []


def test_rolling_off_then_under_table_is_not_penetration():
    from tooling.physics.settle_probe import support_status

    top = support_top([.7205,.0523,.4068], [.8397,.7893,.781])
    left = support_status(top, [.2405,.0181,.0051], -.7973)
    assert left['left_support'] and left['off_desk'] and not left['sunk']
    under = support_status(top, [.6712,.1201,.005], -.7974, left['left_support'])
    assert under['off_desk'] and not under['sunk']
    penetrating = support_status(top, [.7205,.0523,.78], -.02)
    assert penetrating['sunk'] and not penetrating['left_support']


def test_gate_cache_requires_current_probe_protocol(tmp_path):
    from types import SimpleNamespace

    from realm.assets.collider_gate import write_gate_entries
    from tooling.physics.settle_probe import GATE_PROTOCOL, gate_cached

    path = tmp_path/'gate.json'
    preset = SimpleNamespace(physics_family='newton')
    entry = dict(verdict='pass', causes=[], geometry='same')
    write_gate_entries(path,'newton',{'pen':entry})
    assert not gate_cached(path,preset,'pen','same')
    entry['protocol'] = GATE_PROTOCOL
    from realm.version import realm_version

    entry['physics_version'] = realm_version()
    write_gate_entries(path,'newton',{'pen':entry})
    assert gate_cached(path,preset,'pen','same')
    assert not gate_cached(path,preset,'pen','changed')

    entry['physics_version'] = 'old-physics'
    write_gate_entries(path,'newton',{'pen':entry})
    assert not gate_cached(path,preset,'pen','same')


def test_motion_monitor_distinguishes_a_normal_fall_from_a_contact_launch():
    from tooling.physics.settle_probe import motion_sample

    pose = np.array([0,0,.99,0,0,0,1.])
    launch = motion_sample(pose,np.array([5.,0,0]),1.)
    assert launch['peak_level_mps'] == 5 and not launch['invalid']
    pose[2] = .5
    fall = motion_sample(pose,np.array([0,0,-5.]),1.)
    assert fall['peak_level_mps'] == 0 and not fall['invalid']
    pose[3:] = 0
    assert motion_sample(pose,np.zeros(3),1.)['invalid']


def test_isolated_success_does_not_erase_a_coupled_wave_crash(tmp_path):
    from types import SimpleNamespace

    from realm.assets.collider_gate import load_gate
    from tooling.physics.settle_probe import write_verdicts

    path = tmp_path/'gate.json'
    rows = [dict(asset='sponge', isolated=True, coupled_wave_crash=True)]
    write_verdicts(path,SimpleNamespace(physics_family='newton'),rows,{},isolated=True)
    assert load_gate(path)['newton']['sponge']['verdict'] == 'fail'
    assert load_gate(path)['newton']['sponge']['causes'] == ['coupled_wave_crash']


def test_a_different_contact_configuration_cannot_reuse_a_pass(tmp_path):
    from types import SimpleNamespace

    from realm.assets.collider_gate import write_gate_entries
    from realm.version import realm_version
    from tooling.physics.settle_probe import GATE_PROTOCOL, gate_cached

    path = tmp_path/'gate.json'
    preset = SimpleNamespace(physics_family='newton')
    entry = dict(verdict='pass', causes=[], geometry='mesh', protocol=GATE_PROTOCOL,
                 physics_version=realm_version(), probe_id='soft-contacts')
    write_gate_entries(path,'newton',{'sponge':entry})
    assert gate_cached(path,preset,'sponge','mesh','soft-contacts')
    assert not gate_cached(path,preset,'sponge','mesh','hard-contacts')


def test_engine_buffer_exhaustion_does_not_blacklist_unchanged_assets(tmp_path):
    from types import SimpleNamespace

    from realm.assets.collider_gate import failing_assets, load_gate
    from tooling.physics.settle_probe import write_verdicts

    path = tmp_path/'gate.json'
    rows = [dict(asset='book', crash=True, capacity_error=True)]
    write_verdicts(path,SimpleNamespace(physics_family='newton'),rows,{},isolated=False)
    entry = load_gate(path)['newton']['book']
    assert entry['verdict'] == 'inconclusive' and entry['causes'] == ['engine_capacity']
    assert not failing_assets('newton',path)


def test_changing_hull_vertex_cap_changes_the_test_identity(monkeypatch):
    from types import SimpleNamespace

    from realm.sim.presets import resolve_preset
    from tooling.physics.settle_probe import probe_identity

    args = SimpleNamespace(base_task='task', seed=0, drop=.02, hold=30, push=45, per_wave=1)
    monkeypatch.delenv('REALM_NEWTON_HULL_VERTICES',raising=False)
    full,_ = probe_identity(args,resolve_preset('newton'))
    monkeypatch.setenv('REALM_NEWTON_HULL_VERTICES','32')
    capped,_ = probe_identity(args,resolve_preset('newton'))
    assert full != capped


def test_unmeasured_bottom_is_not_called_off_the_support():
    from tooling.physics.settle_probe import support_status

    top = support_top([.7205,.0523,.4068], [.8397,.7893,.781])
    blind = support_status(top, [.7205,.0523,.82], float('nan'))
    assert not blind['off_desk'] and not blind['sunk'] and not blind['left_support']
    gone = support_status(top, [float('nan')]*3, float('nan'))
    assert gone['off_desk'] and gone['left_support']


@pytest.mark.parametrize('kind,kwargs,half', [
    ('Cube', dict(size=.05), [.025,.025,.025]),
    ('Sphere', dict(radius=.03), [.03,.03,.03]),
    ('Cylinder', dict(radius=.02, height=.1, axis='X'), [.05,.02,.02]),
    ('Capsule', dict(radius=.02, height=.1, axis='Y'), [.02,.07,.02]),
    ('Cone', dict(radius=.02, height=.1), [.02,.02,.05]),
])
def test_primitive_collider_points_reach_the_surface_extremes(kind, kwargs, half):
    from tooling.physics.settle_probe import primitive_points

    points = primitive_points(kind, **kwargs)
    np.testing.assert_allclose(points.max(0), half, rtol=5e-3)
    np.testing.assert_allclose(points.min(0), -np.asarray(half), rtol=5e-3)
    rng = np.random.default_rng(0)
    if kind in ('Sphere', 'Capsule'):                       # the lowest point at any orientation
        for direction in rng.normal(size=(20,3)):
            direction /= np.linalg.norm(direction)
            exact = kwargs['radius'] + (abs(direction[1])*kwargs['height']/2 if kind == 'Capsule' else 0.)
            assert (points@direction).max() == pytest.approx(exact, rel=2e-2)
    assert primitive_points('Mesh') is None


def test_hand_probe_reads_warp_arrays_through_numpy():
    "R2.4: the gripper DOF force read copies a warp array with .numpy() (np.asarray walked it and failed)."
    import numpy as np

    from tooling.physics.hand_probe import _np

    class WarpLike:   # what wp.array exposes: .numpy() and a sequence protocol that errors past the first axis
        def __init__(self, a):
            self.a = a

        def numpy(self):
            return self.a.copy()

        def __len__(self):
            return len(self.a)

        def __getitem__(self, key):
            raise RuntimeError(f"Invalid indexing in slice: {len(self.a)}")

    forces = np.arange(12.0).reshape(4, 3)
    assert _np(WarpLike(forces))[:, 2].tolist() == [2.0, 5.0, 8.0, 11.0]
    assert _np([1.0, 2.0]).tolist() == [1.0, 2.0]
    assert _np(forces) is not None and _np(forces).shape == (4, 3)
