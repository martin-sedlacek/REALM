"""An asset pass list must retain failures and reject mixed or incomplete experiments."""
from __future__ import annotations

import json

import pytest

from tooling.physics.compatibility_report import classify, collect


def chunk(root, index, asset, verdict='pass', probe='same'):
    (root/f'chunk_{index}.json').write_text(json.dumps(dict(
        probe_id=probe, settings=dict(physics_version='v', physics='newton_mjwarp'),
        rows=[dict(asset=asset, wave=0)])))
    (root/f'chunk_{index}.verdicts.json').write_text(json.dumps(dict(engines=dict(newton={
        asset:dict(probe_id=probe, physics_version='v', verdict=verdict, geometry='sha',
                   causes=['engine_capacity'] if verdict == 'inconclusive' else [])}))))


def test_capacity_exhaustion_is_unqualified_rather_than_an_asset_failure(tmp_path):
    chunk(tmp_path,0,'book','inconclusive')
    result = collect(tmp_path,1)
    assert result['counts'] == {'inconclusive':1}
    assert result['assets'][0]['causes'] == ['engine_capacity']


def test_contact_tuning_experiments_cannot_be_merged_into_a_pass_list(tmp_path):
    chunk(tmp_path,0,'cup',probe='soft')
    chunk(tmp_path,1,'spoon',probe='hard')
    with pytest.raises(ValueError,match='incompatible test settings'):
        collect(tmp_path)


def test_a_retry_cannot_silently_replace_an_asset_failure(tmp_path):
    chunk(tmp_path,0,'sponge','fail')
    chunk(tmp_path,1,'sponge','pass')
    with pytest.raises(ValueError,match='duplicate asset'):
        collect(tmp_path)


def test_a_partial_corpus_cannot_be_reported_as_complete(tmp_path):
    chunk(tmp_path,0,'cup')
    with pytest.raises(ValueError,match='incomplete corpus'):
        collect(tmp_path,317)


def test_outcomes_keep_test_failures_apart_from_asset_behaviour():
    rest = dict(nan=False, sunk=False, off_desk=False, bottom=0.0)
    off = dict(rest, off_desk=True)
    assert classify(dict(settle=rest, hold=rest, push=rest)) == 'rests'
    assert classify(dict(settle=rest, hold=rest, push=off)) == 'leaves_support_after_push'
    assert classify(dict(settle=rest, hold=off, push=off)) == 'leaves_support_at_rest'
    assert classify(dict(settle=rest, hold=rest, push=off, flung=True)) == 'ejects'
    assert classify(dict(settle=dict(rest, sunk=True), hold=rest, push=rest)) == 'sinks'
    assert classify(dict(settle=rest, hold=rest, push=dict(rest, nan=True), flung=True)) == 'nan'
    assert classify(dict(settle=rest, motion_peak=dict(invalid=True))) == 'nan'
    blind = dict(rest, off_desk=True, bottom=float('nan'))        # v7 rows of primitive colliders
    assert classify(dict(settle=blind, hold=blind, push=blind)) == 'unmeasured'
    assert classify(dict(settle=rest, hold=rest, push=rest, unmeasured=True)) == 'unmeasured'
    assert classify(dict(settle=blind, hold=blind, push=blind, flung=True)) == 'ejects'
    assert classify(dict(crash=True, bad=True)) == 'crash'
    assert classify(dict(crash=True, capacity_error=True, flung=True)) == 'buffer_exhaustion'


def test_report_counts_outcomes(tmp_path):
    chunk(tmp_path, 0, 'cup')
    result = collect(tmp_path, 1)
    assert result['outcomes'] == {'rests': 1} and result['assets'][0]['outcome'] == 'rests'
