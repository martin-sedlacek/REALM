"""Collect comparable collider-gate chunks into a bounded asset compatibility report. Host only.

    uv run python -m tooling.physics.compatibility_report --chunks DIR --expected-assets 317

Requires current probe identities and verdicts. Experiments with different contact settings cannot
be combined into one pass list. Generated JSON/CSV stay beside their input evidence, outside Git.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from tooling.common import write_json

#: Physical outcome classes, most severe first. ``buffer_exhaustion`` and ``crash`` describe the test or
#: the wave, not the asset, and ``unmeasured`` a probe that could not see the collider;
#: ``leaves_support_*`` is a body that rolls or slides off without an ejection.
OUTCOMES = ('buffer_exhaustion', 'crash', 'nan', 'ejects', 'sinks', 'leaves_support_at_rest',
            'leaves_support_after_push', 'unmeasured', 'rests')
VERDICTS = ('pass', 'fail', 'inconclusive')
SCOPE = ('Unchanged source assets with standard REALM collider processing; only the recorded test conditions are '
         'qualified. Untested assets remain unqualified.')
CSV_FIELDS = ('asset', 'kind', 'verdict', 'outcome', 'causes', 'companions', 'geometry', 'evidence')


def classify(row: dict) -> str:
    """One :data:`OUTCOMES` class for a settle-probe row (``tooling/physics/settle_probe.py``)."""
    phases = [row.get(phase) or {} for phase in ('settle', 'hold', 'push')]
    if row.get('capacity_error'):
        return 'buffer_exhaustion'
    if row.get('crash'):
        return 'crash'
    if any(p.get('nan') for p in phases) or (row.get('motion_peak') or {}).get('invalid'):
        return 'nan'
    if row.get('flung'):
        return 'ejects'
    if any(p.get('sunk') for p in phases):
        return 'sinks'
    # Probe protocols up to v7 could not measure primitive (non-mesh) colliders: the bottom is NaN at a
    # finite pose and their ``off_desk`` flag is meaningless. An invalid measurement, not an asset result.
    bottoms = [p.get('bottom') for p in phases if p]
    if row.get('unmeasured') or (bottoms and all(b is None or math.isnan(b) for b in bottoms)):
        return 'unmeasured'
    if phases[0].get('off_desk') or phases[1].get('off_desk'):
        return 'leaves_support_at_rest'
    if phases[2].get('off_desk'):
        return 'leaves_support_after_push'
    return 'rests'


def collect(directory: Path, expected_assets: int | None = None) -> dict:
    rows = {}
    identity = None
    settings = None
    files = [p for p in sorted(directory.glob('chunk_[0-9]*.json')) if '.verdicts.' not in p.name]
    if not files:
        raise ValueError('no numbered qualification chunks')
    for path in files:
        run = json.loads(path.read_text())
        current = run.get('probe_id')
        if not current or not run.get('settings'):
            raise ValueError(f'{path}: missing test identity; historical evidence needs a fresh qualification')
        if identity is not None and (identity != current or settings != run['settings']):
            raise ValueError(f'{path}: incompatible test settings')
        identity, settings = current, run['settings']
        gate = json.loads(path.with_suffix('.verdicts.json').read_text())['engines']['newton']
        for row in run['rows']:
            asset = row['asset']
            if asset in rows:
                raise ValueError(f'duplicate asset {asset}; do not silently replace a failed test')
            entry = gate[asset]
            if entry.get('probe_id') != identity or entry.get('physics_version') != settings['physics_version']:
                raise ValueError(f'{path}: stale verdict for {asset}')
            if entry['verdict'] not in VERDICTS or not entry.get('geometry'):
                raise ValueError(f'{path}: incomplete verdict for {asset}')
            companions = [] if row.get('isolated') else [
                r['asset'] for r in run['rows'] if r['wave'] == row['wave']
                and r['asset'] != asset and not r.get('isolated')]
            rows[asset] = dict(asset=asset, kind='registry' if asset.startswith('registry:') else 'simready',
                               **{k: entry[k] for k in ('verdict', 'causes', 'geometry')},
                               outcome=classify(row), coupled_wave_crash=bool(row.get('coupled_wave_crash')),
                               companions=companions, isolated=bool(row.get('isolated')),
                               motion_peak=row.get('motion_peak'), evidence=str(path))
    if expected_assets is not None and len(rows) != expected_assets:
        raise ValueError(f'incomplete corpus: {len(rows)} assets, expected {expected_assets}')
    source_path = directory/'source.json'
    return dict(schema_version=1, source=json.loads(source_path.read_text()) if source_path.exists() else None,
                scope=SCOPE,
                probe_id=identity, settings=settings, total=len(rows),
                counts=dict(Counter(r['verdict'] for r in rows.values())),
                kinds=dict(Counter(r['kind'] for r in rows.values())),
                outcomes=dict(Counter(r['outcome'] for r in rows.values())),
                assets=[rows[k] for k in sorted(rows)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chunks', type=Path, required=True)
    parser.add_argument('--expected-assets', type=int)
    args = parser.parse_args()
    report = collect(args.chunks, args.expected_assets)
    write_json(args.chunks/'compatibility.json', report)
    with (args.chunks/'compatibility.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_FIELDS)
        for row in report['assets']:
            writer.writerow([';'.join(row[field]) if field in ('causes', 'companions') else row[field]
                             for field in CSV_FIELDS])
    print(json.dumps({k: report[k] for k in ('total', 'counts', 'outcomes', 'kinds', 'probe_id')}))


if __name__ == '__main__':
    main()
