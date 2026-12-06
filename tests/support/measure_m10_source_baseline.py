"""Freeze tube geometry and explicit-source audio digests for M10 source changes.

Run before and after a change to the source presets. Only parameters, seeds
and digests are written; no audio is kept.

    python tests/support/measure_m10_source_baseline.py --output before.json
    python tests/support/measure_m10_source_baseline.py --output after.json --compare before.json

The glottis vectors are written out in full so that a mapping change is
visible as a number, not just as a different digest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phonetic_core.vocal_tract.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
POSES = ['a', 'i', 'u', 'e', 'o', 'E', 'y', '2', 'l', 's', 'n', 't']
BLOCKS = 30  # 30 x 480 samples
# Complete documents as stored by earlier versions. They must keep producing
# the same native controls and the same samples.
EXPLICIT = {
    'legacy-voiced': {'mode': 'voiced', 'pressure_pa': 800., 'opening_mm': .2, 'posterior_gap_mm2': 3.,
                      'vibration': 1., 'audition_gain_db': 0.},
    'legacy-voiceless': {'mode': 'voiceless', 'pressure_pa': 800., 'opening_mm': 1.2, 'posterior_gap_mm2': 6.,
                         'vibration': 0., 'audition_gain_db': 0.},
    'legacy-whisper': {'mode': 'whisper', 'pressure_pa': 800., 'opening_mm': .05, 'posterior_gap_mm2': 4.,
                       'vibration': 0., 'audition_gain_db': 24.},
    'legacy-w02-modal': {'mode': 'voiced', 'pressure_pa': 800., 'opening_mm': .515, 'posterior_gap_mm2': 1.,
                         'vibration': 1., 'audition_gain_db': 0., 'phase_lag_rad': .524631, 'pulse_shape': -.2},
    'legacy-voiced-fricative': {'mode': 'voiced', 'pressure_pa': 1580., 'opening_mm': .52, 'posterior_gap_mm2': 6.,
                                'vibration': 1., 'audition_gain_db': 0.},
}
PERTURBATIONS = {'none': {'jitter': 0, 'shimmer': 0, 'seed': 1}, 'seeded': {'jitter': 10, 'shimmer': 20, 'seed': 7}}


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def tube_record(tube):
    extras = np.asarray(tube['extras'], dtype=float)
    return {'sha256': digest(tube['lengths'], tube['areas'], tube['articulators'], extras),
            'sections': int(len(tube['areas'])), 'length_cm': float(np.sum(tube['lengths'])),
            'area_sum_cm2': float(np.sum(tube['areas'])), 'area_min_cm2': float(np.min(tube['areas']))}


def render(engine, tube, glottis, perturbation):
    engine.configure_perturbation(perturbation, restart=True)
    engine.reset_tube(tube, glottis)
    y = np.concatenate([engine.block_tube(tube, glottis, 480) for _ in range(BLOCKS)])
    return {'sha256': digest(y), 'rms': float(np.sqrt(np.mean(y * y)))}


def measure(speaker):
    engine = Engine(speaker, resource_dir=ROOT / 'resources/vocal_tract/native')
    try:
        hz = float(engine.default_f0)
        # A raw native vector, independent of any source mapping in Python.
        raw = engine.gneutral.copy()
        raw[0] = hz
        raw[1] = 8000.
        raw[engine.gnames.index('flutter')] = 0.
        result = {'speaker': speaker, 'f0': hz, 'glottis_names': list(engine.gnames), 'raw_glottis': raw.tolist(),
                  'explicit_glottis': {}, 'poses': {}}
        vectors = {}
        # Flutter now follows the speaker shape (25 %). The frozen digests were
        # taken with flutter written as 0, so the explicit vectors switch it off.
        if hasattr(engine, 'default_flutter'):
            engine.configure_perturbation({'flutter': 0.})
        for label, source in EXPLICIT.items():
            vectors[label] = engine.glottis(hz, source=source)
            result['explicit_glottis'][label] = vectors[label].tolist()
        for name in POSES:
            params = np.array(engine.presets[name], dtype=float)
            tube = engine.prepare_tube(params)
            row = {'params_sha256': digest(params), 'tube': tube_record(tube), 'audio': {}}
            for tag, perturbation in PERTURBATIONS.items():
                row['audio'][f'raw/{tag}'] = render(engine, tube, raw, perturbation)
                for label in ('legacy-voiced', 'legacy-voiceless', 'legacy-w02-modal'):
                    row['audio'][f'{label}/{tag}'] = render(engine, tube, vectors[label], perturbation)
            result['poses'][name] = row
        return result
    finally:
        engine.close()


def differences(before, after, path=''):
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            if key not in before or key not in after:
                yield f'{path}/{key}: only in ' + ('after' if key in after else 'before')
            else:
                yield from differences(before[key], after[key], f'{path}/{key}')
    elif before != after:
        yield f'{path}: {before!r} -> {after!r}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    report = {'schema': 'm10-source-baseline/1', 'blocks': BLOCKS, 'block_samples': 480, 'poses': POSES,
              'explicit_sources': EXPLICIT, 'perturbations': PERTURBATIONS,
              'speakers': {speaker: measure(speaker) for speaker in ('JD2', 'W02')}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    count = sum(len(s['poses']) for s in report['speakers'].values())
    print(f'{count} poses written to {args.output}')
    if args.compare:
        rows = list(differences(json.loads(args.compare.read_text(encoding='utf-8')), report))
        for row in rows[:60]:
            print('DIFF', row)
        print(f'{len(rows)} differences against {args.compare}')
        raise SystemExit(1 if rows else 0)
