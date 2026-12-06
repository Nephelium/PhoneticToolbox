"""Measure the actual M10 builtin catalogue through the shared reference route.

Capture before editing with --output, then repeat with --baseline pointing to
that report. No audio, user profile, output device or native resources are written.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from workbench_source import ROOT, bind_sources
from build_m10_starters import chart_rows
from verify_m10_fricative_acoustics import frontend_catalog


CHANGED = {'JD2': {'a'}, 'W02': {'a', 'u', 'ɨ', 'ɯ', 'ɘ', 'ɵ', 'ɞ', 'ɒ'}}
COUNTS = (65, 129, 257)


def native_metrics(engine, pose, pcm):
    from phonetic_core.vocal_tract.engine import check, dp
    engine.set_manual_root(pose['manual_root'])
    tube = engine.prepare_tube(pose['params'], pose['lip_width'], pose['larynx_height'],
                               pose['tongue_shape'], pose['lip_shape'])
    magnitude, phase = np.empty(4096), np.empty(4096)
    check(engine.geom.p2_transfer(4096, dp(magnitude), dp(phase)))
    db = 20 * np.log10(np.maximum(magnitude[:513], 1e-12))
    peaks, properties = find_peaks(db, prominence=3, distance=8)
    selected = [i for i, peak in enumerate(peaks) if peak * engine.sr / 4096 > 100][:4]
    result = {'min_tube_area_cm2': float(min(tube['areas'])),
              'first_four_peaks_hz': [round(float(peaks[i] * engine.sr / 4096), 1) for i in selected],
              'peak_prominence_db': [float(properties['prominences'][i]) for i in selected]}
    if pcm:
        glottis = engine.glottis(pose['f0'], source=pose['source'])
        engine.reset_tube(tube, glottis)
        audio = engine.block_tube(tube, glottis, round(.6 * engine.sr))
        assert np.isfinite(audio).all()
        tail = audio[-round(.25 * engine.sr):]
        period = round(engine.sr / pose['f0'])
        cycles = tail[-(len(tail) // period) * period:].reshape(-1, period)
        residual = cycles - cycles.mean(axis=0)
        result['pcm'] = {'samples': len(audio), 'sample_rate': engine.sr,
                         'rms': float(np.sqrt(np.mean(tail ** 2))),
                         'acf_at_nominal_f0': float(np.corrcoef(tail[:-period], tail[period:])[0, 1]),
                         'period_residual_db': float(10 * np.log10(np.mean(residual ** 2) /
                                                                  np.mean(cycles ** 2)))}
    return result


def measure():
    from phonetic_core.vocal_tract.engine import Engine
    from phonetic_core.vocal_tract.session import Runtime
    from ptb_worker.vocal_web import BrowserAudio, MemoryProfile
    symbols = [row['symbol'] for row in chart_rows() if row['manner'] == 'vowel']
    result = {'method': 'actual JS builtinCatalog + Runtime formants/reference; unchanged 4096-point transfer peaks',
              'pcm_method': '600 ms native held tube; final 250 ms; own model modal source and default F0',
              'platform': 'Windows native R21', 'models': {}}
    for speaker in ('JD2', 'JD2-2D', 'W02', 'W02-2D'):
        engine = Engine(speaker, resource_dir=ROOT / 'resources/vocal_tract/native')
        runtime = Runtime(engine, MemoryProfile(), BrowserAudio(engine))
        model = speaker.removesuffix('-2D')
        try:
            catalogue = frontend_catalog(engine)
            rows = {'speaker_sha256': hashlib.sha256(engine.speaker_path.read_bytes()).hexdigest(),
                    'catalogue': catalogue, 'measurements': {}}
            for count in COUNTS:
                engine.set_section_count(count)
                metrics = {}
                for start in range(0, len(symbols), 8):
                    batch = symbols[start:start + 8]
                    references = runtime.invoke('formants/reference',
                        {'speaker': speaker, 'section_count': count,
                         'keep_vowel': False, 'poses': [catalogue[s] for s in batch]})
                    for symbol, hz, port in zip(batch, references['resonances'], references['nasalPorts'], strict=True):
                        metrics[symbol] = {'hz': hz, 'nasal_port_cm2': port,
                                          **native_metrics(engine, catalogue[symbol], symbol in CHANGED[model])}
                        assert hz == metrics[symbol]['first_four_peaks_hz'][:2]
                rows['measurements'][str(count)] = metrics
            result['models'][speaker] = rows
        finally:
            runtime.close()
    return result


def compare(current, baseline):
    for speaker, rows in current['models'].items():
        model = speaker.removesuffix('-2D')
        old = baseline['models'][speaker]
        assert rows['speaker_sha256'] == old['speaker_sha256'], speaker
        assert rows['catalogue'].keys() == old['catalogue'].keys(), speaker
        changed = set()
        for symbol, pose in rows['catalogue'].items():
            previous = old['catalogue'][symbol]
            assert {k: v for k, v in pose.items() if k != 'params'} == {
                k: v for k, v in previous.items() if k != 'params'}, (speaker, symbol, 'non-geometric change')
            if pose['params'] != previous['params']:
                changed.add(symbol)
        assert changed == CHANGED[model], (speaker, changed)
        for count, vowels in rows['measurements'].items():
            f = {s: row['hz'] for s, row in vowels.items()}
            assert f['a'][1] > f['ɑ'][1] + 250, (speaker, count, 'front/back open')
            if model == 'W02':
                assert f['ɨ'][0] + 70 < f['ɘ'][0]
                assert f['ɘ'][0] + 15 < f['ə'][0]
                assert abs(f['ɘ'][0] - f['ɵ'][0]) <= 35.2
                assert f['ɵ'][1] + 100 < f['ɘ'][1] < f['ɨ'][1]
                assert f['u'][0] + 35 < f['ʊ'][0]
                assert f['ɯ'][0] + 70 < f['ɤ'][0]
                assert f['ɵ'][0] + 100 < f['ɞ'][0]
                assert f['ɒ'][1] + 50 < f['ɑ'][1]
            for symbol in changed:
                row = vowels[symbol]
                assert row['nasal_port_cm2'] == 0
                assert row['min_tube_area_cm2'] > .1, (speaker, count, symbol)
                assert min(row['peak_prominence_db'][:2]) > 8
                assert row['pcm']['rms'] > 1e-4 and row['pcm']['acf_at_nominal_f0'] > .9
        for symbol in changed:
            pairs = np.array([rows['measurements'][str(c)][symbol]['hz'] for c in COUNTS])
            assert np.ptp(pairs[:, 0]) <= 23.5 and np.ptp(pairs[:, 1]) <= 58.6
    for model in ('JD2', 'W02'):
        assert current['models'][model]['measurements'] == current['models'][model + '-2D']['measurements']
    return {'changed_symbols': {k: sorted(v) for k, v in CHANGED.items()},
            'native_speaker_resources_unchanged': True, 'catalogue_sources_and_other_fields_unchanged': True,
            'non_target_parameters_unchanged': True, 'three_section_counts_passed': True,
            'same_model_2d_3d_equal': True, 'held_pcm_periodicity_passed': True}


def replay_baseline(baseline):
    """Replay stored pre-edit parameters with the current, unchanged engine."""
    from phonetic_core.vocal_tract.engine import Engine
    from phonetic_core.vocal_tract.session import Runtime
    from ptb_worker.vocal_web import BrowserAudio, MemoryProfile
    result = {}
    for speaker, old in baseline['models'].items():
        engine = Engine(speaker, resource_dir=ROOT / 'resources/vocal_tract/native')
        runtime = Runtime(engine, MemoryProfile(), BrowserAudio(engine))
        try:
            rows = {}
            symbols = sorted(CHANGED[speaker.removesuffix('-2D')])
            poses = [old['catalogue'][symbol] for symbol in symbols]
            for count in COUNTS:
                engine.set_section_count(count)
                references = runtime.invoke('formants/reference',
                    {'speaker': speaker, 'section_count': count, 'keep_vowel': False, 'poses': poses})
                metrics = {}
                for symbol, pose, hz in zip(symbols, poses, references['resonances'], strict=True):
                    metrics[symbol] = {'hz': hz, **native_metrics(engine, pose, True)}
                    previous = old['measurements'][str(count)][symbol]
                    assert hz == previous['hz'], (speaker, count, symbol, 'baseline replay peaks')
                    assert abs(metrics[symbol]['min_tube_area_cm2'] - previous['min_tube_area_cm2']) < 1e-12
                rows[str(count)] = metrics
            result[speaker] = rows
        finally:
            runtime.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    bind_sources()
    result = measure()
    if args.baseline:
        baseline = json.loads(args.baseline.read_text('utf-8'))
        result['comparison'] = compare(result, baseline)
        result['baseline_replay'] = replay_baseline(baseline)
        result['comparison']['pre_edit_parameters_replayed_with_current_engine'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'comparison': result.get('comparison', 'baseline captured')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
