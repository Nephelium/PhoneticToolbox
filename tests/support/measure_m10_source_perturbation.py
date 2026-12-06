"""Measure flutter and shimmer in synthesized VTL output (M10-VTL-SOURCE-20261120).

A sustained /a/ with the speaker's ``modal`` shape is synthesized at a fixed
F0. Only parameters, seeds and measured numbers are written; no audio is kept.

    python tests/support/measure_m10_source_perturbation.py --output report.json
    python tests/support/measure_m10_source_perturbation.py --output report.json --native-dir <isolated build>/native

Flutter: cycle durations from successive waveform peaks are compared with the
durations predicted by integrating the formula in GeometricGlottis2025.cpp
(VTL 2.4, lines 672-677):
    F0(t) = F0 * (1 + (flutter/50)/100 * (sin 2π12.7t + sin 2π7.1t + sin 2π4.7t)).

Shimmer: one peak amplitude per glottal cycle (the cycle grid is exact because
jitter and flutter are zero). Reported as Praat-style local shimmer
(mean |A[i]-A[i+1]| / mean A, in %) and as the relative standard deviation of
the peak amplitudes. The same metrics are reported for the seeded per-cycle
targets the native extension draws, so that the setting, the drawn targets and
the acoustic result can be compared.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.source_models import DEFAULT_SHAPE

ROOT = Path(__file__).resolve().parents[2]
SECONDS = 2.0
WARMUP_SECONDS = 0.3
F0_HZ = 120.0
SEED = 7
SHIMMER_LEVELS = [0., 1., 2., 5., 10., 20., 50., 100.]
FLUTTER_LEVELS = [0., 25., 50., 100.]


def synthesize(engine, glottis, perturbation, pose='a'):
    tube = engine.prepare_tube(np.array(engine.presets[pose], dtype=float))
    engine.configure_perturbation(perturbation, restart=True)
    engine.reset_tube(tube, glottis)
    n = int(round(SECONDS * engine.sr))
    return np.concatenate([engine.block_tube(tube, glottis, min(960, n - k)) for k in range(0, n, 960)])


def cycle_peaks(y, sr, f0):
    """Peak amplitude of each glottal cycle on the exact period grid."""
    period = sr / f0
    start = int(round(WARMUP_SECONDS * sr / period)) * period
    peaks = []
    k = start
    while k + period <= len(y):
        a, b = int(round(k)), int(round(k + period))
        peaks.append(float(np.max(y[a:b]) - np.min(y[a:b])))
        k += period
    return np.array(peaks)


def local_shimmer(a):
    return float(np.mean(np.abs(np.diff(a))) / np.mean(a) * 100)


def relative_sd(a):
    return float(np.std(a) / np.mean(a) * 100)


def flutter_prediction(f0, flutter, sr, n):
    t = np.arange(n) / sr
    inst = f0 + (flutter / 50.0) * (f0 / 100.0) * (
        np.sin(2 * np.pi * 12.7 * t) + np.sin(2 * np.pi * 7.1 * t) + np.sin(2 * np.pi * 4.7 * t))
    phase = np.cumsum(inst) / sr
    return np.searchsorted(phase, np.arange(1, int(phase[-1]) + 1)) / sr  # cycle boundary times


def peak_times(y, sr, f0):
    """Times of the largest positive peak per cycle, refined parabolically."""
    period = int(round(sr / f0))
    times = []
    k = int(WARMUP_SECONDS * sr)
    while k + period < len(y):
        i = k + int(np.argmax(y[k:k + period]))
        if 0 < i < len(y) - 1:
            a, b, c = y[i - 1], y[i], y[i + 1]
            d = a - 2 * b + c
            times.append((i + (0.5 * (a - c) / d if d else 0.)) / sr)
        k = i + period // 2
    return np.array(times)


def measure(speaker, native_dir):
    engine = Engine(speaker, resource_dir=native_dir)
    try:
        sr = engine.sr
        flutter_index = engine.gnames.index('flutter')
        base = engine.glottis(F0_HZ, source=engine.source_presets[DEFAULT_SHAPE])
        result = {'speaker': speaker, 'sample_rate': sr, 'f0_hz': F0_HZ, 'seed': SEED,
                  'shape_flutter_percent': engine.glottal_shapes[DEFAULT_SHAPE].get('flutter'),
                  'shimmer': [], 'flutter': []}
        quiet = base.copy()
        quiet[flutter_index] = 0.
        for level in SHIMMER_LEVELS:
            y = synthesize(engine, quiet, {'jitter': 0., 'shimmer': level, 'seed': SEED})
            a = cycle_peaks(y, sr, F0_HZ)
            result['shimmer'].append({'setting': level, 'cycles': int(len(a)),
                                      'local_shimmer_percent': local_shimmer(a),
                                      'relative_sd_percent': relative_sd(a)})
        # Raw vectors with the native control set directly, then the control
        # path (perturbation setting -> Engine.glottis), default and explicit.
        runs = [(level, None, base.copy()) for level in FLUTTER_LEVELS]
        for setting in (None, 50.):
            perturbation = {'jitter': 0., 'shimmer': 0., 'seed': SEED, **({} if setting is None else {'flutter': setting})}
            engine.configure_perturbation(perturbation)
            g = engine.glottis(F0_HZ, source=engine.source_presets[DEFAULT_SHAPE])
            runs.append((float(g[flutter_index]), perturbation, g))
        for level, perturbation, g in runs:
            if perturbation is None:
                g[flutter_index] = level
            y = synthesize(engine, g, perturbation or {'jitter': 0., 'shimmer': 0., 'seed': SEED})
            measured = np.diff(peak_times(y, sr, F0_HZ))
            boundaries = flutter_prediction(F0_HZ, level, sr, len(y))
            predicted = np.diff(boundaries[boundaries >= WARMUP_SECONDS])
            m = min(len(measured), len(predicted))
            # Peaks lag the cycle boundary by a near-constant delay; compare
            # durations, aligned by the best integer cycle shift (0 or ±1).
            best = None
            for shift in (-1, 0, 1):
                a = measured[max(0, shift):m + min(0, shift)]
                b = predicted[max(0, -shift):m - max(0, shift)]
                k = min(len(a), len(b))
                err = float(np.sqrt(np.mean((sr / a[:k] - sr / b[:k]) ** 2)) / sr) if k else math.inf
                if best is None or err < best[0]:
                    best = (err, a[:k], b[:k])
            err, a, b = best
            f_measured = 1 / a
            f_predicted = 1 / b
            result['flutter'].append({
                'setting': level, 'path': 'raw-vector' if perturbation is None else 'control',
                'control': None if perturbation is None else perturbation.get('flutter', 'speaker default'),
                'cycles': int(len(a)),
                'measured_f0_range_hz': [float(f_measured.min()), float(f_measured.max())],
                'predicted_f0_range_hz': [float(f_predicted.min()), float(f_predicted.max())],
                'measured_max_deviation_cents': float(np.max(np.abs(1200 * np.log2(f_measured / F0_HZ)))),
                'predicted_max_deviation_cents': float(np.max(np.abs(1200 * np.log2(f_predicted / F0_HZ)))),
                'rms_cycle_f0_error_hz': float(np.sqrt(np.mean((f_measured - f_predicted) ** 2))),
                'correlation': float(np.corrcoef(f_measured, f_predicted)[0, 1]) if level else None})
        return result
    finally:
        engine.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-dir', type=Path, default=ROOT / 'resources/vocal_tract/native')
    parser.add_argument('--speakers', nargs='+', default=['JD2', 'W02'])
    args = parser.parse_args()
    report = {'schema': 'm10-source-perturbation/1', 'native_dir': str(args.native_dir), 'seconds': SECONDS,
              'warmup_seconds': WARMUP_SECONDS, 'pose': 'a',
              'speakers': [measure(s, args.native_dir.resolve()) for s in args.speakers]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for s in report['speakers']:
        print(s['speaker'])
        for row in s['shimmer']:
            print(f"  shimmer {row['setting']:5.1f}: local {row['local_shimmer_percent']:6.2f} %  sd {row['relative_sd_percent']:6.2f} %")
        for row in s['flutter']:
            print(f"  flutter {row['setting']:5.1f} [{row['path']}]: measured ±{row['measured_max_deviation_cents']:.1f} c, "
                  f"predicted ±{row['predicted_max_deviation_cents']:.1f} c, rms err {row['rms_cycle_f0_error_hz']:.3f} Hz")
