"""Regression tests for Stage 2 Scientific Core audit fixes (SC-1 through SC-12)."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from phonetic_core.acoustic.hnr import compute_hnr
from phonetic_core.acoustic.lip import interpolate_lip
from phonetic_core.acoustic.neural import dpdfnet, resample, swift_pitch
from phonetic_core.acoustic.reaper_python import EpochTrackerPy
from phonetic_core.acoustic.soe import compute_soe, remove_trend
from phonetic_core.acoustic.spectral_batch import parabolic_interpolation
from phonetic_core.egg.events import find_gci_goi_peak_min_criterion
from phonetic_core.lip.alignment import estimate_lip_audio_offset
from phonetic_core.services.acoustic_stream import gap_interpolate
from phonetic_core.synthesis.klatt.spectral_filter import SpectralFilter
from phonetic_core.synthesis.klatt.tdklatt import Resonator, klatt_make


def test_sc1_parabolic_interpolation_rejects_non_peak_slopes():
    x = np.array([100.0, 200.0, 300.0, 400.0])
    # Monotone rising slope at i=1 must not extrapolate to extreme out-of-range frequency
    y_mono = np.array([-40.0, -20.0, -10.0, -5.0])
    val, freq = parabolic_interpolation(y_mono, x, 1)
    assert val == -20.0
    assert freq == 200.0
    # Strict local peak still refines symmetrically
    y_peak = np.array([-20.0, -10.0, -20.0, -30.0])
    val_p, freq_p = parabolic_interpolation(y_peak, x, 1)
    assert val_p == -10.0
    assert freq_p == 200.0


def test_sc2_neural_resample_swift_pitch_and_dpdfnet_tail():
    with pytest.raises(ValueError, match='positive'):
        resample(np.zeros(10, dtype=np.float32), 0, 16000)

    class IdentityDpdfSession:
        def __init__(self):
            self.delay = []

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={
                'state_size': '10',
                'erb_norm_init': '0,0',
                'spec_norm_init': '0,0',
            })

        def get_inputs(self):
            return [SimpleNamespace(name='x'), SimpleNamespace(name='state')]

        def get_outputs(self):
            return [SimpleNamespace(name='y'), SimpleNamespace(name='next_state')]

        def run(self, _outputs, feed):
            # Model introduces 4-hop lookahead delay (1920 samples = window_size * 2)
            feat = feed['x']
            self.delay.append(feat.copy())
            out_feat = self.delay.pop(0) if len(self.delay) > 4 else np.zeros_like(feat)
            return out_feat, feed['state']

    # 120 ms signal at 48 kHz -> tail last 20 ms (960 samples) must stay non-zero!
    n = 5760
    t = np.arange(n, dtype=np.float32) / 48000.0
    sig = (0.5 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    out = dpdfnet(sig, 48000, IdentityDpdfSession())
    assert len(out) == n
    assert float(np.max(np.abs(out[-960:]))) > 0.1

    class ShortSwiftSession:
        def run(self, _outputs, feed):
            frames = max(1, feed['audio'].shape[1] // 256)
            return np.full((1, frames), 150.0, dtype=np.float32), np.full((1, frames), 0.9, dtype=np.float32)

    res = swift_pitch(np.ones(64, dtype=np.float32) * 0.2, 16000, ShortSwiftSession())
    assert len(res.times) == 1


def test_sc3_reaper_hilbert_transform_preserves_amplitude():
    tracker = EpochTrackerPy()
    n = 1024
    t = np.arange(n) / 16000.0
    sig = (10000.0 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.int16)
    h = tracker._hilbert_transform(sig)
    assert float(np.max(np.abs(h))) > 8000.0


def test_sc4_spectral_filter_192khz_and_nan_f0():
    sf = SpectralFilter(fs=192000)
    audio = np.random.default_rng(0).standard_normal(4096) * 0.05
    f0 = np.array([np.nan, 150.0, 0.0, 160.0])
    h1h2 = np.zeros(4)
    slope = np.full(4, 12.0)  # +12 dB/octave must not overflow at 96 kHz Nyquist
    hnr = np.full(4, 20.0)
    out = sf.process(audio, f0, h1h2, slope, hnr)
    assert out.shape == audio.shape
    assert np.isfinite(out).all()


def test_sc5_tdklatt_resonator_n_samp_one():
    synth = klatt_make({'FS': 10000, 'DUR': 0.0001})
    synth.params['N_SAMP'] = 1
    synth.params['DT'] = 1.0 / 10000
    res = Resonator(synth)
    res.input = np.array([1.0])
    res.output = np.zeros(1)
    res.resonate(np.array([500.0]), np.array([60.0]))
    assert np.isfinite(res.output).all()


def test_sc7_hnr_zero_signal_and_nyquist_bands():
    zeros = np.zeros(4000, dtype=float)
    hnr = compute_hnr(zeros, 8000, 5.0, np.full(10, 150.0), N_periods=5, bands_hz=[500, 1500, 2500, 3500])
    assert np.isnan(hnr['HNR05']).all()

    t = np.arange(4000) / 4000.0
    tone = 0.4 * np.sin(2.0 * np.pi * 150.0 * t)
    hnr_low = compute_hnr(tone, 4000, 5.0, np.full(10, 150.0), N_periods=5, bands_hz=[500, 2500, 3500])
    assert np.isnan(hnr_low['HNR25']).all()
    assert np.isnan(hnr_low['HNR35']).all()


def test_sc8_lip_alignment_leading_silence_nan_lip_stereo_short():
    fs = 1000
    t_a = np.arange(5000) / fs
    burst = np.exp(-0.5 * ((t_a - 3.0) / 0.15) ** 2) * np.sin(2.0 * np.pi * 120.0 * t_a)
    lip_t = np.linspace(2.0, 4.0, 201)
    lip_y = np.exp(-0.5 * ((lip_t - 3.0) / 0.15) ** 2)
    # Leading silence 0..2s must not pull offset away from 0.0 or produce correlation > 1.0
    est = estimate_lip_audio_offset(burst, fs, lip_t, lip_y, search_seconds=1.0)
    assert est.available is True
    assert est.score is not None and est.score <= 1.0 + 1e-6
    assert abs(est.offset_seconds or 0.0) <= 0.02

    # Stereo + NaN lip samples + unsorted lip times should remain robust
    stereo = np.stack([burst, burst], axis=1)
    lip_t_nan = lip_t.copy()
    lip_t_nan[10] = np.nan
    est_s = estimate_lip_audio_offset(stereo, fs, lip_t_nan, lip_y, search_seconds=1.0)
    assert est_s.available is True


def test_sc9_soe_empty_and_short_remove_trend():
    soe, epochs = compute_soe(np.array([]), 16000, 5.0, np.array([150.0]), 5)
    assert np.isnan(soe).all()
    assert epochs.size == 0

    x = np.arange(5, dtype=float)
    detrended = remove_trend(x, 20)
    assert detrended.shape == x.shape
    assert np.isfinite(detrended).all()


def test_sc11_egg_events_bool_diff():
    fs = 10000
    t = np.arange(2000) / fs
    egg = np.sin(2.0 * np.pi * 120.0 * t)
    gci, goi, _ = find_gci_goi_peak_min_criterion(egg, fs, goi_method='scale', criterion_level=0.25)
    assert len(gci) > 0
    assert len(goi) > 0


def test_sc12_symmetric_left_edge_gap_tolerance():
    t = np.array([0.0, 0.5])
    v = np.array([1.0, 2.0])
    target = np.array([0.0 + 5e-11, 0.25, 0.5 - 5e-11])
    out = gap_interpolate(t, v, target, max_gap=0.1)
    assert np.isfinite(out[0])
    assert np.isnan(out[1])
    assert np.isfinite(out[2])

    lip_out = interpolate_lip(
        {'relative_times': [0.0, 0.5], 'area': [1.0, 2.0]},
        target,
        max_gap_s=0.1,
    )
    assert np.isfinite(lip_out['LipArea'][0])
    assert np.isnan(lip_out['LipArea'][1])
    assert np.isfinite(lip_out['LipArea'][2])
