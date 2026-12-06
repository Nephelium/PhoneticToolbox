"""Scientific & numerical invariants for PhoneticToolbox v3 core (Wave 2)."""
import threading
import numpy as np
import pytest

from phonetic_core.acoustic.energy import compute_energy, compute_rms
from phonetic_core.acoustic.lip import interpolate_lip
from phonetic_core.acoustic.neural import NeuralPitch
from phonetic_core.acoustic.shr import compute_shr
from phonetic_core.acoustic.spectral_slope import compute_spectral_slope
from phonetic_core.egg.errors import EggError
from phonetic_core.egg.export_series import batch_columns
from phonetic_core.egg.f0 import praat_pitch
from phonetic_core.egg.model import EGGAnalysisResult
from phonetic_core.lip.alignment import estimate_lip_audio_offset, estimate_lip_audio_offset_seconds
from phonetic_core.models.acoustic import AcousticConfig
from phonetic_core.models.associations import AcousticAssociations
from phonetic_core.models.audio import AudioInput
from phonetic_core.ports.acoustic import AcousticBackends
from phonetic_core.services.acoustic import analyze_audio
from phonetic_core.services.acoustic_stream import iter_parameters


def test_s1_s9_egg_model_and_batch_export_separate_gci_and_praat_tracks():
    fs = 16000
    t = np.arange(fs) / fs
    audio = 0.5 * np.sin(2 * np.pi * 120 * t)
    gci = np.arange(0.05, 0.95, 1.0 / 120.0)
    goi = gci + 0.004
    peaks = gci + 0.002
    res = EGGAnalysisResult(
        time_vector=t,
        egg_signal_raw=audio,
        egg_signal_processed=audio,
        audio_signal=audio,
        gci_times=gci.tolist(),
        goi_times=goi.tolist(),
        peak_times=peaks.tolist(),
        gci_f0_times=(gci[:-1] + gci[1:]) / 2,
        gci_f0_values=np.full(len(gci) - 1, 121.5),
        egg_praat_f0_times=np.arange(0.05, 0.95, 0.01),
        egg_praat_f0_values=np.full(90, 119.0),
        fs=fs,
    )
    _, cols_gci, _ = batch_columns(res, keep_praat=False, keep_gci=True, egg_f0_method='gci/1')
    _, cols_praat, _ = batch_columns(res, keep_praat=False, keep_gci=True, egg_f0_method='praat/2')
    assert 'F0_GCI (Hz)' in cols_gci and 'F0_EGG_Praat (Hz)' not in cols_gci
    assert 'F0_EGG_Praat (Hz)' in cols_praat and 'F0_GCI (Hz)' not in cols_praat
    assert np.nanmedian(cols_gci['F0_GCI (Hz)']) == pytest.approx(121.5, abs=1e-6)
    assert np.nanmedian(cols_praat['F0_EGG_Praat (Hz)']) == pytest.approx(119.0, abs=1e-6)


def test_s2_spectral_slope_uses_exact_rfft_frequencies_for_even_and_odd_windows(monkeypatch):
    fs = 16000
    t = np.arange(1600) / fs
    y = np.random.default_rng(42).normal(0, 0.1, 1600) + np.sin(2 * np.pi * 4960 * t)
    f0 = np.full(20, 400.0)
    slope = compute_spectral_slope(y, fs, 5.0, f0, min_pitch=75.0, max_freq=5000.0, N_periods=5)
    assert slope[10] == pytest.approx(1.5439, abs=1e-3)

    # Odd window length (201 samples) must align exact rfftfreq bins rather than linspace(0, fs/2)
    import phonetic_core.acoustic.spectral_slope as slope_mod
    seg = y[700:901]
    assert seg.size == 201
    monkeypatch.setattr(slope_mod, 'segment_for_frame', lambda *a, **k: seg)
    slope_odd = compute_spectral_slope(y, fs, 5.0, np.array([400.0]), min_pitch=75.0, max_freq=5000.0, N_periods=5)
    Y = np.fft.rfft(seg * np.hamming(seg.size))
    mags = 20.0 * np.log10(np.abs(Y) + 1e-12)
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / fs)
    msk = (freqs > 75.0) & (freqs < 5000.0) & (mags > (np.max(mags) - 50.0))
    expected_odd = float(np.polyfit(np.log10(freqs[msk]), mags[msk], 1)[0])
    assert slope_odd[0] == pytest.approx(expected_odd, abs=1e-9)


def test_spectral_zero_guard_keeps_nonzero_impulses_at_any_level():
    from phonetic_core.acoustic.spectral_batch import compute_spectral_features_batch
    fs = 16000
    f0 = np.full(20, 200.)
    samples = np.zeros(3200)
    for amplitude in (0., 1e-16, 1.):
        samples[800] = amplitude
        peaks = compute_spectral_features_batch(samples, fs, 5., f0, f0, f0, f0, 5, missing_zero_windows=True)
        slope = compute_spectral_slope(samples, fs, 5., f0)[10]
        if amplitude == 0:
            assert np.isnan(slope)
            assert all(np.isnan(values[10]) for values in peaks.values())
            legacy = compute_spectral_features_batch(samples, fs, 5., f0, f0, f0, f0, 5)
            assert legacy['H1'][10] == -240.  # M06 extraction revision 3.
        else:
            # A single impulse has the same magnitude at every frequency.
            assert slope == pytest.approx(0., abs=1e-9)
            for values in peaks.values():
                assert values[10] == pytest.approx(20*np.log10(amplitude+1e-12), abs=1e-9)


def test_s3_stream_native_egg_praat_and_swift_observations_do_not_overlap():
    fs = 16000
    n = fs * 21
    tt = np.arange(n) / fs
    stereo = np.stack([0.6 * np.sin(2 * np.pi * 100 * tt), 0.2 * np.sin(2 * np.pi * 200 * tt)], axis=1)

    def fake_swift(audio, low, high, *, check=None):
        count = max(1, len(audio.samples) // 256)
        return NeuralPitch(np.arange(count) * 0.016, np.full(count, 200.0), np.full(count, 0.95))

    cfg = AcousticConfig(selected_parameter_keys=('sF0', 'Intensity'), use_reaper=False, only_voiced=False, smooth_win_size=1)
    opts = {
        'audio_channel': 1,
        'egg': {
            'egg_channel': 0,
            'highpass_cutoff': 25.0,
            'lowpass_cutoff': 3000.0,
            'gci_method': 'scale',
            'goi_method': 'scale',
            'auto_prominence': True,
            'peak_prominence': 0.05,
            'valley_prominence': 0.05,
            'f0_method': 'praat/2',
            'storage': 'cycles',
            'derived': False,
            'max_gap_ms': 40.0,
            'smooth_ms': 0.0,
            'silence_threshold': 0.03,
        },
    }
    egg_events = []
    swift_events = []
    for kind, _, meta in iter_parameters(lambda a, b: stereo[a:b], n, fs, 2, cfg, opts, backends=AcousticBackends(swift=fake_swift)):
        if kind == 'params':
            for ev in meta['backends']:
                if ev.get('stage') == 'egg_praat':
                    egg_events.append(ev)
                elif ev.get('stage') == 'swift':
                    swift_events.append(ev)

    assert len(egg_events) == 2 and len(swift_events) == 2
    for events in (egg_events, swift_events):
        all_t = []
        for ev in events:
            t_arr = np.asarray(ev['times_s'], dtype=float)
            assert len(t_arr) == len(ev['f0_hz'])
            assert np.all(t_arr >= ev['owned_start_s'] - 1e-12)
            assert np.all(t_arr < ev['owned_end_s'] - 1e-12)
            all_t.extend(ev['times_s'])
        all_t_arr = np.asarray(all_t, dtype=float)
        assert np.all(np.diff(all_t_arr) > 0)
        assert len(set(np.round(all_t_arr, 7))) == len(all_t_arr)

    # SwiftF0 timestamps across the 20 s block boundary maintain exact 16 ms spacing (no 8 ms phase shift)
    swift_all = np.concatenate([np.asarray(ev['times_s'], dtype=float) for ev in swift_events])
    np.testing.assert_allclose(np.diff(swift_all), 0.016, atol=1e-9)


def test_s4_lip_alignment_rejects_uninformative_inputs_and_preserves_valid_offsets():
    sr = 8000
    t_lip = np.arange(150) / 30.0
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 0.2, sr * 5)

    res_silent = estimate_lip_audio_offset(np.zeros(sr * 5), sr, t_lip, np.sin(t_lip))
    assert res_silent.available is False and res_silent.reason == 'silent_audio'
    assert estimate_lip_audio_offset_seconds(np.zeros(sr * 5), sr, t_lip, np.sin(t_lip)) == 0.0

    res_flat = estimate_lip_audio_offset(noise, sr, t_lip, np.ones_like(t_lip))
    assert res_flat.available is False and res_flat.reason == 'flat_lip_signal'

    res_nan = estimate_lip_audio_offset(noise, sr, t_lip, np.full_like(t_lip, np.nan))
    assert res_nan.available is False and res_nan.reason == 'insufficient_overlap'

    # Valid positive, negative, and true-zero offsets using burst envelopes
    t_audio = np.arange(sr * 6) / sr
    def pulse_env(t_axis):
        return np.exp(-((t_axis - 2.0) / 0.18) ** 2) + 0.7 * np.exp(-((t_axis - 3.6) / 0.14) ** 2)

    audio_sig = pulse_env(t_audio) * np.sin(2 * np.pi * 220 * t_audio)
    lip_grid = np.arange(0.0, 6.0, 1.0 / 30.0)
    for true_offset in (0.35, -0.25, 0.0):
        lip_open = pulse_env(lip_grid + true_offset)
        est = estimate_lip_audio_offset(audio_sig, sr, lip_grid, lip_open)
        assert est.available is True and est.reason is None
        assert est.offset_seconds == pytest.approx(true_offset, abs=0.015)


def test_s5_s10_s12_selective_dependencies_swift_selection_masking_and_frame_count(monkeypatch):
    fs = 16000
    # S5: 20 ms pure Intensity succeeds without Praat F0 or Formants
    n20 = int(fs * 0.02)
    y20 = 0.5 * np.sin(2 * np.pi * 200 * np.arange(n20) / fs)
    import phonetic_core.services.acoustic as mod
    cfg_int = AcousticConfig(selected_parameter_keys=('Intensity',), use_reaper=False, only_voiced=False, smooth_win_size=1)
    with monkeypatch.context() as mp:
        mp.setattr(mod, 'compute_praat_f0_track', lambda *a, **k: (_ for _ in ()).throw(AssertionError('pF0 not needed')))
        mp.setattr(mod, 'compute_praat_formants', lambda *a, **k: (_ for _ in ()).throw(AssertionError('formants not needed')))
        res20 = analyze_audio(AudioInput(y20, fs), cfg_int, selective=True)
    df20 = res20.to_dataframe()
    assert list(df20.columns) == ['Time_s', 'Intensity']
    assert len(df20) == 4 and df20['Intensity'].notna().all()

    # S10: requesting ['H1_sF0'] must NOT leak sF0 or other *_sF0 columns, and sF0 obeys silence_mask
    t1 = np.arange(fs) / fs
    y1 = np.zeros(fs)
    y1[:fs // 2] = 0.5 * np.sin(2 * np.pi * 200 * t1[:fs // 2])

    def fake_swift(audio, low, high, *, check=None):
        count = max(1, len(audio.samples) // 256)
        return NeuralPitch(np.arange(count) * 0.016, np.full(count, 200.0), np.full(count, 0.95))

    res_h1 = analyze_audio(
        AudioInput(y1, fs),
        AcousticConfig(selected_parameter_keys=('H1_sF0',), use_reaper=False, only_voiced=False, smooth_win_size=1),
        backends=AcousticBackends(swift=fake_swift),
        selective=True,
    )
    assert list(res_h1.to_dataframe().columns) == ['Time_s', 'H1_sF0']

    res_sil = analyze_audio(
        AudioInput(y1, fs),
        AcousticConfig(selected_parameter_keys=('sF0', 'Intensity'), use_reaper=False, only_voiced=False, silence_threshold=0.03, smooth_win_size=1),
        backends=AcousticBackends(swift=fake_swift),
        selective=True,
    )
    df_sil = res_sil.to_dataframe()
    assert df_sil.loc[df_sil['Time_s'] > 0.55, 'sF0'].notna().sum() == 0

    # S10: only_voiced=True includes sF0 in voiced_any when sF0 is selected
    res_voiced = analyze_audio(
        AudioInput(y1, fs),
        AcousticConfig(selected_parameter_keys=('sF0', 'Intensity'), use_reaper=False, only_voiced=True, smooth_win_size=1),
        backends=AcousticBackends(swift=fake_swift),
        selective=True,
    )
    assert res_voiced.to_dataframe().loc[res_voiced.to_dataframe()['Time_s'] < 0.45, 'Intensity'].notna().all()

    # S12: 1.0035 s audio produces authoritative frame count without trailing NaN Intensity
    n_frac = int(fs * 1.0035)
    y_frac = 0.5 * np.sin(2 * np.pi * 200 * np.arange(n_frac) / fs)
    res_frac = analyze_audio(AudioInput(y_frac, fs), cfg_int, selective=True)
    df_frac = res_frac.to_dataframe()
    assert len(df_frac) == 200 and df_frac['Intensity'].notna().all()

    # S12: analyze_audio lip smoothing matches gap-preserving interpolate_lip (never bridges NaN gaps)
    lip_dict = {
        'relative_times': np.arange(0.0, 1.01, 0.05).tolist(),
        'open': [0.5] * 6 + [np.nan] * 9 + [0.8] * 6,
    }
    res_lip = analyze_audio(
        AudioInput(y_frac, fs),
        AcousticConfig(selected_parameter_keys=('LipOpen',), use_reaper=False, only_voiced=False, smooth_win_size=1, lip_smooth_win_size=5),
        associations=AcousticAssociations(lip=lip_dict),
        selective=True,
    )
    expected_lip = interpolate_lip(lip_dict, res_lip.time_axis, smooth_win=5)['LipOpen']
    np.testing.assert_allclose(res_lip.to_dataframe()['LipOpen'].to_numpy(), expected_lip, equal_nan=True)


def test_s6_odd_energy_and_rms_windows_include_all_samples():
    fs = 22050
    z = np.zeros(3000)
    z[1322] = 1.0  # 441st sample of frame k=1 (mid=1102, window=[882, 1323))
    energy = compute_energy(z, fs, 50.0, np.zeros(3), energy_window_ms=20.0)
    rms = compute_rms(z, fs, 50.0, np.zeros(3), window_ms=20.0)
    assert energy[1] == pytest.approx(67.5350, abs=1e-3)
    assert rms[1] == pytest.approx(1.0 / 21.0, abs=1e-6)


def test_s8_egg_praat_pitch_handles_short_audio_consistently_across_floors():
    fs = 16000
    short = 0.4 * np.sin(2 * np.pi * 180 * np.arange(320) / fs)
    for floor in (30.0, 60.0, 75.0, 140.0):
        track = praat_pitch(short, fs, pitch_floor=floor, pitch_ceiling=600.0)
        assert len(track.times) == 0 and len(track.values) == 0
    with pytest.raises(EggError, match='invalid_pitch_range'):
        praat_pitch(np.zeros(fs), fs, pitch_floor=500.0, pitch_ceiling=100.0)


def test_s11_stream_ef0_respects_smoothing_storage_and_cycle_silence_mask():
    fs = 16000
    tt = np.arange(fs * 2) / fs
    egg_sig = 0.6 * np.sin(2 * np.pi * (120 * tt + 6 * np.sin(2 * np.pi * 7 * tt)))
    aud_sig = np.zeros_like(tt)
    aud_sig[:fs] = 0.4 * np.sin(2 * np.pi * 200 * tt[:fs])  # second half silent!
    stereo = np.stack([egg_sig, aud_sig], axis=1)

    def run(storage, smooth_ms):
        cfg = AcousticConfig(selected_parameter_keys=('Intensity',), use_reaper=False, only_voiced=False, smooth_win_size=1)
        opts = {
            'audio_channel': 1,
            'egg': {
                'egg_channel': 0,
                'highpass_cutoff': 25.0,
                'lowpass_cutoff': 3000.0,
                'gci_method': 'scale',
                'goi_method': 'scale',
                'auto_prominence': True,
                'peak_prominence': 0.05,
                'valley_prominence': 0.05,
                'f0_method': 'praat/2',
                'storage': storage,
                'derived': False,
                'max_gap_ms': 40.0,
                'smooth_ms': smooth_ms,
                'silence_threshold': 0.05,
            },
        }
        out = {}
        for kind, arrs, _ in iter_parameters(lambda a, b: stereo[a:b], len(stereo), fs, 2, cfg, opts):
            out[kind] = arrs
        return out

    r_raw = run('aligned', 0.0)
    r_smooth = run('aligned', 50.0)
    # Cycle-table eF0 must be masked in silent half (t > 1.05 s)
    cyc = r_raw['egg_cycles']
    silent_cycles = cyc['F0_Time_s'] > 1.05
    assert silent_cycles.any() and np.isnan(cyc['eF0'][silent_cycles]).all()
    # Aligned eF0 must actually reflect smooth_ms > 0
    assert not np.allclose(r_raw['params']['eF0'], r_smooth['params']['eF0'], equal_nan=True)
    # Cycles-only storage must not force eF0 into params table
    r_cycles_only = run('cycles', 0.0)
    assert 'eF0' not in r_cycles_only['params']


def test_s13_shr_16khz_low_f0_has_no_fft_resolution_blind_spot():
    fs = 16000
    t = np.arange(fs) / fs
    for f0 in (80.0, 140.0):
        y = np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(2 * np.pi * 2 * f0 * t) + 0.3 * np.sin(2 * np.pi * 0.5 * f0 * t)
        out = compute_shr(y, fs, 10.0, np.full(80, f0), 60.0, 500.0)
        assert np.nanmedian(out[5:70]) == pytest.approx(0.3, abs=0.05)


def test_lip_interpolation_does_not_bridge_gaps_exceeding_200ms():
    data = {
        'relative_times': list(range(11)),
        'open': [0.0] + [np.nan] * 9 + [1.0],
    }
    target = np.arange(0.0, 10.1, 1.0)
    out = interpolate_lip(data, target)['LipOpen']
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(1.0)
    assert np.isnan(out[1:-1]).all()

    # Short gap (150 ms <= 200 ms) interpolates normally
    short_data = {
        'relative_times': [0.0, 0.05, 0.10, 0.15, 0.20],
        'open': [0.0, np.nan, np.nan, 0.6, 0.8],
    }
    out_short = interpolate_lip(short_data, np.array([0.0, 0.075, 0.15, 0.20]))['LipOpen']
    np.testing.assert_allclose(out_short, [0.0, 0.3, 0.6, 0.8], atol=1e-9)


def test_r9_r14_vocal_document_v12_gating_and_preset_adaptation_guards():
    from pathlib import Path
    from phonetic_core.vocal_tract.document import make_document, sequence_document
    from phonetic_core.vocal_tract.engine import Engine
    from phonetic_core.vocal_tract.preset_adaptation import adapted_library
    from phonetic_core.vocal_tract.preset_library import initial_library

    resources = Path(__file__).resolve().parents[2] / 'resources/vocal_tract/native'
    jd2 = Engine('JD2', resource_dir=resources)
    try:
        jd2_a = list(jd2.presets['a'])
        base_frame = {
            'params': jd2_a,
            'lip_width': 1.0,
            'f0': 120.0,
            'duration': 0.2,
            'name': 'a',
            'preset': 'a',
        }
        # Plain frame stays v8
        plain_doc = make_document(jd2, [base_frame], [])
        assert plain_doc['version'] == 8

        # High F0 (>350 Hz), f0_points, or trill require v12 and reject downgraded v8/v11
        high_f0_doc = make_document(jd2, [{**base_frame, 'f0': 420.0}], [])
        assert high_f0_doc['version'] == 12
        assert sequence_document(jd2, high_f0_doc)['frames'][0]['f0'] == 420.0
        with pytest.raises(ValueError, match='版本 12'):
            sequence_document(jd2, {**high_f0_doc, 'version': 8})

        trill_doc = make_document(jd2, [{**base_frame, 'trill': 'alveolar'}], [])
        assert trill_doc['version'] == 12
        with pytest.raises(ValueError, match='版本 12'):
            sequence_document(jd2, {**trill_doc, 'version': 11})

        points_doc = make_document(jd2, [{**base_frame, 'f0_points': [[0.0, 120.0], [1.0, 200.0]]}], [])
        assert points_doc['version'] == 12
        with pytest.raises(ValueError, match='版本 12'):
            sequence_document(jd2, {**points_doc, 'version': 8})

        # Non-list frames / non-dict controls raise ValueError cleanly (no AttributeError/TypeError)
        with pytest.raises(ValueError):
            sequence_document(jd2, {**plain_doc, 'frames': 'bad'})
        with pytest.raises(ValueError):
            sequence_document(jd2, {**plain_doc, 'global_controls': ['bad']})
    finally:
        jd2.close()

    w02 = Engine('W02', resource_dir=resources)
    try:
        # preset_adaptation handles preset=None and non-dict inputs with ValueError (never AttributeError)
        lib = initial_library([], [])
        src_none_preset = {
            'id': 'custom',
            'name': 'test',
            'presets': [{
                'id': 'p1',
                'name': 'a',
                'params': jd2_a,
                'preset': None,
            }],
            'favorites': [],
        }
        adapted = adapted_library(w02, lib, src_none_preset, 'adapted')
        assert adapted['sets'][-1]['presets'][0]['preset'] == ''
        with pytest.raises(ValueError):
            adapted_library(w02, lib, 'not-a-dict', 'bad')
    finally:
        w02.close()


def test_r9_session_inversion_restores_live_tube_and_trill_validates_before_mutation():
    from pathlib import Path
    from phonetic_core.vocal_tract.engine import Engine
    from phonetic_core.vocal_tract.session import Runtime

    resources = Path(__file__).resolve().parents[2] / 'resources/vocal_tract/native'
    jd2 = Engine('JD2', resource_dir=resources)
    try:
        class StubLive:
            def __init__(self, params):
                self.params = np.asarray(params, dtype=float)
                self.f0 = 120.0
                self.lip_width = 1.0
                self.larynx_height = 0.0
                self.tongue_shape = [0.0, 0.0, 0.0, 0.0]
                self.lip_shape = [0.0, 0.0, 0.0, 0.0]
                self.source = {'mode': 'voiced', 'pressure_pa': 800.0, 'opening_mm': 0.2, 'posterior_gap_mm2': 3.0, 'vibration': 1.0}
                self.tube = None
                self.pitch_gain = 1.0
                self.trill_cycle = None
                self.stopped = 0

            def stop(self):
                self.stopped += 1

            def start(self, *a, **k):
                pass

            def state(self):
                return {'running': False}

            def update_monitor(self, *a, **k):
                pass

            def set_perturbation(self, *a, **k):
                pass

        class StubProfile:
            def load(self, *a, **k):
                return {}

            def save(self, *a, **k):
                pass

        live = StubLive(jd2.presets['a'])
        rt = Runtime(jd2, StubProfile(), live)
        # Invalid trill on pose must NOT mutate section_count or manual_root
        before_count = jd2.section_count
        before_manual = jd2.manual_root
        with pytest.raises(ValueError, match='颤音'):
            rt.invoke('pose', {
                'params': jd2.presets['a'],
                'revision': 1,
                'section_count': 65 if before_count != 65 else 129,
                'manual_root': not before_manual,
                'trill': 'not-a-valid-trill',
            })
        assert jd2.section_count == before_count
        assert jd2.manual_root == before_manual

        # formants/reference rejects non-list poses cleanly and restores live tube & section_count
        with pytest.raises(ValueError, match='每批参考构型须为 1 至 8 个'):
            rt.invoke('formants/reference', {'speaker': 'JD2', 'poses': 'bad'})

        prepare_calls = []
        orig_prepare = jd2.prepare_tube
        def spy_prepare(*args, **kwargs):
            prepare_calls.append(args)
            return orig_prepare(*args, **kwargs)
        jd2.prepare_tube = spy_prepare
        out = rt.invoke('formants/reference', {'speaker': 'JD2', 'poses': [{'params': jd2.presets['i']}]})
        assert len(out['resonances']) == 1
        assert jd2.section_count == before_count
        assert jd2.manual_root == before_manual
        assert len(prepare_calls) >= 1
        np.testing.assert_allclose(prepare_calls[-1][0], live.params)
    finally:
        jd2.close()
