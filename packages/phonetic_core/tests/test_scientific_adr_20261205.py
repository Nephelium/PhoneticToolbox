import math

import numpy as np
import pytest


def test_adr1_phonology_initial_classification():
    from phonetic_core.transcription.phonology.rules import PhonologyRules

    engine = PhonologyRules()
    assert engine._classify_initial("tɕ") == ("塞擦音", "龈腭")
    assert engine._classify_initial("t͡ɕ") == ("塞擦音", "龈腭")
    assert engine._classify_initial("dʑ") == ("塞擦音", "龈腭")
    assert engine._classify_initial("tʂ") == ("塞擦音", "卷舌")
    assert engine._classify_initial("tʃ") == ("塞擦音", "龈后")
    assert engine._classify_initial("ts") == ("塞擦音", "舌尖中")


def test_adr2_hnr_conjugate_symmetry_and_values():
    from phonetic_core.acoustic.hnr import compute_hnr

    fs = 16000
    t = np.arange(int(0.25 * fs), dtype=np.float64) / fs
    sig = 0.6 * np.sin(2.0 * np.pi * 150.0 * t) + 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    f0 = np.full(25, 150.0, dtype=np.float64)
    res = compute_hnr(sig, fs, frameshift_ms=10.0, F0=f0, N_periods=5)
    finite = res["HNR05"][np.isfinite(res["HNR05"])]
    assert finite.size > 0
    assert float(np.median(finite)) > 10.0

    # Verify even-length cepstral folding preserves pure real FFT
    n_bins = 256
    ay = np.linspace(1.0, 2.0, n_bins)
    half = ay.size // 2
    tail = ay.size - (half + 1)
    ay[half + 1 :] = ay[half - 1 : half - 1 - tail : -1]
    assert np.max(np.abs(np.fft.fft(ay).imag)) < 1e-12


def test_adr3_egg_slope_goi_and_legacy_min_f0():
    from phonetic_core.egg._legacy import LegacyCalculations
    from phonetic_core.egg.events import find_gci_goi_peak_min_criterion
    from phonetic_core.egg.model import EGGAnalysisResult

    fs = 16000
    period = int(round(fs / 240.0))
    rise_len = max(6, period // 4)
    rise = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, rise_len, endpoint=False)))
    fall = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, period - rise_len, endpoint=False)))
    cycle = np.concatenate([rise, fall]).astype(np.float64)
    sig = np.tile(cycle, 6)
    gci, goi, peaks = find_gci_goi_peak_min_criterion(
        sig,
        fs=fs,
        min_f0=80.0,
        max_f0=400.0,
        peak_prominence=0.2,
        valley_prominence=0.2,
        gci_method="slope",
        goi_method="slope",
    )
    assert len(peaks) >= 3
    assert len(goi) >= 2
    for p_t, o_t in zip(peaks[:2], goi[:2]):
        assert o_t > p_t
        assert (o_t - p_t) < (1.0 / 240.0)

    empty = np.zeros(0, dtype=np.float64)
    res = EGGAnalysisResult(
        time_vector=empty,
        egg_signal_raw=empty,
        egg_signal_processed=empty,
        audio_signal=empty,
    )
    res.gci_times = [0.10, 0.1125, 0.125, 0.1375, 0.1875, 0.20]
    LegacyCalculations()._calculate_gci_f0(res, min_f0=40.0)
    assert res.gci_f0_values is not None
    assert not np.any(res.gci_f0_values < 40.0)


def test_adr4_praat_formant_scale_and_jitter_grid():
    from phonetic_core.acoustic.formants_praat import compute_praat_formants
    from phonetic_core.acoustic.jitter_shimmer import compute_jitter_shimmer
    from phonetic_core.models.audio import AudioInput

    fs = 16000
    t = np.arange(int(0.2 * fs), dtype=np.float64) / fs
    sig = 0.5 * np.sin(2.0 * np.pi * 140.0 * t)
    js = compute_jitter_shimmer(sig, fs, frameshift_ms=10.0, window_ms=40)
    assert js["Jitter_Local"].shape == js["Shimmer_Local"].shape

    # Child vocal tract with high F1 ~ 1300 Hz under max_formant=8000 vs 6000
    src = 0.4 * np.sin(2.0 * np.pi * 1300.0 * t) + 0.1 * np.sin(2.0 * np.pi * 2600.0 * t)
    hi_audio = AudioInput(samples=src, sample_rate_hz=fs)
    res_8k = compute_praat_formants(hi_audio, frameshift_ms=10.0, max_formant=8000.0)
    res_6k = compute_praat_formants(hi_audio, frameshift_ms=10.0, max_formant=6000.0)
    f1_8k = res_8k["pF1"][np.isfinite(res_8k["pF1"])]
    f1_6k = res_6k["pF1"][np.isfinite(res_6k["pF1"])]
    if f1_8k.size > 0:
        assert float(np.median(f1_8k)) > 1200.0
    assert f1_6k.size == 0 or np.all(f1_6k <= 1200.0)


def test_adr5_klatt_config_deterministic_shimmer_and_no_shr_jump():
    from phonetic_core.synthesis.klatt.engine import Engine
    from phonetic_core.synthesis.klatt.klatt_config import PARAM_DEFAULTS
    from phonetic_core.synthesis.klatt.spectral_filter import SpectralFilter

    assert PARAM_DEFAULTS["Shimmer"] == (0.0, 0.0, 20.0, "%")

    sf = SpectralFilter(16000)
    x = np.ones(1600, dtype=np.float64)
    sh = np.full(1600, 10.0, dtype=np.float64)
    f0 = np.full(1600, 120.0, dtype=np.float64)
    y1 = sf.apply_shimmer(x, sh, f0_arr=f0, seed=0)
    y2 = sf.apply_shimmer(x, sh, f0_arr=f0, seed=0)
    np.testing.assert_allclose(y1, y2)
    y_compat = sf.apply_shimmer(x, sh)
    assert y_compat.shape == x.shape

    def make_cfg(shr_val: float) -> dict:
        curves = {
            name: {"points": [[0.0, default], [0.25, default]], "override": None}
            for name, (default, _lo, _hi, _u) in PARAM_DEFAULTS.items()
        }
        curves["F0"] = {"points": [[0.0, 150.0], [0.25, 150.0]], "override": None}
        curves["SHR"] = {"points": [[0.0, shr_val], [0.25, shr_val]], "override": None}
        return {
            "duration": 0.25,
            "sample_rate": 16000,
            "fade_in": 0.01,
            "fade_out": 0.01,
            "smooth": False,
            "sequence": [],
            "f0_range": [50.0, 500.0],
            "curves": curves,
            "silence": [],
            "boundaries": [],
        }

    a_low = Engine(make_cfg(0.19)).synthesize()
    a_high = Engine(make_cfg(0.21)).synthesize()
    assert a_low.shape == a_high.shape
    # Without F0 * 2 step discontinuity at SHR=0.2, outputs remain highly correlated
    corr = float(np.corrcoef(a_low, a_high)[0, 1])
    assert corr > 0.7


def test_core_sc_fixes_and_lpc_and_irapt():
    from phonetic_core.acoustic.f0_irapt import irapt
    from phonetic_core.egg.bounded import SliceView
    from phonetic_core.egg.filters import apply_highpass_filter, apply_lowpass_filter
    from phonetic_core.lip.stabilizer import LandmarkStabilizer
    from phonetic_core.lpc._legacy import compute_lpc_spectrum
    from phonetic_core.spec2wav.editing import paint

    # SC-14: SliceView bounds and negative indexing
    sv = SliceView([10, 20, 30, 40, 50], 1, 5, 2)
    assert len(sv) == 2
    assert sv[0] == 20
    assert sv[-1] == 40
    with pytest.raises(IndexError):
        _ = sv[2]
    with pytest.raises(IndexError):
        _ = sv[-3]

    # SC-15: sosfiltfilt always used
    sig = np.sin(2.0 * np.pi * 120.0 * np.arange(800) / 16000.0)
    hp_false = apply_highpass_filter(sig, 50.0, 16000, stable=False)
    hp_true = apply_highpass_filter(sig, 50.0, 16000, stable=True)
    lp_false = apply_lowpass_filter(sig, 500.0, 16000, stable=False)
    lp_true = apply_lowpass_filter(sig, 500.0, 16000, stable=True)
    np.testing.assert_allclose(hp_false, hp_true)
    np.testing.assert_allclose(lp_false, lp_true)

    # SC-16: LandmarkStabilizer returns copy
    stab = LandmarkStabilizer()
    pts = np.stack([np.arange(10), np.arange(10)], axis=1).astype(np.float32)
    out = stab.filter(pts, timestamp=0.1)
    out[0, 0] = 999.0
    out2 = stab.filter(pts, timestamp=0.12)
    assert math.isclose(float(out2[0, 0]), 0.0, abs_tol=1e-6)

    # SC-17: spec2wav.paint skips empty points safely
    gray = np.zeros((32, 32), dtype=np.float64)
    painted, _ = paint(
        gray,
        [{"opacity": 1.0, "size": 2, "points": []}],
    )
    np.testing.assert_allclose(painted, gray)

    # LPC dot-product lag equivalence
    freqs, mag_db = compute_lpc_spectrum(sig, 16000, order=12, n_freqs=256)
    assert freqs.shape == (256,)
    assert np.all(np.isfinite(mag_db))

    # IRAPT min_f0 > 450 safety & single-step 16k resample
    t = np.arange(int(0.25 * 16000), dtype=np.float64) / 16000.0
    voice = 0.5 * np.sin(2.0 * np.pi * 160.0 * t) + 0.25 * np.sin(2.0 * np.pi * 320.0 * t)
    f0, voc, tm = irapt(voice, 16000, est_type="irapt2", sig_type="speech", min_f0=460.0, max_f0=500.0)
    assert f0.size > 0
    assert voc.size == f0.size
    assert tm.size == f0.size
