# M01-B source_ids: SRC-VOICESAUCE; migration evidence: docs/modules/evidence/M01-core-migration.json
import numpy as np
from .common import frame_sample_index

def compute_energy(
    y: np.ndarray,
    fs: int,
    frameshift_ms: float,
    F0: np.ndarray,
    energy_window_ms: float = 20.0,
    Nperiods_EC: float = 5.0, # Not used in Energy calculation but usually part of config
) -> np.ndarray:
    """
    Compute rectangular-window intensity relative to 20 micropascals.
    Samples are interpreted as pressure in Pa, as in Praat. This retains the
    existing window/time grid, not Praat's full weighted-window algorithm.
    An uncalibrated recording does not establish physical sound pressure.

    Args:
        y: Audio signal.
        fs: Sampling rate.
        frameshift_ms: Frame shift in ms.
        F0: F0 track (used to align frames, although energy is usually window-based).
        energy_window_ms: Window size in ms.

    Returns:
        Intensity array in dB; zero-power/empty windows are missing (NaN).
    """
    # Praat uses a minimum pitch to determine window size if not specified,
    # but here we use energy_window_ms (default 20ms is standard for energy).
    # Praat uses 3.2 / min_pitch (e.g. 3.2/100 = 0.032s = 32ms).

    win = int(round(fs / 1000.0 * energy_window_ms))
    nf = len(F0)
    Ewin = np.full(nf, np.nan, dtype=float)

    calibration_db = -10 * np.log10((20e-6) ** 2)

    for k in range(nf):
        # Define full win-sample centered window before clipping to recording bounds.
        mid_point = frame_sample_index(fs, frameshift_ms, k)
        start_raw = mid_point - win // 2
        end_raw = start_raw + win
        start_idx = max(0, start_raw)
        end_idx = min(len(y), end_raw)

        seg = y[start_idx:end_idx]

        if seg.size > 0:
            mean_sq = np.mean(seg * seg)
            if mean_sq > 0:
                val_db = 10.0 * np.log10(mean_sq) + calibration_db
                Ewin[k] = val_db
            else:
                Ewin[k] = np.nan
        else:
            Ewin[k] = np.nan

    return Ewin

def compute_rms(
    y: np.ndarray,
    fs: int,
    frameshift_ms: float,
    F0: np.ndarray,
    window_ms: float = 20.0,
) -> np.ndarray:
    """Compute Root Mean Square (RMS) amplitude."""
    frame_shift = fs / 1000.0 * frameshift_ms
    win_samples = int(round(fs / 1000.0 * window_ms))
    if frame_shift <= 0 or win_samples <= 0:
        raise ValueError("frameshift_ms 和 window_ms 必须产生至少一个采样点")

    rms = np.full(len(F0), np.nan, dtype=float)
    for index in range(len(F0)):
        center = frame_sample_index(fs, frameshift_ms, index)
        start_raw = center - win_samples // 2
        end_raw = start_raw + win_samples
        start = max(0, start_raw)
        end = min(len(y), end_raw)
        segment = np.asarray(y[start:end], dtype=float)
        if segment.size:
            rms[index] = float(np.sqrt(np.mean(segment * segment)))
    return rms
