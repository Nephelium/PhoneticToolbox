from __future__ import annotations

from dataclasses import dataclass
import numpy as np

MIN_STD = 1e-9
MIN_CORRELATION = 0.05
MIN_PROMINENCE = 0.02
TIE_TOLERANCE = 1e-6
RIVAL_EXCLUSION_S = 0.05


@dataclass(frozen=True)
class LipAlignmentEstimate:
    """Structured correlation-based lip/audio offset estimate."""

    available: bool
    offset_seconds: float | None
    reason: str | None = None
    score: float | None = None
    prominence: float | None = None
    overlap_seconds: float = 0.0


def estimate_lip_audio_offset(
    audio_samples: np.ndarray,
    sample_rate: int,
    lip_times: np.ndarray,
    lip_open: np.ndarray,
    search_seconds: float = 2.0,
) -> LipAlignmentEstimate:
    """Estimate lip-to-audio offset with validity guards for uninformative inputs.

    Correlation suggestion only, not a physiological synchronization truth.
    Returns ``available=False`` with an explicit ``reason`` whenever the audio
    envelope or lip openness lacks variance, valid overlap is too short, or
    no discernible correlation peak exists.
    """
    audio_arr = np.asarray(audio_samples, dtype=np.float64)
    if audio_arr.ndim == 2:
        axis = 1 if audio_arr.shape[1] <= audio_arr.shape[0] else 0
        audio_arr = np.mean(audio_arr, axis=axis)
    elif audio_arr.ndim > 2:
        return LipAlignmentEstimate(False, None, "insufficient_input")
    lip_t = np.asarray(lip_times, dtype=np.float64)
    lip_y = np.asarray(lip_open, dtype=np.float64)
    if (
        audio_arr.size < 8
        or lip_t.size < 8
        or lip_y.size < 8
        or sample_rate <= 0
        or not np.isfinite(search_seconds)
        or search_seconds <= 0.0
    ):
        return LipAlignmentEstimate(False, None, "insufficient_input")

    if not np.isfinite(audio_arr).all():
        return LipAlignmentEstimate(False, None, "silent_audio")

    audio = np.abs(audio_arr)
    win = max(1, min(audio.size, int(round(0.01 * sample_rate))))
    env = np.convolve(audio, np.ones(win, dtype=np.float64) / float(win), mode="same")
    audio_t = np.arange(len(env), dtype=np.float64) / float(sample_rate)

    if float(np.max(audio)) <= MIN_STD or float(np.std(env)) <= MIN_STD:
        return LipAlignmentEstimate(False, None, "silent_audio")

    n = min(lip_t.size, lip_y.size)
    lip_t = lip_t[:n]
    lip_y = lip_y[:n]
    if n < 8:
        return LipAlignmentEstimate(False, None, "insufficient_input")

    finite_lip = np.isfinite(lip_t) & np.isfinite(lip_y)
    if int(np.count_nonzero(finite_lip)) < 8:
        return LipAlignmentEstimate(False, None, "insufficient_overlap")
    clean_t = lip_t[finite_lip]
    clean_y = lip_y[finite_lip]
    order = np.argsort(clean_t, kind="mergesort")
    clean_t = clean_t[order]
    clean_y = clean_y[order]
    if float(np.std(clean_y)) <= MIN_STD:
        return LipAlignmentEstimate(False, None, "flat_lip_signal")

    t0 = max(float(audio_t[0]), float(clean_t[0]) - search_seconds)
    t1 = min(float(audio_t[-1]), float(clean_t[-1]) + search_seconds)
    if t1 - t0 <= 1.0:
        return LipAlignmentEstimate(False, None, "insufficient_overlap")

    grid_fs = 200.0
    grid = np.arange(t0, t1, 1.0 / grid_fs, dtype=np.float64)
    if grid.size < 100:
        return LipAlignmentEstimate(False, None, "insufficient_overlap")

    audio_raw = np.interp(grid, audio_t, env)
    audio_std = float(np.std(audio_raw))
    if not np.isfinite(audio_std) or audio_std <= MIN_STD:
        return LipAlignmentEstimate(False, None, "silent_audio")

    evaluated: list[tuple[float, float, int]] = []
    had_flat_lip = False
    had_flat_audio = False
    for off in np.arange(-search_seconds, search_seconds + 0.0001, 0.005):
        shifted = np.interp(grid, clean_t + off, clean_y, left=np.nan, right=np.nan)
        valid = np.isfinite(shifted)
        count = int(np.count_nonzero(valid))
        if count < 100:
            continue
        lv_raw = shifted[valid]
        av_raw = audio_raw[valid]
        if float(np.std(lv_raw)) <= MIN_STD:
            had_flat_lip = True
            continue
        av_std = float(np.std(av_raw))
        if av_std <= MIN_STD:
            had_flat_audio = True
            continue
        lv = (lv_raw - float(np.mean(lv_raw))) / (float(np.std(lv_raw)) + 1e-12)
        av = (av_raw - float(np.mean(av_raw))) / (av_std + 1e-12)
        score = float(np.mean(av * lv))
        if np.isfinite(score):
            evaluated.append((float(off), score, count))

    if not evaluated:
        if had_flat_lip:
            return LipAlignmentEstimate(False, None, "flat_lip_signal")
        if had_flat_audio:
            return LipAlignmentEstimate(False, None, "silent_audio")
        return LipAlignmentEstimate(False, None, "insufficient_overlap")

    best_offset, best_score, best_count = max(evaluated, key=lambda item: item[1])
    overlap_s = best_count / grid_fs
    median_score = float(np.median([item[1] for item in evaluated]))
    prominence = best_score - median_score
    far_scores = [item[1] for item in evaluated if abs(item[0] - best_offset) > RIVAL_EXCLUSION_S]

    if best_score < MIN_CORRELATION or prominence < MIN_PROMINENCE:
        return LipAlignmentEstimate(
            False, None, "ambiguous_peak", score=best_score, prominence=prominence, overlap_seconds=overlap_s
        )
    if far_scores and (best_score - max(far_scores)) <= TIE_TOLERANCE:
        return LipAlignmentEstimate(
            False, None, "ambiguous_peak", score=best_score, prominence=prominence, overlap_seconds=overlap_s
        )

    return LipAlignmentEstimate(
        True,
        best_offset,
        None,
        score=best_score,
        prominence=prominence,
        overlap_seconds=overlap_s,
    )


# Original V2 signature retained for backward compatibility; delegates to validated estimator.
def estimate_lip_audio_offset_seconds(
    audio_samples: np.ndarray,
    sample_rate: int,
    lip_times: np.ndarray,
    lip_open: np.ndarray,
    search_seconds: float = 2.0,
) -> float:
    estimate = estimate_lip_audio_offset(
        audio_samples, sample_rate, lip_times, lip_open, search_seconds=search_seconds
    )
    if not estimate.available or estimate.offset_seconds is None:
        return 0.0
    return estimate.offset_seconds
