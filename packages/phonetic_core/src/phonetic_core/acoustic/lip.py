# M01-B source_ids: SRC-VOICESAUCE; migration evidence: docs/modules/evidence/M01-core-migration.json
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass

DEFAULT_MAX_LIP_GAP_S = 0.2


@dataclass(frozen=True)
class LipTimeAxis:
    times: np.ndarray
    indices: np.ndarray
    sample_count: int
    manual_offset: float


def resolve_lip_time_axis(data: dict, companion_start=None) -> LipTimeAxis:
    """Resolve audio-relative times, excluding the separately stored offset.

    Prefer the first audio frame in metadata, then the timestamps companion.
    Preserve measured audio/lip delay even in legacy recordings. Only legacy
    relative-only recordings are rebased to zero when no audio anchor exists.
    Both the web editor and parameter export must use this same contract.
    """
    if not isinstance(data, dict):
        raise ValueError("Lip recording must be a dictionary")
    metadata = data.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    manual_offset = float(metadata.get("lip_manual_offset", 0.0) or 0.0)
    if not np.isfinite(manual_offset):
        raise ValueError("Lip offset must be finite")

    def finite_number(value):
        try:
            number = float(value)
            return number if np.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    anchor = finite_number(metadata.get("audio_first_frame_time"))
    if anchor is None:
        anchor = finite_number(companion_start)

    raw_absolute = data.get("absolute_timestamps")
    absolute = np.asarray(raw_absolute if raw_absolute is not None else [], dtype=float).reshape(-1)
    anchored = anchor is not None and absolute.size > 0
    if anchored:
        times = absolute - anchor
    else:
        raw_relative = data.get("relative_times")
        times = np.asarray(raw_relative if raw_relative is not None else [], dtype=float).reshape(-1)
    sample_count = len(times)
    indices = np.flatnonzero(np.isfinite(times))
    indices = indices[np.argsort(times[indices], kind="stable")]
    times = times[indices]
    unique = np.r_[True, np.diff(times) > 1e-9] if len(times) else np.array([], dtype=bool)
    times, indices = times[unique], indices[unique]
    if len(times) < 2:
        raise ValueError("Lip timestamps are not sufficient")
    if not anchored and metadata.get("time_alignment_mode") != "anchored_audio_start":
        times = times - times[0]
    return LipTimeAxis(times, indices, sample_count, manual_offset)

def interpolate_lip(
    data: dict,
    target_times: np.ndarray,
    smooth_win: int = 0,
    companion_start=None,
    *,
    max_gap_s: Optional[float] = DEFAULT_MAX_LIP_GAP_S,
) -> Dict[str, np.ndarray]:
    """Interpolate already parsed metrics. No external file deserialization.

    Missing/occluded source gaps wider than ``max_gap_s`` (default 200 ms) are
    preserved as NaN rather than linearly bridged across missing observations.
    """
    try:
        axis = resolve_lip_time_axis(data, companion_start)
    except (TypeError, ValueError):
        return {}
    src_times = axis.times + axis.manual_offset
    target_times = np.asarray(target_times, dtype=float)

    # Mapping from internal key to output key
    key_map = {
        'area': 'LipArea',           # Lip Area Ratio
        'outer_width': 'LipWidth',   # Normalized Outer Lip Width
        'open': 'LipOpen',           # Normalized Lip Openness
        'circularity': 'LipCirc'     # Lip Circularity
    }

    result = {}

    for src_key, out_key in key_map.items():
        vals = data.get(src_key)
        if vals is None:
            continue
        vals = np.array(vals, dtype=float)
        if len(vals) != axis.sample_count:
            continue
        vals = vals[axis.indices]

        # Handle source NaNs: interpolate only using valid points without bridging wide dropout gaps.
        valid_mask = np.isfinite(vals)
        if np.count_nonzero(valid_mask) < 2:
            interp_vals = np.full_like(target_times, np.nan, dtype=float)
        else:
            valid_t = src_times[valid_mask]
            valid_v = vals[valid_mask]
            interp_vals = np.interp(target_times, valid_t, valid_v, left=np.nan, right=np.nan)
            if max_gap_s is not None and len(valid_t) > 1:
                right = np.searchsorted(valid_t, target_times, side="left")
                between = (right > 0) & (right < len(valid_t))
                pos = np.flatnonzero(between)
                if pos.size:
                    r = right[pos]
                    gap = valid_t[r] - valid_t[r - 1]
                    too_wide = (
        (gap > max_gap_s + 1e-12)
        & (np.abs(target_times[pos] - valid_t[r]) > 1e-10)
        & (np.abs(target_times[pos] - valid_t[r - 1]) > 1e-10)
    )
                    interp_vals[pos[too_wide]] = np.nan

        # Smoothing
        if smooth_win > 1:
            interp_vals = _smooth_array(interp_vals, smooth_win)

        result[out_key] = interp_vals

    return result

def _smooth_array(arr: np.ndarray, win: int) -> np.ndarray:
    """Apply moving average smoothing, handling NaNs."""
    if win <= 1:
        return arr

    x = np.array(arr, dtype=float)
    m = ~np.isnan(x)
    if np.count_nonzero(m) == 0:
        return x

    out = x.copy()
    idx = np.where(m)[0]
    if idx.size == 0:
        return x

    # Find continuous segments of valid data
    cuts = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([0], cuts + 1))
    ends = np.concatenate((cuts, [idx.size - 1]))

    hl = win // 2
    hr = win - hl

    for si, ei in zip(starts, ends):
        s = int(idx[si])
        e = int(idx[ei])
        L = e - s + 1

        # If segment is too short, keep as is
        if L < win:
            continue

        seg = x[s:e+1]
        vals = np.empty_like(seg)

        for t in range(L):
            l = max(0, t - hl)
            r = min(L, t + hr)
            w = seg[l:r]
            vals[t] = np.mean(w)

        out[s:e+1] = vals

    return out
