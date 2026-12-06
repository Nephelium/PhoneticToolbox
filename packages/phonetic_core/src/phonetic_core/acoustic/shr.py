# M01-B source_ids: REF-SHR; migration evidence: docs/modules/evidence/M01-core-migration.json
import numpy as np
from typing import Optional, Any

SHR_METHOD_NOTE = (
    "simplified-two-peak-ratio(0.5*F0/F0, capped_at=1.0); "
    "40ms-hamming-window centered at frame_time+20ms; zero-padded-rfft"
)


def compute_shr(
    y: np.ndarray,
    fs: int,
    frameshift_ms: float,
    F0: np.ndarray,
    minf0: float,
    maxf0: float,
    progress_cb: Any = None,
    voiced_mask: Optional[np.ndarray] = None,
    shr_threshold: float = 0.0,
) -> np.ndarray:
    """
    计算简化次谐波-谐波比 (Subharmonic-to-Harmonic Ratio, SHR)。

    方法说明（与正式说明书口径一致）：
    - 在给定 F0 处与 0.5*F0 处的 ±10% 频率邻域内各取最大幅值峰，计算比值并截断至 1.0。
    - 采用 40 ms Hamming 窗，窗中心位于标记帧时刻之后 +20 ms（`i * frameshift_ms + 20 ms`）。
    - FFT 长度按 `fftlen >= max(4096, next_pow2(fs / 2))` 补零，避免 16 kHz 低 F0 搜索窗落空。
    - 参数 `shr_threshold` 保留用于向后兼容公开签名。
    """
    _ = shr_threshold
    nf = int(F0.shape[0])
    out = np.full(nf, np.nan, dtype=float)
    y0 = y.astype(float)
    if y0.size == 0 or fs <= 0:
        return out
    y0 = y0 - float(np.mean(y0))
    mabs = float(np.max(np.abs(y0)))
    if mabs > 0.0:
        y0 = y0 / mabs
    frame_len_ms = 40.0
    segmentlen = int(round(frame_len_ms * fs / 1000.0))
    if segmentlen < 2:
        return out
    timestep = float(frameshift_ms)

    # Zero-pad FFT to ensure sufficient frequency resolution at low F0 (e.g. <= 2 Hz at 16 kHz).
    min_fftlen = max(4096, int(np.ceil(fs / 2.0)), int(segmentlen * 1.5))
    fftlen = 1
    while fftlen < min_fftlen:
        fftlen *= 2

    win = np.hamming(segmentlen)
    freqs = np.fft.rfftfreq(fftlen, d=1.0 / fs)

    for i in range(nf):
        if voiced_mask is not None and i < voiced_mask.shape[0] and not bool(voiced_mask[i]):
            continue

        # Center of 40 ms window (+20 ms offset relative to frame timestamp i * timestep).
        center_ms = i * timestep + frame_len_ms / 2.0
        center = int(round(center_ms * fs / 1000.0))

        start = center - segmentlen // 2
        start = max(0, start)
        end = start + segmentlen
        if end > y0.size:
            end = y0.size
            start = max(0, end - segmentlen)
        seg = y0[start:end]
        if seg.size != segmentlen:
            continue

        # F0-guided simplified SHR: subharmonic peak amplitude (0.5*F0) / harmonic peak amplitude (F0).
        f0_val = float(F0[i])
        if np.isnan(f0_val) or f0_val < minf0 or f0_val > maxf0:
            out[i] = np.nan
            continue

        segw = seg * win
        amplitude = np.abs(np.fft.rfft(segw, n=fftlen))

        def get_peak_amp(target_freq: float, search_range_ratio: float = 0.1) -> float:
            f_min = target_freq * (1.0 - search_range_ratio)
            f_max = target_freq * (1.0 + search_range_ratio)
            idx_start = int(np.searchsorted(freqs, f_min, side="left"))
            idx_end = int(np.searchsorted(freqs, f_max, side="right"))
            if idx_start >= idx_end:
                nearest = int(np.argmin(np.abs(freqs - target_freq)))
                return float(amplitude[nearest])
            return float(np.max(amplitude[idx_start:idx_end]))

        harm_amp = get_peak_amp(f0_val)
        sub_amp = get_peak_amp(0.5 * f0_val)

        if harm_amp <= 0.0:
            out[i] = 0.0
        else:
            ratio = sub_amp / harm_amp
            out[i] = min(1.0, ratio)

        if progress_cb:
            progress_cb(i / nf)

    return out
