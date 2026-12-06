import numpy as np

# Use pure NumPy implementations to avoid PyInstaller issues with scipy.signal
# scipy.signal.stft/istft can cause crashes in packaged executables

def _numpy_stft(x, fs, nperseg, noverlap, nfft, window='hann'):
    """Pure NumPy implementation of STFT."""
    hop = nperseg - noverlap
    
    # Create window
    if window == 'hann':
        win = np.hanning(nperseg)
    else:
        win = np.ones(nperseg)
    
    # Pad signal
    pad_len = nperseg // 2
    # Anchor frame zero at original sample zero and include the final partial hop.
    right_pad = nperseg - pad_len + (-len(x)) % hop
    x_padded = np.pad(x, (pad_len, right_pad), mode='reflect')
    
    # Calculate number of frames
    num_frames = 1 + (len(x_padded) - nperseg) // hop
    
    # Initialize output
    Zxx = np.zeros((nfft // 2 + 1, num_frames), dtype=np.complex128)
    
    # Compute STFT
    for i in range(num_frames):
        start = i * hop
        segment = x_padded[start:start + nperseg] * win
        # Zero-pad to nfft
        padded_segment = np.zeros(nfft)
        padded_segment[:nperseg] = segment
        spectrum = np.fft.rfft(padded_segment)
        Zxx[:, i] = spectrum
    
    # Time and frequency vectors
    t = np.arange(num_frames) * hop / fs
    f = np.fft.rfftfreq(nfft, 1/fs)
    
    return f, t, Zxx

def _numpy_istft(Zxx, fs, nperseg, noverlap, nfft, window='hann'):
    """Pure NumPy implementation of ISTFT with proper amplitude preservation."""
    hop = nperseg - noverlap
    num_frames = Zxx.shape[1]
    
    # Create window
    if window == 'hann':
        win = np.hanning(nperseg)
    else:
        win = np.ones(nperseg)
    
    # Output length
    output_len = (num_frames - 1) * hop + nperseg
    x = np.zeros(output_len)
    window_sum = np.zeros(output_len)
    
    # Overlap-add
    for i in range(num_frames):
        # Inverse FFT
        frame_full = np.fft.irfft(Zxx[:, i], n=nfft)
        frame = frame_full[:nperseg] * win
        
        start = i * hop
        x[start:start + nperseg] += frame
        window_sum[start:start + nperseg] += win ** 2
    
    np.divide(x, window_sum, out=x, where=window_sum > 0)
    return None, x

def _numpy_uniform_filter1d(arr, size):
    """Pure NumPy implementation of uniform_filter1d (moving average)."""
    if size <= 1:
        return arr.copy()
    
    # Use cumsum for efficient moving average
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    
    # Handle edges with padding
    result = np.zeros_like(arr)
    half = size // 2
    
    for i in range(len(arr)):
        left = max(0, i - half)
        right = min(len(arr), i + half + 1)
        result[i] = (cumsum[right] - cumsum[left]) / (right - left)
    
    return result

def _numpy_interp1d(x_old, y_old, x_new):
    """Pure NumPy linear interpolation."""
    return np.interp(x_new, x_old, y_old)

class SpectralFilter:
    def __init__(self, fs):
        self.fs = fs

    def apply_agc(self, audio, target_rms=0.1, window_ms=50):
        """
        Apply Automatic Gain Control to stabilize amplitude.
        """
        if len(audio) == 0: return audio
        
        # Envelope follower (RMS)
        win_len = int(window_ms * self.fs / 1000)
        win_len = max(1, win_len)
        
        s_sq = audio**2
        env = np.sqrt(_numpy_uniform_filter1d(s_sq, win_len) + 1e-10)
        
        # Calculate gain
        # Avoid dividing by zero or amplifying noise too much
        # Threshold for noise floor
        noise_floor = 1e-4
        
        gain = np.zeros_like(env)
        mask = env > noise_floor
        gain[mask] = target_rms / env[mask]
        gain[~mask] = 1.0 # Do nothing for silence
        
        # Smooth gain to avoid artifacts
        # Use a larger window for smoothing gain changes
        smooth_win = int(0.1 * self.fs) # 100ms
        gain_smooth = _numpy_uniform_filter1d(gain, smooth_win)
        
        # Hard limit on gain to prevent explosions
        gain_smooth = np.clip(gain_smooth, 0.0, 100.0)
        
        return audio * gain_smooth

    def apply_shimmer(self, audio, shimmer_arr, f0_arr=None, seed=0):
        """
        Apply Shimmer as Amplitude Modulation (Post-processing).
        shimmer_arr: Array of shimmer values in %.
        f0_arr: Optional F0 contour (Hz) for glottal-cycle-synchronous modulation.
        seed: Fixed PRNG seed for deterministic output.
        """
        n = len(audio)
        if n == 0 or len(shimmer_arr) == 0:
            return audio

        if len(shimmer_arr) != n:
            if len(shimmer_arr) < 2:
                shimmer_arr = np.full(n, shimmer_arr[0] if len(shimmer_arr) > 0 else 0.0)
            else:
                x_old = np.linspace(0, 1, len(shimmer_arr))
                x_new = np.linspace(0, 1, n)
                shimmer_arr = _numpy_interp1d(x_old, shimmer_arr, x_new)

        rng = np.random.default_rng(seed)
        if f0_arr is not None and len(f0_arr) > 0:
            if len(f0_arr) != n:
                if len(f0_arr) < 2:
                    f0_arr = np.full(n, float(f0_arr[0]))
                else:
                    x_old = np.linspace(0, 1, len(f0_arr))
                    x_new = np.linspace(0, 1, n)
                    f0_arr = _numpy_interp1d(x_old, f0_arr, x_new)
            safe_f0 = np.where(np.isfinite(f0_arr) & (f0_arr > 0.0), np.clip(f0_arr, 40.0, 600.0), 120.0)
            phase = np.cumsum(safe_f0 / float(self.fs))
            num_cycles = int(np.ceil(float(phase[-1]))) + 1
            cycle_knots = np.arange(num_cycles + 1, dtype=np.float64)
            cycle_gains = rng.uniform(-1.0, 1.0, size=cycle_knots.size)
            noise = np.interp(phase, cycle_knots, cycle_gains)
        else:
            noise = rng.uniform(-1.0, 1.0, size=n)

        mod = 1.0 + noise * (shimmer_arr / 100.0)
        return audio * mod

    def apply_jitter(self, audio, jitter_arr, f0_arr):
        """
        Apply Jitter as Time Domain Resampling (Post-processing).
        jitter_arr: Array of jitter values in %.
        f0_arr: Array of F0 values (Hz).
        """
        n = len(audio)
        if n == 0:
            return audio
        if len(jitter_arr) == 0 or len(f0_arr) == 0:
            return audio
            
        if len(jitter_arr) != n:
            if len(jitter_arr) < 2:
                jitter_arr = np.full(n, jitter_arr[0] if len(jitter_arr) > 0 else 0.0)
            else:
                x_old = np.linspace(0, 1, len(jitter_arr))
                x_new = np.linspace(0, 1, n)
                jitter_arr = _numpy_interp1d(x_old, jitter_arr, x_new)
            
        if len(f0_arr) != n:
            if len(f0_arr) < 2:
                f0_arr = np.full(n, f0_arr[0] if len(f0_arr) > 0 else 100.0)
            else:
                x_old = np.linspace(0, 1, len(f0_arr))
                x_new = np.linspace(0, 1, n)
                f0_arr = _numpy_interp1d(x_old, f0_arr, x_new)

        # Time vector
        t = np.arange(n) / self.fs
        
        # Jitter shift calculation
        # Jitter % is relative to period T = 1/F0.
        # Shift amount = random * (Jitter/100) * (1/F0)
        noise = np.random.uniform(-1.0, 1.0, size=n)
        
        # Max shift in seconds
        max_shift = (jitter_arr / 100.0) * (1.0 / (f0_arr + 1e-5))
        
        # Actual shift
        shift = noise * max_shift
        
        # New time points: t' = t + shift
        # Audio_out(t) = Audio_in(t + shift(t))
        t_sample = t + shift
        
        # Clamp to valid range
        t_sample = np.clip(t_sample, 0, (n - 1) / self.fs)
        
        # Interpolate
        x_indices = t_sample * self.fs
        audio_out = np.interp(x_indices, np.arange(n), audio)
        
        return audio_out

    def normalize(self, audio, target_db=-1.0):
        """
        Normalize peak amplitude to target_db (or linear range -1 to 1 if target_db is None).
        User asked for -1~1, so we map max peak to 0.95 (with some headroom).
        """
        mx = np.max(np.abs(audio))
        if mx > 1e-8:
            return audio / mx * 0.95  # Leave some headroom
        return audio

    def process(self, audio, f0_contour, h1h2_contour, slope_contour, hnr_contour):
        """
        Apply frequency domain filtering for H1-H2, Slope, and HNR.
        
        Args:
            audio: 1D numpy array of waveform.
            f0_contour: 1D array of F0 values (time-aligned with STFT frames ideally, or sampled).
            h1h2_contour: 1D array of target H1-H2 values (dB).
            slope_contour: 1D array of target harmonic slope (dB/kHz).
            hnr_contour: 1D array of HNR parameter values (dB).
            
        Returns:
            Filtered audio waveform.
        """
        # Validate input
        if audio is None or len(audio) == 0:
            return audio if audio is not None else np.array([])
        
        # STFT parameters
        # 25ms window, 5ms hop (match VoiceSauce analysis usually, or just good default)
        nperseg = int(0.025 * self.fs)
        noverlap = int(0.020 * self.fs) # 5ms hop
        # nfft should be power of 2 for speed, or at least >= nperseg
        nfft = 2**int(np.ceil(np.log2(nperseg)))
        
        # Check if audio is too short for STFT
        if len(audio) < nperseg:
            return audio
        
        f, t, Zxx = _numpy_stft(audio, self.fs, nperseg, noverlap, nfft, window='hann')
        
        # Zxx is complex: freq bins x time frames
        # Modifying magnitude, keeping phase
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # Log magnitude (dB)
        # Avoid log(0)
        log_mag = 20 * np.log10(magnitude + 1e-10)
        
        # Interpolate contours to match STFT time frames
        # Input contours might be at different rate or same rate if generated by parameter array
        # Parameter arrays in GUI are usually generated at self.fs or specific rate?
        # In GUI: arrays[name] = param.get_array(duration, fs) -> sample-wise array!
        # We need to downsample contours to match STFT frames
        num_frames = Zxx.shape[1]
        t_frames = t
        
        # Input contours are likely sample-wise (len = len(audio))
        # We pick values at frame centers
        frame_indices = np.rint(t_frames * self.fs).astype(int)
        
        # Ensure contours are long enough - resize if needed
        def safe_index(contour, indices):
            if len(contour) == 0:
                return np.zeros(len(indices))
            clipped_indices = np.clip(indices, 0, len(contour) - 1)
            return contour[clipped_indices]
        
        f0_frames = safe_index(f0_contour, frame_indices)
        h1h2_frames = safe_index(h1h2_contour, frame_indices)
        slope_frames = safe_index(slope_contour, frame_indices)
        hnr_frames = safe_index(hnr_contour, frame_indices)
        
        # Frequency axis
        freqs = f
        
        # Modify frames
        for i in range(num_frames):
            f0 = f0_frames[i]
            if not np.isfinite(f0) or f0 <= 0:
                continue  # Skip unvoiced/silence processing if F0 is invalid
            
            curr_log_mag = log_mag[:, i]
            
            # --- 1. H1-H2 Adjustment ---
            # Anchor: H2
            # Target H1 = H2 + Target_H1H2
            # Gain = Target H1 - Current H1
            
            # Find H1 and H2 indices
            # Search window: +/- 10% or +/- 20Hz?
            idx_h1 = self._find_peak(curr_log_mag, freqs, f0, search_ratio=0.2)
            idx_h2 = self._find_peak(curr_log_mag, freqs, 2*f0, search_ratio=0.2)
            
            h1h2_gain_mask = np.zeros_like(freqs)
            
            if idx_h1 is not None and idx_h2 is not None:
                mag_h1 = curr_log_mag[idx_h1]
                mag_h2 = curr_log_mag[idx_h2]
                
                target_h1h2 = h1h2_frames[i]
                target_mag_h1 = mag_h2 + target_h1h2
                
                required_gain = target_mag_h1 - mag_h1
                
                # Apply to 0 - 1.6 F0
                # 0 - 1.3 F0: Full gain
                # 1.3 - 1.6 F0: Linear decay to 0
                
                mask_full = freqs <= 1.3 * f0
                mask_trans = (freqs > 1.3 * f0) & (freqs <= 1.6 * f0)
                
                h1h2_gain_mask[mask_full] = required_gain
                
                # Transition
                f_trans = freqs[mask_trans]
                if len(f_trans) > 0:
                    # ratio 1.0 at 1.3F0 -> 0.0 at 1.6F0
                    # range width = 0.3 F0
                    # dist from 1.3 F0
                    dist = f_trans - 1.3 * f0
                    ratio = 1.0 - (dist / (0.3 * f0))
                    h1h2_gain_mask[mask_trans] = required_gain * ratio
            
            # Legacy curves target dB/kHz up to 5 kHz, with half the tilt above,
            # bounded within the internal Klatt 10 kHz Nyquist ceiling.
            current_slope = self._harmonic_slope(curr_log_mag, freqs, f0)
            slope_gain_mask = np.zeros_like(freqs)
            if np.isfinite(current_slope) and np.isfinite(slope_frames[i]):
                bounded_freqs = np.minimum(freqs, 10000.0)
                effective_khz = (np.minimum(bounded_freqs, 5000) + 0.5 * np.maximum(bounded_freqs - 5000, 0)) / 1000
                slope_gain_mask = (slope_frames[i] - current_slope) * effective_khz

            # --- 3. HNR Adjustment ---
            # Parameter range: -70 (clean) to -10 (noisy)
            # We map this to a gain boost for the gaps.
            # -70 dB -> 0 dB Gain
            # -10 dB -> 60 dB Gain (approx)
            
            hnr_val = hnr_frames[i]
            
            # Heuristic mapping: HNR=60 -> Gain=0, HNR=0 -> Gain=Max (e.g. 20dB)
            # Or use HNR value to control visibility of noise?
            # User: "apply positive gain... to reduce HNR".
            # If HNR parameter is high, we don't want to reduce it.
            # If HNR parameter is low (noisy), we want to add noise.
            # Max Gain to apply to noise floor?
            # Let's say max gain is 25dB when HNR=0.
            noise_gain_max = 25.0
            # Clamp HNR to 0-60
            # User requested raw values and "noisy version".
            # If HNR is negative (e.g. -10), gain should be > noise_gain_max.
            # Formula: Gain = Max * (1 - HNR/60).
            # If HNR=60 -> Gain=0.
            # If HNR=0 -> Gain=Max.
            # If HNR=-10 -> Gain=Max * (1 + 10/60) ~ 1.16*Max.
            
            current_noise_gain = noise_gain_max * (1.0 - hnr_val / 60.0)
            # Ensure non-negative gain
            current_noise_gain = max(0.0, current_noise_gain)
            
            hnr_gain_mask = np.zeros_like(freqs)
            
            if current_noise_gain > 0.1:
                # Identify gap regions
                # Centers: 1.5, 2.5, 3.5 ... until Nyquist
                
                # Vectorized mask creation for speed?
                # Frequency grid
                # Gaps are periodic.
                # (freq / f0) % 1.0 approx 0.5
                # gap_bw = 0.2 * f0
                # dist from nearest integer harmonic
                # harmonic_dist = abs(freq - round(freq/f0)*f0)
                # We want dist from half-integer?
                # phase = (freqs / f0) % 1.0
                # center is 0.5.
                # dist = abs(phase - 0.5) * f0
                # But we only want 1.5, 2.5... not 0.5? "1.5 F0, 2.5 F0 etc."
                # Usually 0.5 F0 (sub-harmonic) is also possible but prompt says "1.5, 2.5".
                # Let's include 0.5 if it fits logic, but strictly prompt says "1.5 F0...".
                # Let's stick to n+0.5 where n >= 1.
                
                # Actually, iterate centers might be safer/cleaner.
                n_max = int(freqs[-1] / f0)
                for n in range(1, n_max + 1):
                    center = (n + 0.5) * f0
                    bw = 0.2 * f0
                    f_low = center - bw/2
                    f_high = center + bw/2
                    
                    mask_gap = (freqs >= f_low) & (freqs <= f_high)
                    hnr_gain_mask[mask_gap] = current_noise_gain
            
            
            # --- Apply All Gains ---
            total_gain = np.clip(h1h2_gain_mask + slope_gain_mask + hnr_gain_mask, -80.0, 80.0)
            
            # Update magnitude
            new_log_mag = curr_log_mag + total_gain
            
            # Convert back to linear
            new_mag = 10**(new_log_mag / 20.0)
            magnitude[:, i] = new_mag
            
        # Reconstruct
        # magnitude * exp(j*phase)
        Zxx_new = magnitude * np.exp(1j * phase)
        
        _, audio_rec = _numpy_istft(Zxx_new, self.fs, nperseg, noverlap, nfft, window='hann')
        
        start = nperseg // 2
        return audio_rec[start:start + len(audio)]

    def _harmonic_slope(self, log_mag, freqs, f0):
        """Fit harmonic peak levels against kHz using the Klatt control's band."""
        if not np.isfinite(f0) or f0 <= 0:
            return np.nan
        limit = min(5000., freqs[-1])
        harmonics = f0 * np.arange(1, int(limit / f0) + 1)
        peaks = [self._find_peak(log_mag, freqs, hz, search_ratio=0.15) for hz in harmonics]
        indices = [index for index in peaks if index is not None]
        if len(indices) < 2:
            return np.nan
        x = freqs[indices] / 1000.
        x = x - x.mean()
        variance = x @ x
        return float(x @ log_mag[indices] / variance) if variance > 0 else np.nan

    def measure_slope(self, audio, f0, times, voiced):
        """Measure the synthesis control on the extraction grid; invalid frames stay NaN."""
        result = np.full(len(times), np.nan)
        if not len(audio):
            return result
        size = int(0.025 * self.fs)
        nfft = 1 << (size - 1).bit_length()
        padded = np.pad(audio, (size // 2, size - size // 2), mode='reflect')
        window = np.hanning(size)
        freqs = np.fft.rfftfreq(nfft, 1 / self.fs)
        for i in np.flatnonzero(voiced):
            center = round(times[i] * self.fs)
            if not 0 <= center < len(audio):
                continue
            magnitude = np.abs(np.fft.rfft(padded[center:center + size] * window, n=nfft))
            if magnitude.max() > 0:
                result[i] = self._harmonic_slope(20 * np.log10(magnitude + 1e-10), freqs, f0[i])
        return result

    def _find_peak(self, log_mag, freqs, target_f, search_ratio=0.1):
        """
        Find peak index near target_f.
        """
        # Define range
        delta = target_f * search_ratio
        f_min = target_f - delta
        f_max = target_f + delta
        
        left = int(np.searchsorted(freqs, f_min, side='left'))
        right = int(np.searchsorted(freqs, f_max, side='right'))
        if left >= right:
            return None
        return left + int(np.argmax(log_mag[left:right]))
