/** Client-side STFT spectral subtraction and WAV encoding for browser fallbacks. */

const NFFT = 1024;
const HOP = 256;

const hannWindow = (() => {
  const w = new Float32Array(NFFT);
  for (let i = 0; i < NFFT; i++) {
    w[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / NFFT));
  }
  return w;
})();

function fftInPlace(re: Float32Array, im: Float32Array, inverse = false): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = (inverse ? 2 : -2) * Math.PI / len;
    const wRe = Math.cos(angle);
    const wIm = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let curRe = 1;
      let curIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

export function autoNoiseProfile(mono: Float32Array, percentile = 15): Float32Array {
  const bins = NFFT / 2 + 1;
  const profile = new Float32Array(bins);
  if (mono.length < NFFT) return profile;

  const frameCount = Math.floor((mono.length - NFFT) / HOP) + 1;
  const rmsList: { index: number; rms: number }[] = [];
  for (let f = 0; f < frameCount; f++) {
    const start = f * HOP;
    let sumSq = 0;
    for (let i = 0; i < NFFT; i++) {
      const s = mono[start + i];
      sumSq += s * s;
    }
    rmsList.push({ index: f, rms: Math.sqrt(sumSq / NFFT) });
  }
  rmsList.sort((a, b) => a.rms - b.rms);
  const keepCount = Math.max(1, Math.min(frameCount, Math.ceil((percentile / 100) * frameCount)));

  const re = new Float32Array(NFFT);
  const im = new Float32Array(NFFT);
  for (let k = 0; k < keepCount; k++) {
    const start = rmsList[k].index * HOP;
    for (let i = 0; i < NFFT; i++) {
      re[i] = mono[start + i] * hannWindow[i];
      im[i] = 0;
    }
    fftInPlace(re, im, false);
    for (let b = 0; b < bins; b++) {
      profile[b] += re[b] * re[b] + im[b] * im[b];
    }
  }
  for (let b = 0; b < bins; b++) {
    profile[b] /= keepCount;
  }
  return profile;
}

export function spectralSubtractChannel(mono: Float32Array, profile: Float32Array, strength = 1.0): Float32Array {
  const n = mono.length;
  if (!n) return new Float32Array(0);
  const padLeft = NFFT / 2;
  const paddedLen = Math.ceil((n + padLeft + NFFT) / HOP) * HOP + NFFT;
  const padded = new Float32Array(paddedLen);
  padded.set(mono, padLeft);

  const out = new Float32Array(paddedLen);
  const norm = new Float32Array(paddedLen);
  const re = new Float32Array(NFFT);
  const im = new Float32Array(NFFT);
  const bins = NFFT / 2 + 1;
  const rawGain = new Float32Array(bins);
  const smoothGain = new Float32Array(bins);

  for (let start = 0; start + NFFT <= paddedLen; start += HOP) {
    for (let i = 0; i < NFFT; i++) {
      re[i] = padded[start + i] * hannWindow[i];
      im[i] = 0;
    }
    fftInPlace(re, im, false);
    for (let b = 0; b < bins; b++) {
      const power = re[b] * re[b] + im[b] * im[b] + 1e-20;
      const g = Math.max(0.15, Math.sqrt(Math.max(0, power - strength * profile[b]) / power));
      rawGain[b] = g;
    }
    for (let b = 0; b < bins; b++) {
      if (b === 0) smoothGain[b] = (rawGain[0] + rawGain[1]) * 0.5;
      else if (b === bins - 1) smoothGain[b] = (rawGain[bins - 2] + rawGain[bins - 1]) * 0.5;
      else smoothGain[b] = (rawGain[b - 1] + rawGain[b] + rawGain[b + 1]) / 3;
    }
    re[0] *= smoothGain[0];
    im[0] *= smoothGain[0];
    const nyquist = bins - 1;
    re[nyquist] *= smoothGain[nyquist];
    im[nyquist] *= smoothGain[nyquist];
    for (let b = 1; b < nyquist; b++) {
      const g = smoothGain[b];
      re[b] *= g;
      im[b] *= g;
      re[NFFT - b] *= g;
      im[NFFT - b] *= g;
    }
    fftInPlace(re, im, true);
    for (let i = 0; i < NFFT; i++) {
      out[start + i] += re[i] * hannWindow[i];
      norm[start + i] += hannWindow[i] * hannWindow[i];
    }
  }

  const result = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const w = norm[padLeft + i];
    const sample = w > 1e-8 ? out[padLeft + i] / w : mono[i];
    result[i] = Number.isFinite(sample) ? Math.max(-1, Math.min(1, sample)) : 0;
  }
  return result;
}

export function autoDenoiseChannels(
  channels: Float32Array[],
  strength = 1.0,
  selectedChannels?: number[],
): Float32Array[] {
  const active = new Set(selectedChannels ?? channels.map((_, idx) => idx));
  return channels.map((ch, idx) => {
    if (!active.has(idx)) return new Float32Array(ch);
    const profile = autoNoiseProfile(ch);
    return spectralSubtractChannel(ch, profile, strength);
  });
}

export function encodePcm16Wav(channels: Float32Array[], sampleRate: number): ArrayBuffer {
  const numChannels = Math.max(1, channels.length);
  const frames = channels[0]?.length ?? 0;
  const dataBytes = frames * numChannels * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeStr = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * 2, true);
  view.setUint16(32, numChannels * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);
  let pos = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < numChannels; c++) {
      const clamped = Math.max(-1, Math.min(1, channels[c][i] || 0));
      view.setInt16(pos, clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767), true);
      pos += 2;
    }
  }
  return buffer;
}

export function encodeFloat32Wav(channels: Float32Array[], sampleRate: number): ArrayBuffer {
  const numChannels = Math.max(1, channels.length);
  const frames = channels[0]?.length ?? 0;
  const dataBytes = frames * numChannels * 4;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeStr = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 3, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * 4, true);
  view.setUint16(32, numChannels * 4, true);
  view.setUint16(34, 32, true);
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);
  let pos = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < numChannels; c++) {
      view.setFloat32(pos, channels[c][i] || 0, true);
      pos += 4;
    }
  }
  return buffer;
}

export async function decodeBlobToChannels(blob: Blob): Promise<{ channels: Float32Array[]; sampleRate: number }> {
  const ctx = new AudioContext();
  try {
    const raw = await blob.arrayBuffer();
    const audio = await ctx.decodeAudioData(raw.slice(0));
    const channels: Float32Array[] = [];
    for (let c = 0; c < audio.numberOfChannels; c++) {
      channels.push(new Float32Array(audio.getChannelData(c)));
    }
    return { channels, sampleRate: audio.sampleRate };
  } finally {
    await ctx.close().catch(() => {});
  }
}

export async function denoiseMediaBlobClient(blob: Blob, strength = 1.0): Promise<Blob> {
  const { channels, sampleRate } = await decodeBlobToChannels(blob);
  const denoised = autoDenoiseChannels(channels, strength);
  return new Blob([encodeFloat32Wav(denoised, sampleRate)], { type: 'audio/wav' });
}
