import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  isWavFile,
  isAudioExtension,
  isVideoExtension,
  isMediaFile,
  stripMediaExtension,
  MEDIA_ACCEPT,
} from '../src/platform/media-formats.ts';
import {
  autoDenoiseChannels,
  encodePcm16Wav,
  encodeFloat32Wav,
} from '../src/platform/denoise.ts';
import { parseWav } from '../src/platform/wav.ts';
import { pairFiles } from '../src/modules/mfa/state.ts';
import { kindFor } from '../src/modules/perception/model.ts';

test('media-formats detects audio and video extensions consistently', () => {
  assert.equal(isWavFile('sample.WAV'), true);
  assert.equal(isWavFile('sample.mp3'), false);
  assert.equal(isAudioExtension('speech.flac'), true);
  assert.equal(isAudioExtension('clip.mp4'), false);
  assert.equal(isVideoExtension('clip.mkv'), true);
  assert.equal(isMediaFile('clip.webm'), true);
  assert.equal(isMediaFile('notes.TextGrid'), false);
  assert.equal(stripMediaExtension('folder/test.case.mp4'), 'folder/test.case');
  assert.ok(MEDIA_ACCEPT.includes('.mp4'));
  assert.ok(MEDIA_ACCEPT.includes('.flac'));
});

test('client spectral auto-denoise reduces quiet-frame noise and preserves unselected channels', () => {
  const rate = 16000;
  const frames = 16000;
  const mic = new Float32Array(frames);
  const egg = new Float32Array(frames);

  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000 - 0.5;
  };

  for (let i = 0; i < frames; i++) {
    const tone = i >= 6000 && i < 10000 ? 0.35 * Math.sin((2 * Math.PI * 300 * i) / rate) : 0;
    mic[i] = tone + 0.08 * rand();
    egg[i] = 0.25 * Math.sin((2 * Math.PI * 140 * i) / rate);
  }

  const out = autoDenoiseChannels([mic, egg], 1.0, [0]);
  assert.equal(out.length, 2);
  assert.deepEqual(Array.from(out[1]), Array.from(egg));

  const rms = (arr: Float32Array, a: number, b: number) => {
    let s = 0;
    for (let i = a; i < b; i++) s += arr[i] * arr[i];
    return Math.sqrt(s / (b - a));
  };
  const quietBefore = rms(mic, 512, 4096);
  const quietAfter = rms(out[0], 512, 4096);
  assert.ok(quietAfter < quietBefore * 0.7, `expected noise drop: ${quietAfter} vs ${quietBefore}`);

  const pcm16 = encodePcm16Wav(out, rate);
  const parsed = parseWav(pcm16, 'clean.wav');
  assert.equal(parsed.sampleRate, rate);
  assert.equal(parsed.channels.length, 2);
  assert.equal(parsed.frames, frames);

  const f32 = encodeFloat32Wav(out, rate);
  const parsed32 = parseWav(f32, 'clean32.wav');
  assert.equal(parsed32.frames, frames);
});

test('MFA pairFiles and M15 kindFor accept non-WAV audio and video formats', () => {
  const mp4 = new File([new Uint8Array(32)], 'utterance.mp4', { type: 'video/mp4' });
  const tg = new File([new TextEncoder().encode('File type = "ooTextFile"')], 'utterance.TextGrid', { type: 'text/plain' });
  const pairs = pairFiles([mp4, tg], 'auto');
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0].audio.name, 'utterance.mp4');
  assert.equal(pairs[0].transcript.name, 'utterance.TextGrid');

  assert.equal(kindFor({ name: 'stim.mkv', type: 'video/x-matroska' }), 'audio');
  assert.equal(kindFor({ name: 'stim.opus', type: 'audio/opus' }), 'audio');
});
