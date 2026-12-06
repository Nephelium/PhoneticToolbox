<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue';
import AppIcon from '../../components/AppIcon.vue';
import ModuleFrame from '../../components/ModuleFrame.vue';
import ModuleSection from '../../components/ModuleSection.vue';
import ModuleStatus from '../../components/ModuleStatus.vue';
import ModuleToolbar from '../../components/ModuleToolbar.vue';
import { tr } from '../../i18n/index.ts';
import { autoDenoiseChannels, decodeBlobToChannels, encodeFloat32Wav, encodePcm16Wav } from '../../platform/denoise.ts';
import { isVideoExtension, MEDIA_ACCEPT, stripMediaExtension, type MediaConvertConfig } from '../../platform/media-formats.ts';
import type { DirectoryGrant, ResearchContext } from '../../platform/research.ts';
import {
  AUDIO_OUTPUT_FORMATS,
  RESOLUTION_PRESETS,
  VIDEO_OUTPUT_FORMATS,
  type ConversionMode,
  type MediaQueueItem,
  type VisualMode,
} from './types.ts';

const props = defineProps<{ context: ResearchContext; active?: boolean }>();
const t = (key: string, values: Record<string, string | number> = {}) => tr(`modules.media-converter.${key}`, values);

const mediaPort = computed(() => props.context.files.media);
const isDesktop = computed(() => !!mediaPort.value);

const queue = ref<MediaQueueItem[]>([]);
const dropActive = ref(false);
const fileInput = ref<HTMLInputElement | null>(null);
const coverInput = ref<HTMLInputElement | null>(null);
const outputGrant = ref<DirectoryGrant | null>(null);

const mode = ref<ConversionMode>('audio_to_audio');
const outputFormat = ref(props.context.files.media ? 'mp3' : 'wav');
const sampleRate = ref<number | ''>('');
const channels = ref<number | ''>('');
const subtype = ref<'PCM_16' | 'PCM_24' | 'FLOAT'>('PCM_16');
const audioBitrateKbps = ref(192);
const videoBitrateKbps = ref(2500);
const width = ref(1280);
const height = ref(720);
const fps = ref(30);
const visualMode = ref<VisualMode>('waveform');
const bgColor = ref('#101824');
const fgColor = ref('#4ea1ff');
const coverImageFile = ref<File | null>(null);

const enableDenoise = ref(false);
const denoiseMethod = ref<'spectral' | 'dpdfnet'>('spectral');
const denoiseStrength = ref(1.0);

const busy = ref(false);
const errorMessage = ref('');
const noticeMessage = ref('');
let disposed = false;

const isVideoOutput = computed(() => mode.value === 'audio_to_video' || mode.value === 'video_to_video');
const availableFormats = computed(() => {
  if (!isDesktop.value) {
    return isVideoOutput.value ? (['webm'] as const) : (['wav'] as const);
  }
  return isVideoOutput.value ? VIDEO_OUTPUT_FORMATS : AUDIO_OUTPUT_FORMATS;
});

function setMode(next: ConversionMode) {
  mode.value = next;
  if (!isDesktop.value) {
    outputFormat.value = next === 'audio_to_video' || next === 'video_to_video' ? 'webm' : 'wav';
    return;
  }
  const formats = (next === 'audio_to_video' || next === 'video_to_video') ? VIDEO_OUTPUT_FORMATS : AUDIO_OUTPUT_FORMATS;
  if (!(formats as readonly string[]).includes(outputFormat.value)) {
    outputFormat.value = formats[0];
  }
}

function applyResolution(presetValue: string) {
  const [w, h] = presetValue.split('x').map(Number);
  if (w > 0 && h > 0) {
    width.value = w;
    height.value = h;
  }
}

async function stageAndProbe(item: MediaQueueItem) {
  const port = mediaPort.value;
  if (!port || disposed) return;
  item.probing = true;
  try {
    const staged = await port.stage(item.file);
    if (disposed || !queue.value.some((q) => q.id === item.id)) {
      void port.release(staged.id).catch(() => {});
      return;
    }
    item.stagedId = staged.id;
    item.probe = await port.probe(staged.id);
    if (queue.value.length === 1) {
      if (item.probe.has_video && !item.probe.has_audio) setMode('video_to_video');
      else if (item.probe.has_video && item.probe.has_audio) setMode('video_to_audio');
    }
  } catch {
    // Keep queued even if preview probe fails; conversion reports explicit error.
  } finally {
    item.probing = false;
  }
}

function addFiles(incoming: File[]) {
  errorMessage.value = '';
  noticeMessage.value = '';
  const valid = incoming.filter((f) => f.size > 0);
  if (!valid.length) return;
  const hadNone = queue.value.length === 0;
  for (const file of valid) {
    const item: MediaQueueItem = {
      id: crypto.randomUUID(),
      file,
      probing: false,
      status: 'pending',
    };
    queue.value.push(item);
    if (hadNone && queue.value.length === 1) {
      setMode(isVideoExtension(file.name) ? 'video_to_audio' : 'audio_to_audio');
    }
    if (isDesktop.value) {
      void stageAndProbe(item);
    }
  }
}

function onPickFiles(event: Event) {
  const input = event.target as HTMLInputElement;
  const picked = Array.from(input.files ?? []);
  input.value = '';
  addFiles(picked);
}

function onPickCover(event: Event) {
  const input = event.target as HTMLInputElement;
  coverImageFile.value = input.files?.[0] ?? null;
  input.value = '';
}

function onDropFiles(event: DragEvent) {
  dropActive.value = false;
  if (busy.value) return;
  addFiles(Array.from(event.dataTransfer?.files ?? []));
}

function removeItem(id: string) {
  const idx = queue.value.findIndex((q) => q.id === id);
  if (idx < 0) return;
  const [removed] = queue.value.splice(idx, 1);
  if (removed?.stagedId && mediaPort.value) {
    void mediaPort.value.release(removed.stagedId).catch(() => {});
  }
}

function clearQueue() {
  const port = mediaPort.value;
  for (const item of queue.value) {
    if (item.stagedId && port) void port.release(item.stagedId).catch(() => {});
  }
  queue.value = [];
  errorMessage.value = '';
  noticeMessage.value = '';
}

async function chooseOutputDirectory() {
  if (!props.context.files.choose) return null;
  const grant = await props.context.files.choose('output');
  if (grant) outputGrant.value = grant;
  return grant;
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function downmixChannels(raw: Float32Array[], targetCount: number): Float32Array[] {
  if (targetCount === 1 && raw.length > 1) {
    const len = raw[0].length;
    const mono = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      let sum = 0;
      for (let c = 0; c < raw.length; c++) sum += raw[c][i];
      mono[i] = sum / raw.length;
    }
    return [mono];
  }
  if (targetCount === 2 && raw.length === 1) {
    return [new Float32Array(raw[0]), new Float32Array(raw[0])];
  }
  return raw.slice(0, targetCount);
}

async function convertBrowserFallback(item: MediaQueueItem) {
  const { channels: rawCh, sampleRate: srcRate } = await decodeBlobToChannels(item.file);
  const working = enableDenoise.value ? autoDenoiseChannels(rawCh, denoiseStrength.value) : rawCh;
  const chCount = channels.value ? Number(channels.value) : working.length;
  const finalCh = downmixChannels(working, Math.min(2, Math.max(1, chCount)));
  const outRate = sampleRate.value ? Number(sampleRate.value) : srcRate;

  let resampled = finalCh;
  if (outRate !== srcRate) {
    const offline = new OfflineAudioContext(finalCh.length, Math.max(1, Math.round((finalCh[0].length / srcRate) * outRate)), outRate);
    const srcBuf = offline.createBuffer(finalCh.length, finalCh[0].length, srcRate);
    finalCh.forEach((arr, idx) => { srcBuf.copyToChannel(new Float32Array(arr), idx); });
    const source = offline.createBufferSource();
    source.buffer = srcBuf;
    source.connect(offline.destination);
    source.start(0);
    const rendered = await offline.startRendering();
    resampled = Array.from({ length: rendered.numberOfChannels }, (_, c) => new Float32Array(rendered.getChannelData(c)));
  }

  if (isVideoOutput.value) {
    const canvas = document.createElement('canvas');
    canvas.width = width.value;
    canvas.height = height.value;
    const ctx = canvas.getContext('2d')!;
    const audioCtx = new AudioContext({ sampleRate: outRate });
    let stream: MediaStream | null = null;
    let coverBitmap: ImageBitmap | null = null;
    try {
      await audioCtx.resume();
      const dest = audioCtx.createMediaStreamDestination();
      const buf = audioCtx.createBuffer(resampled.length, resampled[0].length, outRate);
      resampled.forEach((arr, idx) => { buf.copyToChannel(new Float32Array(arr), idx); });
      const srcNode = audioCtx.createBufferSource();
      srcNode.buffer = buf;
      srcNode.connect(dest);
      stream = new MediaStream([...canvas.captureStream(fps.value).getVideoTracks(), ...dest.stream.getAudioTracks()]);
      const recorder = new MediaRecorder(stream, { mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp8,opus') ? 'video/webm;codecs=vp8,opus' : 'video/webm' });
      const chunks: Blob[] = [];
      recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      if (visualMode.value === 'image' && coverImageFile.value) {
        coverBitmap = await createImageBitmap(coverImageFile.value);
      }
      const duration = resampled[0].length / outRate;
      let stoppedEarly = false;
      const done = new Promise<Blob>((resolve, reject) => {
        recorder.onerror = () => { stoppedEarly = true; reject(new Error('MediaRecorder error')); };
        recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }));
      });
      recorder.start(100);
      srcNode.start(0);
      const started = performance.now();
      const mono = resampled[0];
      const bars = 48;
      const barW = Math.max(4, Math.floor((canvas.width * 0.86) / bars));
      const barGap = Math.max(2, Math.floor(barW / 4));
      const barStartX = Math.floor((canvas.width - bars * barW) / 2);
      const renderFrame = () => {
        if (stoppedEarly) return;
        const elapsed = (performance.now() - started) / 1000;
        ctx.fillStyle = bgColor.value;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        if (coverBitmap) {
          ctx.drawImage(coverBitmap, 0, 0, canvas.width, canvas.height);
        } else if (visualMode.value === 'waveform') {
          ctx.strokeStyle = fgColor.value;
          ctx.lineWidth = 3;
          ctx.beginPath();
          const centerSample = Math.floor(elapsed * outRate);
          const span = Math.max(256, Math.round(outRate * 0.25));
          const left = Math.max(0, centerSample - Math.floor(span / 2));
          for (let x = 0; x < 240; x++) {
            const idx = Math.min(mono.length - 1, left + Math.floor((x / 240) * span));
            const y = canvas.height / 2 - (mono[idx] || 0) * canvas.height * 0.38;
            if (x === 0) ctx.moveTo((x / 239) * canvas.width, y);
            else ctx.lineTo((x / 239) * canvas.width, y);
          }
          ctx.stroke();
        } else if (visualMode.value === 'spectrum') {
          ctx.fillStyle = fgColor.value;
          const centerSample = Math.floor(elapsed * outRate);
          const span = Math.max(256, Math.round(outRate * 0.08));
          const left = Math.max(0, centerSample - Math.floor(span / 2));
          for (let b = 0; b < bars; b++) {
            const segLo = Math.min(mono.length - 1, left + Math.floor((b / bars) * span));
            const segHi = Math.min(mono.length, Math.max(segLo + 1, left + Math.floor(((b + 1) / bars) * span)));
            let peak = 0;
            for (let s = segLo; s < segHi; s++) peak = Math.max(peak, Math.abs(mono[s] || 0));
            const barH = Math.max(4, Math.min(canvas.height * 0.72, peak * canvas.height * 0.72));
            const x = barStartX + b * barW;
            ctx.fillRect(x, (canvas.height - barH) / 2, Math.max(2, barW - barGap), barH);
          }
        }
        if (elapsed < duration && !disposed) {
          requestAnimationFrame(renderFrame);
        } else {
          if (recorder.state !== 'inactive') recorder.stop();
          try { srcNode.stop(); } catch {}
        }
      };
      renderFrame();
      const videoBlob = await done;
      if (disposed) return;
      const outName = `${stripMediaExtension(item.file.name)}.webm`;
      downloadBlob(videoBlob, outName);
      item.resultName = outName;
      item.resultBytes = videoBlob.size;
    } finally {
      coverBitmap?.close();
      stream?.getTracks().forEach((tr) => tr.stop());
      await audioCtx.close().catch(() => {});
    }
    return;
  }

  if (disposed) return;
  const wavBuffer = subtype.value === 'FLOAT' ? encodeFloat32Wav(resampled, outRate) : encodePcm16Wav(resampled, outRate);
  const wavBlob = new Blob([wavBuffer], { type: 'audio/wav' });
  const outName = `${stripMediaExtension(item.file.name)}.wav`;
  downloadBlob(wavBlob, outName);
  item.resultName = outName;
  item.resultBytes = wavBlob.size;
}

async function startBatch() {
  if (busy.value || !queue.value.length) return;
  errorMessage.value = '';
  noticeMessage.value = '';
  const port = mediaPort.value;

  let grant = outputGrant.value;
  if (port && !grant) {
    grant = await chooseOutputDirectory();
    if (!grant) return;
  }

  busy.value = true;
  let coverId: string | undefined;
  let succeeded = 0;

  try {
    if (port && mode.value === 'audio_to_video' && visualMode.value === 'image' && coverImageFile.value) {
      const stagedCover = await port.stage(coverImageFile.value);
      coverId = stagedCover.id;
    }

    const config: MediaConvertConfig = {
      mode: mode.value,
      output_format: outputFormat.value,
      sample_rate: sampleRate.value ? Number(sampleRate.value) : null,
      channels: channels.value ? Number(channels.value) : null,
      subtype: subtype.value,
      audio_bitrate: audioBitrateKbps.value * 1000,
      video_bitrate: videoBitrateKbps.value * 1000,
      width: width.value,
      height: height.value,
      fps: fps.value,
      visual_mode: visualMode.value,
      bg_color: bgColor.value,
      fg_color: fgColor.value,
      denoise: enableDenoise.value,
      denoise_method: denoiseMethod.value,
      denoise_strength: denoiseStrength.value,
    };

    for (const item of queue.value) {
      if (disposed) break;
      if (item.status === 'done') {
        succeeded++;
        continue;
      }
      item.status = 'running';
      item.error = undefined;
      try {
        if (port && grant) {
          const stagedId = item.stagedId ?? (await port.stage(item.file)).id;
          item.stagedId = undefined;
          try {
            const res = await port.convert(stagedId, grant.id, config, coverId);
            item.resultName = res.name;
            item.resultBytes = res.bytes;
          } catch (err) {
            void port.release(stagedId).catch(() => {});
            throw err;
          }
        } else {
          await convertBrowserFallback(item);
        }
        item.status = 'done';
        succeeded++;
      } catch (err) {
        item.status = 'error';
        item.error = err instanceof Error ? err.message : String(err);
      }
    }
    noticeMessage.value = t('batch_completed', { done: succeeded, total: queue.value.length });
  } catch (err) {
    errorMessage.value = err instanceof Error ? err.message : String(err);
  } finally {
    if (coverId && port) {
      void port.release(coverId).catch(() => {});
    }
    busy.value = false;
  }
}

onBeforeUnmount(() => {
  disposed = true;
  clearQueue();
});
</script>

<template>
  <ModuleFrame unified :label="t('title')" class="converter-page" :aria-busy="busy">
    <template #toolbar>
      <ModuleToolbar :label="t('toolbar')">
        <input ref="fileInput" type="file" :accept="MEDIA_ACCEPT" multiple hidden @change="onPickFiles" />
        <input ref="coverInput" type="file" accept=".png,.jpg,.jpeg,.bmp,.webp,image/*" hidden @change="onPickCover" />
        <button class="primary" :disabled="busy" @click="fileInput?.click()">
          <AppIcon name="folder" /> {{ t('select_files') }}
        </button>
        <button v-if="isDesktop" :disabled="busy" @click="chooseOutputDirectory">
          {{ outputGrant ? `${t('output_folder')}: ${outputGrant.label}` : t('choose_output_folder') }}
        </button>
        <button class="primary" :disabled="busy || !queue.length" @click="startBatch">
          {{ busy ? t('converting') : t('start_convert') }}
        </button>
        <button :disabled="busy || !queue.length" @click="clearQueue">{{ t('clear_list') }}</button>
      </ModuleToolbar>
    </template>

    <template #status>
      <ModuleStatus v-if="!isDesktop" kind="info" :message="t('browser_fallback_note')" />
      <ModuleStatus v-if="errorMessage" kind="error" :message="errorMessage" />
      <ModuleStatus v-if="noticeMessage" kind="info" :message="noticeMessage" />
    </template>

    <div class="converter-grid">
      <ModuleSection :label="t('input_queue')" :title="t('input_queue')">
        <div
          class="drop-zone"
          :class="{ active: dropActive }"
          @dragover.prevent="dropActive = true"
          @dragleave.prevent="dropActive = false"
          @drop.prevent="onDropFiles"
        >
          <p>{{ t('drop_hint') }}</p>
          <button type="button" :disabled="busy" @click="fileInput?.click()">{{ t('select_files') }}</button>
        </div>

        <ul v-if="queue.length" class="queue-list">
          <li v-for="item in queue" :key="item.id" class="queue-item">
            <div class="queue-meta">
              <strong>{{ item.file.name }}</strong>
              <small>
                {{ (item.file.size / 1048576).toFixed(2) }} MB
                <template v-if="item.probing"> · {{ t('probing') }}</template>
                <template v-else-if="item.probe">
                  · {{ item.probe.duration_s.toFixed(1) }} s
                  · {{ item.probe.audio_streams[0]?.sample_rate ? `${item.probe.audio_streams[0].sample_rate} Hz` : t('no_audio') }}
                  <template v-if="item.probe.has_video && item.probe.video_streams[0]">
                    · {{ item.probe.video_streams[0].width }}×{{ item.probe.video_streams[0].height }}
                  </template>
                </template>
              </small>
              <small v-if="item.status === 'done'" class="status-ok">
                ✓ {{ item.resultName }} ({{ ((item.resultBytes ?? 0) / 1048576).toFixed(2) }} MB)
              </small>
              <small v-else-if="item.status === 'running'" class="status-run">{{ t('converting') }}</small>
              <small v-else-if="item.status === 'error'" class="status-err">{{ item.error }}</small>
            </div>
            <button type="button" :disabled="busy" @click="removeItem(item.id)">{{ t('remove') }}</button>
          </li>
        </ul>
      </ModuleSection>

      <ModuleSection :label="t('conversion_settings')" :title="t('conversion_settings')">
        <div class="settings-form">
          <label>
            <span>{{ t('mode') }}</span>
            <select :value="mode" :disabled="busy" @change="setMode(($event.target as HTMLSelectElement).value as ConversionMode)">
              <option value="audio_to_audio">{{ t('mode_audio_to_audio') }}</option>
              <option value="video_to_audio">{{ t('mode_video_to_audio') }}</option>
              <option value="audio_to_video">{{ t('mode_audio_to_video') }}</option>
              <option v-if="isDesktop" value="video_to_video">{{ t('mode_video_to_video') }}</option>
            </select>
          </label>

          <label>
            <span>{{ t('target_format') }}</span>
            <select v-model="outputFormat" :disabled="busy">
              <option v-for="fmt in availableFormats" :key="fmt" :value="fmt">{{ fmt.toUpperCase() }}</option>
            </select>
          </label>

          <label>
            <span>{{ t('sample_rate') }}</span>
            <select v-model="sampleRate" :disabled="busy">
              <option value="">{{ t('keep_original') }}</option>
              <option :value="16000">16000 Hz</option>
              <option :value="22050">22050 Hz</option>
              <option :value="32000">32000 Hz</option>
              <option :value="44100">44100 Hz</option>
              <option :value="48000">48000 Hz</option>
              <option :value="96000">96000 Hz</option>
            </select>
          </label>

          <label>
            <span>{{ t('channels') }}</span>
            <select v-model="channels" :disabled="busy">
              <option value="">{{ t('keep_original') }}</option>
              <option :value="1">{{ t('mono') }}</option>
              <option :value="2">{{ t('stereo') }}</option>
            </select>
          </label>

          <label v-if="outputFormat === 'wav' || outputFormat === 'aiff'">
            <span>{{ t('wav_subtype') }}</span>
            <select v-model="subtype" :disabled="busy">
              <option value="PCM_16">16-bit PCM</option>
              <option v-if="isDesktop" value="PCM_24">24-bit PCM</option>
              <option value="FLOAT">32-bit Float</option>
            </select>
          </label>

          <label v-if="isDesktop && outputFormat !== 'wav' && outputFormat !== 'flac' && outputFormat !== 'aiff'">
            <span>{{ t('audio_bitrate') }}</span>
            <select v-model.number="audioBitrateKbps" :disabled="busy">
              <option :value="96">96 kbps</option>
              <option :value="128">128 kbps</option>
              <option :value="192">192 kbps</option>
              <option :value="256">256 kbps</option>
              <option :value="320">320 kbps</option>
            </select>
          </label>

          <template v-if="isVideoOutput">
            <label v-if="mode === 'audio_to_video'">
              <span>{{ t('visual_style') }}</span>
              <select v-model="visualMode" :disabled="busy">
                <option value="waveform">{{ t('visual_waveform') }}</option>
                <option value="spectrum">{{ t('visual_spectrum') }}</option>
                <option value="image">{{ t('visual_image') }}</option>
                <option value="solid">{{ t('visual_solid') }}</option>
              </select>
            </label>

            <label v-if="mode === 'audio_to_video' && visualMode === 'image'">
              <span>{{ t('cover_image') }}</span>
              <button type="button" :disabled="busy" @click="coverInput?.click()">
                {{ coverImageFile ? coverImageFile.name : t('choose_cover_image') }}
              </button>
            </label>

            <label v-if="mode === 'audio_to_video' && visualMode !== 'image'">
              <span>{{ t('bg_color') }}</span>
              <input v-model="bgColor" type="color" :disabled="busy" />
            </label>

            <label v-if="mode === 'audio_to_video' && (visualMode === 'waveform' || visualMode === 'spectrum')">
              <span>{{ t('fg_color') }}</span>
              <input v-model="fgColor" type="color" :disabled="busy" />
            </label>

            <label>
              <span>{{ t('resolution') }}</span>
              <select :value="`${width}x${height}`" :disabled="busy" @change="applyResolution(($event.target as HTMLSelectElement).value)">
                <option v-for="res in RESOLUTION_PRESETS" :key="res.label" :value="`${res.width}x${res.height}`">
                  {{ res.label }}
                </option>
              </select>
            </label>

            <label>
              <span>{{ t('fps') }}</span>
              <input v-model.number="fps" type="number" min="10" max="60" :disabled="busy" />
            </label>

            <label v-if="isDesktop">
              <span>{{ t('video_bitrate') }}</span>
              <select v-model.number="videoBitrateKbps" :disabled="busy">
                <option :value="1000">1000 kbps</option>
                <option :value="2500">2500 kbps</option>
                <option :value="5000">5000 kbps</option>
                <option :value="8000">8000 kbps</option>
              </select>
            </label>
          </template>

          <label class="checkbox-row">
            <input v-model="enableDenoise" type="checkbox" :disabled="busy" />
            <span>{{ t('enable_denoise') }}</span>
          </label>

          <template v-if="enableDenoise">
            <label>
              <span>{{ tr('modules.neural.denoise_method') }}</span>
              <select v-model="denoiseMethod" :disabled="busy">
                <option value="spectral">{{ tr('modules.neural.spectral') }}</option>
                <option v-if="isDesktop" value="dpdfnet">DPDFNet</option>
              </select>
            </label>
            <label v-if="denoiseMethod === 'spectral'">
              <span>{{ t('denoise_strength') }}</span>
              <input v-model.number="denoiseStrength" type="number" min="0.1" max="2.0" step="0.1" :disabled="busy" />
            </label>
          </template>
        </div>
      </ModuleSection>
    </div>
  </ModuleFrame>
</template>

<style scoped>
.converter-grid{display:grid;grid-template-columns:minmax(280px,1.15fr) minmax(280px,1fr);gap:14px;align-items:start}
@media(max-width:860px){.converter-grid{grid-template-columns:1fr}}
.drop-zone{border:2px dashed var(--border);border-radius:var(--radius);padding:20px;text-align:center;background:var(--app);display:grid;gap:10px;justify-items:center}
.drop-zone.active{border-color:var(--accent);background:var(--selected)}
.queue-list{list-style:none;margin:12px 0 0;padding:0;display:grid;gap:8px}
.queue-item{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 10px;border:1px solid var(--border);border-radius:var(--radius);background:var(--panel)}
.queue-meta{display:grid;gap:2px;min-width:0}
.queue-meta strong,.queue-meta small{overflow-wrap:anywhere}
.status-ok{color:var(--accent)}
.status-run{color:var(--muted)}
.status-err{color:var(--danger)}
.settings-form{display:grid;gap:10px}
.settings-form>label{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.settings-form select,.settings-form input[type=number]{min-width:160px;max-width:100%}
.settings-form label.checkbox-row{justify-content:flex-start}
</style>
