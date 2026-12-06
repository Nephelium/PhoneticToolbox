import { markRaw, ref, type ComputedRef, type Ref, type ShallowRef } from 'vue';
import { messageRef, type MessageDescriptor } from '../../i18n/index.ts';
import { joinMessages, uiErrorMessage, uiMessage } from '../module-localization.ts';
import { denoiseMediaBlobClient } from '../../platform/denoise.ts';
export { MEDIA_ACCEPT, isVideoExtension } from '../../platform/media-formats.ts';
import { isVideoExtension } from '../../platform/media-formats.ts';
import type { AlignmentWaveform } from './alignment.ts';
import type { LipPort, LipResult, LipRow } from './port.ts';
import type { CaptureMode } from './state.ts';

export function lipCurvePath(data: readonly LipRow[], key: string): string {
  if (!data.length) return '';
  const values = data.map((r) => r.metrics?.[key]).filter((x): x is number => typeof x === 'number' && Number.isFinite(x));
  if (!values.length) return '';
  const low = Math.min(...values);
  const high = Math.max(...values);
  const start = data[0].time_s;
  const end = data.at(-1)!.time_s;
  let path = '';
  let connected = false;
  for (const r of data) {
    const value = r.metrics?.[key];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      connected = false;
      continue;
    }
    const x = 10 + ((r.time_s - start) / Math.max(0.001, end - start)) * 580;
    const y = 110 - ((value - low) / Math.max(1e-9, high - low)) * 90;
    path += `${connected ? 'L' : 'M'}${x.toFixed(2)},${y.toFixed(2)} `;
    connected = true;
  }
  return path;
}

export function buildLipCaptureMetadata(
  meta: Record<string, any> & { inference_requested?: boolean },
  frames: unknown[],
  files: unknown,
  offset: number,
  inspection: Record<string, any> | undefined,
  recordedMode: CaptureMode | 'offline',
  saveVideo: boolean,
  saveAnimation: boolean,
): Blob {
  return new Blob(
    [
      JSON.stringify({
        ...meta,
        resources: meta.inference_requested ? files : null,
        lip_manual_offset: offset,
        inspection: inspection ? { audio: inspection.audio, first_video_pts_s: inspection.first_video_pts_s } : null,
        save_options: recordedMode === 'record_then_analyze' ? { video: true, animation: false } : { video: saveVideo, animation: saveAnimation },
        frames,
      }),
    ],
    { type: 'application/json' },
  );
}

export interface RecordingDenoiseResult {
  blob?: Blob;
  inspection?: Record<string, any>;
  waveform?: AlignmentWaveform;
  downloadedOnly: boolean;
}

export async function runLipRecordingDenoise(
  baseBlob: Blob,
  method: 'spectral' | 'dpdfnet',
  port: LipPort,
  decodeWaveform: (blob: Blob) => Promise<void>,
): Promise<RecordingDenoiseResult> {
  if (port.denoiseRecording) {
    const result = await port.denoiseRecording(baseBlob, method, 1);
    return {
      blob: result.blob,
      inspection: result.inspection,
      waveform: result.inspection.waveform,
      downloadedOnly: false,
    };
  }
  const wavBlob = await denoiseMediaBlobClient(baseBlob, 1);
  await decodeWaveform(wavBlob);
  const a = document.createElement('a');
  const url = URL.createObjectURL(wavBlob);
  a.href = url;
  a.download = 'denoised-audio.wav';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  return { downloadedOnly: true };
}

export function useLipMediaTools(ctx: {
  error: ReturnType<typeof messageRef>;
  notice: ReturnType<typeof messageRef>;
  progress: ReturnType<typeof messageRef>;
  busy: Ref<boolean>;
  recording: ComputedRef<boolean>;
  mode: Ref<CaptureMode | 'offline'>;
  files: Ref<File[]>;
  inspection: ShallowRef<Record<string, any> | undefined>;
  waveform: ShallowRef<AlignmentWaveform | null>;
  recordingUrl: Ref<string>;
  port: ComputedRef<LipPort>;
  isDisposed: () => boolean;
  captureBlob: () => Blob | undefined;
  decodeWaveform: (blob: Blob) => Promise<void>;
  setupCaptureReplay: () => void;
  clearRecordingUrl: () => void;
  autoDenoise: Ref<boolean>;
  denoiseMethod: Ref<'spectral' | 'dpdfnet'>;
  denoising: Ref<boolean>;
  isDenoised: Ref<boolean>;
  dropActive: Ref<boolean>;
  getRaw: () => Blob | undefined;
  setRaw: (b?: Blob) => void;
  getCurr: () => Blob | undefined;
  setCurr: (b?: Blob) => void;
}) {
  async function denoiseCurrentRecording(fromStop = false) {
    const base = ctx.getRaw() ?? ctx.getCurr() ?? ctx.captureBlob();
    if (ctx.isDisposed() || !base || ctx.denoising.value || (ctx.busy.value && !fromStop)) return;
    ctx.denoising.value = true;
    ctx.busy.value = true;
    if (!fromStop) {
      ctx.error.value = '';
      ctx.notice.value = '';
    }
    ctx.progress.value = uiMessage('modules.lip-extraction.denoising_recording');
    try {
      const out = await runLipRecordingDenoise(base, ctx.denoiseMethod.value, ctx.port.value, ctx.decodeWaveform);
      if (ctx.isDisposed()) return;
      if (!out.downloadedOnly && out.blob) {
        ctx.setCurr(out.blob);
        ctx.inspection.value = out.inspection;
        ctx.waveform.value = out.waveform!;
        ctx.clearRecordingUrl();
        ctx.recordingUrl.value = URL.createObjectURL(out.blob);
        ctx.setupCaptureReplay();
        ctx.notice.value = uiMessage('modules.lip-extraction.recording_denoised');
      } else {
        ctx.notice.value = uiMessage('modules.lip-extraction.recording_denoised_audio_downloaded');
      }
      ctx.isDenoised.value = true;
    } catch (e) {
      ctx.error.value = uiErrorMessage(e);
    } finally {
      ctx.denoising.value = false;
      ctx.busy.value = false;
      ctx.progress.value = '';
    }
  }

  async function restoreOriginalRecording() {
    const rawBlob = ctx.getRaw();
    if (ctx.isDisposed() || !rawBlob || ctx.busy.value || ctx.denoising.value) return;
    ctx.setCurr(rawBlob);
    ctx.isDenoised.value = false;
    ctx.clearRecordingUrl();
    ctx.recordingUrl.value = URL.createObjectURL(rawBlob);
    ctx.busy.value = true;
    ctx.progress.value = uiMessage('modules.lip-extraction.checking_audio_timeline');
    try {
      if (ctx.port.value.inspectRecording) {
        ctx.inspection.value = await ctx.port.value.inspectRecording(rawBlob);
        ctx.waveform.value = ctx.inspection.value.waveform;
      } else {
        await ctx.decodeWaveform(rawBlob);
      }
      ctx.setupCaptureReplay();
    } catch (e) {
      ctx.error.value = uiErrorMessage(e);
    } finally {
      ctx.busy.value = false;
      ctx.progress.value = '';
    }
  }

  function acceptOfflineFiles(incoming: File[]) {
    ctx.error.value = '';
    ctx.notice.value = '';
    const valid = incoming.filter((f) => isVideoExtension(f.name));
    if (!valid.length) {
      ctx.error.value = uiMessage('modules.lip-extraction.select_one_or_more_videos_to_analyse');
      return;
    }
    ctx.files.value = valid;
    if (ctx.files.value.length > 100) {
      ctx.files.value = [];
      ctx.error.value = uiMessage('modules.lip-extraction.up_to_100_videos_per_batch');
    }
  }

  function choose(event: Event) {
    const input = event.target as HTMLInputElement;
    acceptOfflineFiles(Array.from(input.files ?? []));
    input.value = '';
  }

  function dropOfflineFiles(event: DragEvent) {
    ctx.dropActive.value = false;
    if (ctx.recording.value || ctx.busy.value) return;
    const incoming = Array.from(event.dataTransfer?.files ?? []).filter((f) => isVideoExtension(f.name));
    if (!incoming.length) return;
    if (ctx.mode.value !== 'offline') ctx.mode.value = 'offline';
    acceptOfflineFiles(incoming);
  }

  async function analyzeBatch(p: {
    recording: boolean;
    canAnalyze: boolean;
    filter: boolean;
    cutoff: number;
    results: LipResult[];
    selection: Ref<number>;
    batchIds: Ref<string[]>;
    saveAll: Ref<boolean>;
    saveVideo: Ref<boolean>;
    saveAnimation: Ref<boolean>;
    sourceUrls: Ref<Record<string, string>>;
    unsaved: Set<string>;
    resultDirty: Ref<boolean>;
    stopReplay: () => void;
    refreshHistory: () => Promise<void>;
    setAbort: (a?: AbortController) => void;
  }) {
    if (!ctx.files.value.length || p.recording || ctx.busy.value || !p.canAnalyze) return;
    if (p.results.length + ctx.files.value.length > 100) {
      ctx.error.value = uiMessage('modules.lip-extraction.this_page_processes_up_to_100_results_work_in');
      return;
    }
    ctx.error.value = '';
    ctx.notice.value = '';
    ctx.busy.value = true;
    const ctrl = new AbortController();
    p.setAbort(ctrl);
    p.batchIds.value = [];
    p.saveAll.value = true;
    p.saveVideo.value = p.saveAnimation.value = true;
    const failures: (string | MessageDescriptor)[] = [];
    try {
      p.stopReplay();
      for (const file of ctx.files.value) {
        if (ctrl.signal.aborted) break;
        try {
          ctx.progress.value = uiMessage('modules.lip-extraction.preparing_value', { v0: file.name });
          const result = await ctx.port.value.analyze(file, { filter_enabled: p.filter, cutoff_hz: p.cutoff }, ctrl.signal, (text) => {
            ctx.progress.value = joinMessages(file.name, '：', text);
          });
          if (ctx.isDisposed()) return;
          p.results.forEach((r) => (r.rows = []));
          result.rows = markRaw(result.rows);
          p.sourceUrls.value[result.id] = URL.createObjectURL(file);
          p.results.push(result);
          p.selection.value = p.results.length - 1;
          p.batchIds.value.push(result.id);
          p.unsaved.add(result.id);
          p.resultDirty.value = true;
        } catch (e) {
          failures.push(joinMessages(file.name, '：', uiErrorMessage(e)));
          if (ctrl.signal.aborted) break;
        }
      }
      ctx.notice.value = uiMessage('modules.lip-extraction.completed_value_value_files_results_await_saving', { v0: p.batchIds.value.length, v1: ctx.files.value.length });
      if (failures.length) ctx.error.value = joinMessages(...failures.flatMap((item, index) => (index ? ['；', item] : [item])));
    } finally {
      ctx.progress.value = '';
      p.setAbort(undefined);
      try {
        if (!ctx.isDisposed()) await p.refreshHistory();
      } finally {
        ctx.busy.value = false;
      }
    }
  }

  return {
    denoiseCurrentRecording,
    restoreOriginalRecording,
    choose,
    dropOfflineFiles,
    analyzeBatch,
  };
}
