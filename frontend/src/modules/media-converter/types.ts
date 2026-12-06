import type { MediaProbeResult } from '../../platform/media-formats.ts';

export type ConversionMode = 'audio_to_audio' | 'video_to_audio' | 'audio_to_video' | 'video_to_video';
export type VisualMode = 'waveform' | 'spectrum' | 'image' | 'solid';

export const AUDIO_OUTPUT_FORMATS = ['wav', 'mp3', 'flac', 'ogg', 'opus', 'm4a', 'aac', 'aiff'] as const;
export const VIDEO_OUTPUT_FORMATS = ['mp4', 'mkv', 'webm', 'mov', 'avi'] as const;

export const RESOLUTION_PRESETS = [
  { label: '1920 × 1080 (1080p)', width: 1920, height: 1080 },
  { label: '1280 × 720 (720p)', width: 1280, height: 720 },
  { label: '854 × 480 (480p)', width: 854, height: 480 },
  { label: '1080 × 1080 (1:1)', width: 1080, height: 1080 },
] as const;

export interface MediaQueueItem {
  id: string;
  file: File;
  probe?: MediaProbeResult;
  probing: boolean;
  status: 'pending' | 'running' | 'done' | 'error';
  resultName?: string;
  resultBytes?: number;
  error?: string;
  stagedId?: string;
}
