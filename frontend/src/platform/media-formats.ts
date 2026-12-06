import type { ResearchFile } from './research.ts';

export interface ModelDownloadPlan {runtime_required:boolean;runtime_download_bytes:number;model_download_bytes:number;total_download_bytes:number;required_free_bytes:number;archive_metadata_extra?:boolean}
export interface MediaStreamInfo { index: number; codec: string; sample_rate?: number; channels?: number; width?: number; height?: number; fps?: number; }
export interface MediaProbeResult { format: string; duration_s: number; size_bytes: number; has_audio: boolean; has_video: boolean; audio_streams: MediaStreamInfo[]; video_streams: MediaStreamInfo[]; }
export interface MediaConvertConfig {
  mode: 'audio_to_audio' | 'video_to_audio' | 'audio_to_video' | 'video_to_video';
  output_format: string;
  sample_rate?: number | null;
  channels?: number | null;
  subtype?: 'PCM_16' | 'PCM_24' | 'FLOAT';
  audio_bitrate?: number;
  video_bitrate?: number;
  width?: number;
  height?: number;
  fps?: number;
  visual_mode?: 'waveform' | 'spectrum' | 'image' | 'solid';
  bg_color?: string;
  fg_color?: string;
  denoise?: boolean;
  denoise_method?: 'spectral' | 'dpdfnet';
  denoise_strength?: number;
}
export interface DesktopMediaPort {
  stage(file: File, onProgress?: (value: number) => void): Promise<{ id: string; name: string; size: number }>;
  release(id: string): Promise<void>;
  probe(id: string): Promise<MediaProbeResult>;
  toWav(file: File, preserveBounds?: boolean): Promise<File>;
  convert(id: string, directoryId: string, config: MediaConvertConfig, coverId?: string): Promise<{ name: string; bytes: number; sha256: string }>;
  importFiles(files: File[], onProgress?: (value: number) => void): Promise<ResearchFile[]>;
}

export const AUDIO_EXTENSIONS = [
  '.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.wma', '.aiff', '.aif', '.amr',
] as const;

export const VIDEO_EXTENSIONS = [
  '.mp4', '.mkv', '.mov', '.avi', '.webm', '.wmv', '.flv', '.m4v', '.ts', '.mts', '.mpeg', '.mpg',
] as const;

export const ALL_MEDIA_EXTENSIONS = [...AUDIO_EXTENSIONS, ...VIDEO_EXTENSIONS] as const;

export const MEDIA_ACCEPT = [
  ...ALL_MEDIA_EXTENSIONS,
  'audio/*',
  'video/*',
].join(',');

export function mediaExtension(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

export function isWavFile(name: string): boolean {
  return mediaExtension(name) === '.wav';
}

export function isAudioExtension(name: string): boolean {
  const ext = mediaExtension(name);
  return (AUDIO_EXTENSIONS as readonly string[]).includes(ext);
}

export function isVideoExtension(name: string): boolean {
  const ext = mediaExtension(name);
  return (VIDEO_EXTENSIONS as readonly string[]).includes(ext);
}

export function isMediaFile(name: string): boolean {
  const ext = mediaExtension(name);
  return (ALL_MEDIA_EXTENSIONS as readonly string[]).includes(ext);
}

export function stripMediaExtension(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot > 0 ? name.slice(0, dot) : name;
}
