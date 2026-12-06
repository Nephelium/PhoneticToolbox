/** Shared media staging, silent conversion to WAV, and research import helper. */
import { decodeBlobToChannels, encodePcm16Wav } from './denoise.ts';
import { isMediaFile, isWavFile, MEDIA_ACCEPT, stripMediaExtension, type DesktopMediaPort } from './media-formats.ts';
import type { ResearchFile, ResearchFiles } from './research.ts';
export { isMediaFile, MEDIA_ACCEPT, stripMediaExtension };

const CHUNK_BYTES = 262144;

export function encodeChunkBase64(bytes: ArrayBuffer): string {
  const view = new Uint8Array(bytes);
  let binary = '';
  for (let i = 0; i < view.length; i += 32768) {
    binary += String.fromCharCode(...view.subarray(i, i + 32768));
  }
  return btoa(binary);
}

export function decodeBase64ToBytes(encoded: string): Uint8Array<ArrayBuffer> {
  const binary = atob(encoded);
  const out = new Uint8Array(new ArrayBuffer(binary.length));
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export async function desktopUploadMediaChunks(
  task: <T = any>(body: unknown) => Promise<T>,
  file: Blob & { name?: string },
  onProgress?: (value: number) => void,
): Promise<{ id: string; name: string; size: number }> {
  const name = file.name || 'media.bin';
  const upload = await task<{ id: string }>({ op: 'media_upload_begin', name, size: file.size });
  try {
    for (let offset = 0; offset < file.size; offset += CHUNK_BYTES) {
      const slice = await file.slice(offset, offset + CHUNK_BYTES).arrayBuffer();
      await task({
        op: 'media_upload_block',
        id: upload.id,
        offset,
        base64: encodeChunkBase64(slice),
      });
      onProgress?.(Math.min(1, (offset + slice.byteLength) / Math.max(1, file.size)));
    }
    return await task<{ id: string; name: string; size: number }>({ op: 'media_upload_finish', id: upload.id });
  } catch (error) {
    await task({ op: 'media_upload_abort', id: upload.id }).catch(() => {});
    throw error;
  }
}

export async function convertFileToWavClient(file: File): Promise<File> {
  if (isWavFile(file.name)) return file;
  const { channels, sampleRate } = await decodeBlobToChannels(file);
  const wav = encodePcm16Wav(channels, sampleRate);
  const name = `${stripMediaExtension(file.name)}.wav`;
  return new File([wav], name, { type: 'audio/wav', lastModified: file.lastModified });
}

export async function ensureWavFile(
  file: File,
  media?: DesktopMediaPort,
  preserveBounds = true,
): Promise<File> {
  if (isWavFile(file.name)) return file;
  if (media) {
    return media.toWav(file, preserveBounds);
  }
  return convertFileToWavClient(file);
}

export async function importResearchFiles(
  adapter: ResearchFiles,
  files: File[],
  onProgress?: (value: number) => void,
): Promise<ResearchFile[]> {
  if (!files.length) return [];
  if (adapter.addImported) {
    return adapter.addImported(files, onProgress);
  }
  const normalized = await Promise.all(
    files.map(async (file) => {
      if (isMediaFile(file.name) && !isWavFile(file.name)) {
        return ensureWavFile(file, adapter.media, true);
      }
      return file;
    }),
  );
  if (adapter.kind === 'preview' && adapter.add) {
    adapter.add(normalized);
    onProgress?.(1);
    return adapter.list();
  }
  if (adapter.upload) {
    await adapter.upload(normalized, onProgress ?? (() => {}));
    return adapter.list();
  }
  return [];
}

export async function importIncomingFiles(
  incoming: File[],
  adapter: ResearchFiles,
  refresh: () => Promise<void>,
  setBusy: (value: boolean) => void,
  setError: (value: unknown) => void,
  afterImport?: (list: ResearchFile[], before: Set<string>) => void | Promise<void>,
  filter?: (file: File) => boolean,
): Promise<void> {
  const valid = filter ? incoming.filter(filter) : incoming;
  if (!valid.length) return;
  setBusy(true);
  setError('');
  try {
    const before = afterImport ? new Set((await adapter.list()).map((f) => f.id)) : undefined;
    await importResearchFiles(adapter, valid);
    await refresh();
    if (afterImport && before) {
      await afterImport(await adapter.list(), before);
    }
  } catch (e) {
    setError(e);
  } finally {
    setBusy(false);
  }
}

export function importInputFiles(
  event: Event,
  ...rest: [
    ResearchFiles,
    () => Promise<void>,
    (value: boolean) => void,
    (value: unknown) => void,
    ((list: ResearchFile[], before: Set<string>) => void | Promise<void>)?,
    ((file: File) => boolean)?,
  ]
): Promise<void> {
  const input = event.target as HTMLInputElement;
  const list = Array.from(input.files ?? []);
  input.value = '';
  return importIncomingFiles(list, ...rest);
}

export function importDropFiles(
  event: DragEvent,
  ...rest: [
    ResearchFiles,
    () => Promise<void>,
    (value: boolean) => void,
    (value: unknown) => void,
    ((list: ResearchFile[], before: Set<string>) => void | Promise<void>)?,
    ((file: File) => boolean)?,
  ]
): void {
  const list = Array.from(event.dataTransfer?.files ?? []);
  if (list.length) void importIncomingFiles(list, ...rest);
}

export function mediaImporters(
  adapter: ResearchFiles,
  refresh: () => Promise<void>,
  setBusy: (value: boolean) => void,
  setError: (err: unknown) => void,
  afterImport?: (list: ResearchFile[], before: Set<string>) => void | Promise<void>,
  filter?: (file: File) => boolean,
) {
  return {
    add: (event: Event) => {
      void importInputFiles(event, adapter, refresh, setBusy, setError, afterImport, filter);
    },
    drop: (event: DragEvent) => {
      importDropFiles(event, adapter, refresh, setBusy, setError, afterImport, filter);
    },
  };
}
