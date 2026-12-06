import {computed, ref, watch} from 'vue';
import {LocalAssets} from '../platform/local-assets.ts';
import {applicationIcon, prepareIcon} from './app-icon.ts';
import {prepareBackground} from './background.ts';

const avatarKey = 'ptb.assistant.avatar.v1';
const visibilityKey = 'ptb.assistant.visible.v1';
function readLocal(key: string): string | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}
function writeLocal(key: string, value: string | null) {
  try {
    if (typeof localStorage === 'undefined') return;
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {}
}
export const assistantVisible = ref(readLocal(visibilityKey) !== 'false');
watch(assistantVisible, value => writeLocal(visibilityKey, String(value)));
export const customAvatar = ref('');
export const assistantAvatar = computed(() => customAvatar.value || applicationIcon.value);
export const wallpaper = ref('');
export const appearanceBusy = ref(false);
let store: LocalAssets | undefined;
let loading: Promise<void> | undefined;

function displayWallpaper(blob: Blob | null) {
  const previous = wallpaper.value;
  wallpaper.value = blob ? URL.createObjectURL(blob) : '';
  if (previous) URL.revokeObjectURL(previous);
}

function readAvatar() {
  customAvatar.value = readLocal(avatarKey) || '';
}

export function loadAssistantAppearance() {
  if (!loading) {
    loading = (async () => {
      readAvatar();
      store ??= new LocalAssets('desktop', 'assistant-appearance');
      const saved = await store.value<Blob>('wallpaper');
      displayWallpaper(saved instanceof Blob ? saved : null);
    })().catch(error => { loading = undefined; throw error; });
  }
  return loading;
}

window.addEventListener('storage', event => {
  if (!event.key || event.key === avatarKey) readAvatar();
  if (!event.key || event.key === visibilityKey) assistantVisible.value = readLocal(visibilityKey) !== 'false';
});

export async function setAssistantAvatar(file?: File) {
  const data = file ? await prepareIcon(file) : '';
  writeLocal(avatarKey, data || null);
  customAvatar.value = data;
}

export async function setAssistantWallpaper(file?: File) {
  await loadAssistantAppearance();
  const blob = file ? (await prepareBackground(file)).blob : null;
  await store!.setValue('wallpaper', blob);
  displayWallpaper(blob);
}
