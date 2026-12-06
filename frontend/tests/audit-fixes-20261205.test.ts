import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {matchingTable} from '../src/modules/parameter-display/state.ts';
import {portableAnnotation} from '../src/platform/annotation.ts';
import {renderReleaseNotes} from '../src/platform/release-notes.ts';
import type {ResearchFiles} from '../src/platform/research.ts';

const FRONTEND = path.resolve(import.meta.dirname, '..');
const read = (rel: string) => fs.readFileSync(path.join(FRONTEND, rel), 'utf8');

test('2026-12-05 frontend audit: non-WAV media stems match parameter tables and TextGrid targets', async () => {
  const mp3 = {id: 'a1', name: 'sample.mp3', size: 128, kind: 'audio' as const};
  const sqlite = {id: 'p1', name: 'sample.ptb.sqlite', size: 64, kind: 'parameter' as const};
  assert.equal(matchingTable(mp3, [sqlite])?.id, 'p1');

  const files: ResearchFiles = {
    kind: 'browser',
    async list() { return []; },
    async read() { return {buffer: new ArrayBuffer(0), sha256: '0'}; },
    async textgrid() { return {sha256: '0', tiers: []}; },
    dispose() {},
  };
  const port = portableAnnotation(files);
  const target = await port.target({id: 'v1', name: 'clip.mp4', size: 200, kind: 'audio'}, 'textgrid');
  assert.equal(target.name, 'clip_自动保存.TextGrid');
});

test('2026-12-05 frontend audit: buttons.ts sets high-opacity threshold and buttons.css keeps UI-1/UI-2 & zero outline', async () => {
  const doc = {
    documentElement: {
      dataset: {} as Record<string, string>,
      style: {setProperty(_k: string, _v: string) {}},
    },
  };
  (globalThis as Record<string, unknown>).document = doc;
  const {setButtonAppearance} = await import('../src/state/buttons.ts');
  setButtonAppearance({material: 'glass', glassOpacity: 54});
  assert.equal(doc.documentElement.dataset.buttonGlassHigh, 'off');
  setButtonAppearance({glassOpacity: 55});
  assert.equal(doc.documentElement.dataset.buttonGlassHigh, 'on');

  const buttonsCss = read('src/design/buttons.css');
  const badOutlines = [...buttonsCss.matchAll(/\boutline(?:-width|-style)?\s*:\s*([^;}\n]+)/gi)]
    .map(m => m[1].trim())
    .filter(v => !/^(?:none|0)(?:\s*!important)?$/i.test(v));
  assert.deepEqual(badOutlines, []);
  assert(buttonsCss.includes('.prediction-control:focus-visible>button:where(:not(.nav-item)):disabled'));
  assert(buttonsCss.includes('box-shadow:inset 0 0 0 2px var(--accent)!important'));
  assert(buttonsCss.includes('[data-button-glass-high=on][data-button-material=glass]'));
  assert(buttonsCss.includes('.tab-wrap.active{border-bottom:2px solid var(--panel)!important}'));
});

test('2026-12-05 frontend audit: background.css protects floating overlays and focused form controls', () => {
  const bgCss = read('src/design/background.css');
  for (const selector of ['.m17-detail-panel', '.m17-help-panel', '.abstract-tooltip', '.paper-context']) {
    assert(bgCss.includes(selector), `expected ${selector} in background.css`);
  }
  assert(bgCss.includes(':is(input,textarea,select,[contenteditable=true]):focus-visible'));
  const badOutlines = [...bgCss.matchAll(/\boutline(?:-width|-style)?\s*:\s*([^;}\n]+)/gi)];
  assert.deepEqual(badOutlines, []);
});

test('2026-12-05 frontend audit: regression guards across platform, shell, components, and M10 iframe', () => {
  const research = read('src/platform/research.ts');
  assert(research.includes('recordingSave&&recordingSave.expected===expected'));
  assert(research.includes("String(e?.code).includes('conflict'))recordingSave=undefined"));

  const browserRec = read('src/platform/browser-recording-project.ts');
  assert(browserRec.includes("kind==='denoise'?'denoised':kind"));

  const audition = read('src/state/media-audition.ts');
  assert(audition.includes('Number.isFinite(el.duration)&&el.duration>600'));
  assert(audition.includes('decoded.duration>600'));

  const shell = read('src/app/AppShell.vue');
  assert(shell.includes(`:key="researchContext.key+':M10'"`));
  assert(shell.includes(`:key="researchContext.key+':converter'"`));

  const feedbackThread = read('src/components/FeedbackThread.vue');
  assert(feedbackThread.includes('pendingRefresh'));

  const monitor = read('public/vocal-tract/monitor.js');
  assert(monitor.includes('clearInterval(timer);observer.disconnect()'));

  const app = read('public/vocal-tract/app.js');
  assert(app.includes('monitorHandle?.dispose();chartResizeObserver?.disconnect();vowelSpace?.dispose();viewer?.dispose()'));

  const scene = read('public/vocal-tract/scene.js');
  assert(scene.includes('this.disposed||this.sagittal||document.hidden'));
  assert(scene.includes('this.handleSkins?.idle?.dispose();this.handleSkins?.held?.dispose()'));

  const v3Css = read('public/vocal-tract/v3.css');
  assert(!v3Css.includes('--ipa-font'));
  assert(v3Css.includes('font-family:var(--font-ipa,"PTB-Doulos"),serif'));
  assert(v3Css.includes('.voxfigura-cta'));

  const v3Html = read('public/vocal-tract/index.html');
  assert(v3Html.includes('id="voxfiguraLink"'));
  assert(v3Html.includes('class="voxfigura-cta"'));
  assert(v3Html.includes('href="https://www.phonetictoolbox.com/voxfigura/"'));
  assert(v3Html.includes('target="_blank" rel="noopener noreferrer"'));
  const inspectorLine = v3Html.split('\n').find(l => l.includes('class="inspector-title"')) ?? '';
  const viewToolbarLine = v3Html.split('\n').find(l => l.includes('class="view-toolbar"')) ?? '';
  assert(inspectorLine.includes('id="voxfiguraLink"'), 'voxfiguraLink should sit in inspector-title alongside Help and Methods');
  assert(!viewToolbarLine.includes('id="voxfiguraLink"'), 'voxfiguraLink should not clutter view-toolbar');
  assert(!app.includes("window.open('https://www.phonetictoolbox.com/voxfigura/'"));

  const seal = read('src/components/WebModuleSeal.vue');
  assert(seal.includes('<slot name="actions"/>'));
  const vocalPage = read('src/modules/vocal-tract/VocalTractPage.vue');
  assert(vocalPage.includes('<template #actions>'));
  assert(vocalPage.includes('https://www.phonetictoolbox.com/voxfigura/'));

  for (const name of ['3.2.0.md', '3.2.0.en.md', '3.2.0.ja.md']) {
    const md = fs.readFileSync(path.join(FRONTEND, '..', 'release', 'notes', name), 'utf8');
    const html = renderReleaseNotes(md);
    assert(html.includes('href="https://www.zhihu.com/hackathon/project/159?activity_code=zhihu_hackathon_2026_p3" target="_blank" rel="noopener noreferrer"'), `${name} missing Zhihu Hackathon link`);
    assert(!html.includes('href="https://www.phonetictoolbox.com/voxfigura/"'), `${name} should link to Zhihu Hackathon rather than direct /voxfigura/`);
    assert(!/<script|<img/i.test(html), `${name} must not render raw script or image tags`);
  }
});
