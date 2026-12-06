import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {parse,compileScript} from '@vue/compiler-sfc';
import ts from 'typescript';
import * as vue from 'vue';
import * as i18n from '../src/i18n/index.ts';
import {setLocale} from '../src/i18n/index.ts';
import {eggErrorMessage} from '../src/modules/egg-analysis/state.ts';
import {usageLabel} from '../src/platform/assistant-usage.ts';
import {usePaperAudio,type Figure} from '../src/modules/paper-reading/paper-audio.ts';

const noop=()=>{};
const deferred=<T=any>()=>{let resolve!:(value:T)=>void,reject!:(err:unknown)=>void;return {promise:new Promise<T>((res,rej)=>{resolve=res;reject=rej;}),resolve,reject};};

function readSrc(relative:string){
 return readFileSync(new URL('../'+relative,import.meta.url),'utf8');
}

function mountSfc(relative:string,props:Record<string,unknown>,overrides:Record<string,any>){
 const source=readSrc('src/'+relative);
 const compiled=compileScript(parse(source).descriptor,{id:relative,inlineTemplate:false});
 const js=ts.transpileModule(compiled.content,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText;
 const module={exports:{} as any},unmount:(()=>void)[]=[],scope=vue.effectScope();
 const require=(name:string)=>{
  if(name==='vue')return {...vue,onMounted:noop,onUnmounted:(fn:()=>void)=>unmount.push(fn),onBeforeUnmount:(fn:()=>void)=>unmount.push(fn)};
  if(Object.hasOwn(overrides,name))return overrides[name];
  if(name.endsWith('/i18n/index.ts'))return i18n;
  if(name.endsWith('.vue'))return {default:{}};
  return new Proxy({},{get:(_target,key)=>key==='__esModule'?true:noop});
 };
 new Function('require','module','exports',js)(require,module,module.exports);
 const model=scope.run(()=>module.exports.default.setup(props,{emit:noop,expose:noop}));
 return {model,close(){for(const fn of unmount)fn();scope.stop();}};
}

test('U1 + U4: Spec2WavPage focus hint covers predicting/busy without wrapper outline, and cleared CSS files contain zero non-allowlisted outlines',()=>{
 const spec2wav=readSrc('src/modules/spectrogram-to-audio/Spec2WavPage.vue');
 assert(!/\.prediction-control:focus-visible\s*\{[^}]*outline:\s*2px/i.test(spec2wav));
 assert(spec2wav.includes('id="m09-pred-hint"'));
 assert(spec2wav.includes("aria-describedby=\"predictionHint?'m09-pred-hint':undefined\""));
 assert(spec2wav.includes("predicting.value?tr('modules.spectrogram-to-audio.predicting_parameters'):busy.value?tr('modules.spectrogram-to-audio.processing_current_spectrum_or_result')"));

 const buttonsCss=readSrc('src/design/buttons.css');
 assert(buttonsCss.includes('.prediction-control:focus-visible>button:where(:not(.nav-item)):disabled'));

 const cleanedFiles=[
  'src/account/account-web.css',
  'src/components/BackgroundSettings.vue',
  'src/components/FeedbackThread.vue',
  'src/components/IconSettings.vue',
  'src/modules/annotation/IpaKeyboardChart.vue',
  'src/modules/geolinguistics/GeoMap.vue',
  'src/modules/paper-reading/AnnotationNoteDialog.vue',
  'src/modules/perception/PerceptionPage.vue',
  'src/modules/phonation-synthesis/F0Comparison.vue',
  'src/modules/phonology-induction/ResultPreview.vue',
  'src/modules/spectrogram-to-audio/Spec2WavPage.vue',
  'public/vocal-tract/v3.css',
 ];
 for(const file of cleanedFiles){
  const text=readSrc(file);
  const bad=[...text.matchAll(/\boutline(?:-width|-style)?\s*:\s*([^;}\n]+)/gi)]
   .map(m=>m[1].trim())
   .filter(v=>!/^(none|0)$/i.test(v));
  assert.deepEqual(bad,[],`${file} should not contain non-none outline declarations`);
 }

 const pdfReader=readSrc('src/modules/paper-reading/PdfReader.vue');
 assert(pdfReader.includes('.pdf-mark.is-selected{outline:2px solid var(--warning,#985e19);outline-offset:1px}'));
 assert(!/\.pdf-note-card\.is-selected\{[^}]*outline\s*:/i.test(pdfReader));
 assert(pdfReader.includes('class="pdf-highlight-hit"'));

 const recording=readSrc('src/modules/recording/RecordingPage.vue');
 assert(!recording.includes('m16-modal-backdrop'));
 assert(recording.includes('pointercancel'));
 assert(recording.includes('stopResize?.()'));
});

test('C7: usePaperAudio discards stale out-of-order edit responses and calls silence() on play catch',async()=>{
 const firstEdit=deferred<Figure>(),secondEdit=deferred<Figure>();
 let editCalls=0,paused=0;
 const prevAudio=(globalThis as any).Audio;
 (globalThis as any).Audio=class{
  pause(){paused++;}
  async play(){throw new Error('autoplay blocked');}
 };
 const row:Figure={uid:'fig-1',page:1,inner:[0,0,1,1],outer:[0,0,1,1],duration:1,low:0,high:4000,axis:'linear',evidence:'',wav:'old.wav',prediction:{win_length_ms:5,dynamic_range_db:60}};
 const scope=vue.effectScope();
 try{
  const audio=scope.run(()=>usePaperAudio(
   ()=>({id:'paper-1',language:'original'}),
   ()=>false,
   ()=>true,
   async<T>(op:string):Promise<T>=>{
    if(op==='editFigure'){
     editCalls++;
     return (editCalls===1?firstEdit.promise:secondEdit.promise) as Promise<T>;
    }
    if(op==='play')return 'blob:test' as T;
    return [] as T;
   },
  ))!;
  const p1=audio.edit(row);
  const p2=audio.edit(row);
  secondEdit.resolve({...row,prediction:{win_length_ms:12,dynamic_range_db:70}});
  await p2;
  assert.equal(row.prediction?.win_length_ms,12);
  firstEdit.resolve({...row,prediction:{win_length_ms:4,dynamic_range_db:45}});
  await p1;
  assert.equal(row.prediction?.win_length_ms,12,'stale first edit response must not overwrite newer edit');

  await audio.play(row);
  assert.equal(paused,1,'play catch must call silence() to pause and release active Audio element');
  assert.equal(audio.opened.value,true);
 }finally{
  scope.stop();
  (globalThis as any).Audio=prevAudio;
 }
});

test('U7: egg_pitch_failed and usageLabel localize cleanly across zh-CN, en, ja',async()=>{
 try{
  for(const [lang,eggMatch,usageMatch] of [
   ['zh-CN',/EGG 信号基频提取失败/,/输入 0/],
   ['en',/EGG fundamental frequency extraction failed/,/Input 0/],
   ['ja',/EGG 基本周波数の抽出に失敗/,/入力 0/],
  ] as const){
   await setLocale(lang);
   const msg=eggErrorMessage('egg_pitch_failed');
   const text=typeof msg==='string'?msg:i18n.messageText(msg);
   assert.match(text,eggMatch);
   assert.match(usageLabel({total:0,calls:0,reported:0}),usageMatch);
  }
 }finally{
  await setLocale('zh-CN');
 }
});
