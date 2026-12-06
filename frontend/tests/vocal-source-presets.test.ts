// M10-VTL-SOURCE-20261120: the source presets shown in the page are the glottal
// shapes of the speaker file. Expected values are read from JD2.speaker here.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {builtinPose,resolveSource,sourceKind,sourceAdjusted,shapeLabel} from '../public/vocal-tract/presets.js';

const read=(path:string)=>readFileSync(new URL(path,import.meta.url),'utf8');
const meta=JSON.parse(read('../public/vocal-tract/presentation-metadata.json'));

// Shapes of the selected glottis model, converted with the units the file states (cm, cm^2).
function speakerShapes(speaker:string){
 const xml=read(`../../resources/vocal_tract/native/${speaker}.speaker`);
 const model=/<glottis_model[^>]*selected="1"[^>]*>([\s\S]*?)<\/glottis_model>/.exec(xml)![1];
 const attribute=(tag:string,name:string)=>new RegExp(`\\b${name}="([^"]*)"`).exec(tag)![1];
 const controls=new Map<string,{abbr:string;unit:string}>();
 for(const [tag] of /<control_params>([\s\S]*?)<\/control_params>/.exec(model)![1].matchAll(/<param\b[^>]*>/g))
  controls.set(attribute(tag,'index'),{abbr:attribute(tag,'abbr'),unit:attribute(tag,'unit')});
 const unit=(abbr:string)=>[...controls.values()].find(c=>c.abbr===abbr)!.unit;
 assert.deepEqual([unit('x_bottom'),unit('x_top'),unit('chink_area')],['cm','cm','cm^2']);
 const shapes:Record<string,Record<string,number>>={};
 for(const [,name,body] of model.matchAll(/<shape name="([^"]+)">([\s\S]*?)<\/shape>/g)){
  const native:Record<string,number>={};
  for(const [tag] of body.matchAll(/<control_param\b[^>]*>/g))native[controls.get(attribute(tag,'index'))!.abbr]=+attribute(tag,'value');
  shapes[name]={opening_mm:10*native.x_bottom,opening_top_mm:10*native.x_top,posterior_gap_mm2:100*native.chink_area,
   vibration:native.rel_amp,phase_lag_rad:native.lag,pulse_shape:native.pulse_shape};
 }
 return shapes;
}

test('the bundled page metadata lists exactly the glottal shapes of JD2.speaker',()=>{
 const shapes=speakerShapes(meta.speaker);
 assert.deepEqual(Object.keys(meta.source_presets),Object.keys(shapes));
 assert.deepEqual(Object.keys(shapes),['stop','modal','h','voiced-fricative','voiced-plosive','voiceless-fricative','voiceless-plosive','pressed','breathy']);
 for(const [name,expected] of Object.entries(shapes)){
  const preset=meta.source_presets[name];
  assert.equal(preset.mode,name);assert.equal(preset.pressure_pa,800);assert.equal(preset.audition_gain_db,0);
  for(const [key,value] of Object.entries(expected))assert.ok(Math.abs(preset[key]-value)<1e-12,`${name}.${key}`);
 }
 assert.equal(meta.default_source_mode,'modal');
});

test('no preset is called voiced, voiceless or whisper; those names only map old references',()=>{
 for(const old of ['voiced','voiceless','whisper'])assert.ok(!(old in meta.source_presets),old);
 assert.deepEqual(meta.legacy_source_modes,{voiced:'modal',voiceless:'voiceless-fricative',whisper:'h'});
 for(const shape of Object.values(meta.legacy_source_modes))assert.ok((shape as string) in meta.source_presets);
 for(const pose of Object.values(meta.consonants) as {source:{mode:string}}[])assert.ok(pose.source.mode in meta.source_presets);
});

test('the W02 speaker has fewer shapes and a different modal shape than JD2',()=>{
 const jd2=speakerShapes('JD2'),w02=speakerShapes('W02');
 assert.deepEqual(Object.keys(w02),['stop','modal','h','voiced-fricative','voiced-plosive','voiceless-fricative','voiceless-plosive']);
 assert.notEqual(w02.modal.opening_mm,jd2.modal.opening_mm);
});

test('a source is completed from the named shape and old names load as the mapped shape',()=>{
 const presets=meta.source_presets,before=structuredClone(meta);
 assert.deepEqual(resolveSource(meta),presets.modal);
 assert.deepEqual(resolveSource(meta,{}),presets.modal);
 assert.deepEqual(resolveSource(meta,{mode:'breathy'}),presets.breathy);
 for(const [old,shape] of Object.entries(meta.legacy_source_modes) as [string,string][]){
  assert.deepEqual(resolveSource(meta,{mode:old}),presets[shape]);
  assert.deepEqual(resolveSource(meta,{mode:old,pressure_pa:930}),{...presets[shape],pressure_pa:930});
 }
 assert.deepEqual(resolveSource(meta,{mode:'custom',vibration:.5}),{...presets.modal,mode:'custom',vibration:.5});
 // An authored opening without an upper edge moves both edges together.
 const narrowed=resolveSource(meta,{mode:'modal',opening_mm:.7});
 assert.equal(narrowed.opening_mm,.7);assert.ok(!('opening_top_mm' in narrowed));
 // A shape this speaker does not have falls back to the default shape instead of failing.
 assert.deepEqual(resolveSource(meta,{mode:'falsetto'}),presets.modal);
 const resolved=resolveSource(meta,{mode:'modal'});resolved.pressure_pa=1;
 assert.deepEqual(meta,before);
});

test('edited values stored by earlier versions are kept as written and marked as old values',()=>{
 const voiced={mode:'voiced',pressure_pa:800,opening_mm:.25,posterior_gap_mm2:3,vibration:1,audition_gain_db:0};
 const whisper={mode:'whisper',pressure_pa:800,opening_mm:.05,posterior_gap_mm2:4,vibration:0,audition_gain_db:24};
 for(const stored of [voiced,whisper]){
  assert.deepEqual(resolveSource(meta,stored),stored);
  assert.equal(sourceKind(meta,stored),'legacy');
  assert.equal(sourceAdjusted(meta,stored),false);
 }
 const metadata={...meta,presets:{a:[1,2]},default_poses:{a:{source:voiced}},starter_poses:{}};
 assert.deepEqual(builtinPose(metadata,'a').source,voiced);
});

test('the old default voiced values silently become the speaker modal shape (decision 2026-11-20)',()=>{
 const modal=speakerShapes(meta.speaker).modal;
 for(const [pressure,gain] of [[930,6],[800,0]]){
  const stored={mode:'voiced',pressure_pa:pressure,opening_mm:.2,posterior_gap_mm2:3,vibration:1,audition_gain_db:gain};
  const copy={...stored},resolved=resolveSource(meta,stored);
  assert.deepEqual(stored,copy);
  assert.equal(resolved.mode,'modal');
  assert.equal(resolved.pressure_pa,pressure);
  assert.equal(resolved.audition_gain_db,gain);
  for(const key of Object.keys(modal) as (keyof typeof modal)[])assert.ok(Math.abs(resolved[key]-modal[key])<1e-12,key);
  assert.equal(sourceKind(meta,resolved),'shape');
 }
 // A separately stored upper edge or any changed value means the numbers were edited.
 for(const edited of [{opening_top_mm:.4},{posterior_gap_mm2:3.000001},{vibration:.9}]){
  const stored={mode:'voiced',pressure_pa:800,opening_mm:.2,posterior_gap_mm2:3,vibration:1,audition_gain_db:0,...edited};
  assert.deepEqual(resolveSource(meta,stored),stored);
 }
 // The recognised values match the engine's, which are also read independently here.
 assert.deepEqual(meta.legacy_voiced_values,{opening_mm:.2,posterior_gap_mm2:3,vibration:1});
});

test('the mode shown for a source is a shape, a transition, old values or custom values',()=>{
 const presets=meta.source_presets;
 assert.equal(sourceKind(meta,undefined),'shape');
 for(const name of Object.keys(presets))assert.equal(sourceKind(meta,presets[name]),'shape');
 assert.equal(sourceKind(meta,{mode:'transition'}),'transition');
 assert.equal(sourceKind(meta,{mode:'custom'}),'custom');
 assert.equal(sourceKind(meta,{mode:'falsetto'}),'custom');
 for(const old of Object.keys(meta.legacy_source_modes))assert.equal(sourceKind(meta,{mode:old}),'legacy');
});

test('pressure and audition gain belong to the sound; any other change marks the shape as adjusted',()=>{
 const modal=meta.source_presets.modal;
 assert.equal(sourceAdjusted(meta,modal),false);
 assert.equal(sourceAdjusted(meta,{...modal,pressure_pa:640,audition_gain_db:12}),false);
 assert.equal(sourceAdjusted(meta,{...modal,opening_mm:modal.opening_mm+.01}),true);
 const {opening_top_mm:_,...oneEdge}=modal;assert.equal(sourceAdjusted(meta,oneEdge),true);
 assert.equal(sourceAdjusted(meta,{mode:'custom',vibration:1}),false);
});

test('every shape of the three speaker files has a label in each language',()=>{
 const names=new Set(['JD2','W02','M01'].flatMap(speaker=>Object.keys(speakerShapes(speaker))));
 for(const locale of ['zh-CN','en','ja']){
  const text=JSON.parse(read(`../src/i18n/locales/${locale}/vocal-tract-frame.json`));
  const key='modules.vocal-tract-frame.source.shape.';
  for(const name of names)assert.ok(typeof text[key+name]==='string'&&text[key+name].length>0,`${locale} ${name}`);
  for(const old of ['voiced','voiceless','whisper'])assert.ok(!(key+old in text),`${locale} ${old}`);
  assert.deepEqual(Object.keys(text).filter(k=>k.startsWith(key)).map(k=>k.slice(key.length)).sort(),[...names].sort());
 }
 // Without a translation the shape name of the speaker file is shown.
 assert.equal(String(shapeLabel('not-in-catalogue')),'not-in-catalogue');
});
