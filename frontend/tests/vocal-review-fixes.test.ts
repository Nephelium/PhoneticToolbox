import test from 'node:test';
import assert from 'node:assert/strict';
import {builtinPose} from '../public/vocal-tract/presets.js';

// The fields of Engine.metadata() that describe how a source is completed.
const sourceRules={default_source_mode:'modal',source_value_modes:['transition','custom'],
 source_controls:['pressure_pa','opening_mm','posterior_gap_mm2','vibration','audition_gain_db'],
 legacy_source_modes:{voiced:'modal',voiceless:'voiceless-fricative',whisper:'h'}};

for(const [speaker,f0] of [['JD2',120],['W02',200]] as const){
 test(`${speaker} switching from a voiceless consonant to a vowel restores the complete builtin pose`,()=>{
  const metadata={speaker,default_f0:f0,presets:{a:[1,2],t:[3,4]},default_poses:{},...sourceRules,
   source_presets:{modal:{mode:'modal',vibration:1,pressure_pa:800},
    'voiceless-plosive':{mode:'voiceless-plosive',vibration:-1,pressure_pa:800}},
   consonants:{t:{params:[3,4],source:{mode:'voiceless-plosive'}}}};
  const before=structuredClone(metadata),stop=builtinPose(metadata,'t'),vowel=builtinPose(metadata,'a');
  assert.deepEqual(stop.source,metadata.source_presets['voiceless-plosive']);
  assert.deepEqual(vowel.source,metadata.source_presets.modal);assert.equal(vowel.f0,f0);
  assert.equal(vowel.manual_root,false);assert.deepEqual(vowel.lip_shape,[0,0,0,0]);
  vowel.params[0]=9;vowel.source.pressure_pa=400;assert.deepEqual(metadata,before);
 });
}

test('authored builtin geometry and source override defaults without sharing mutable arrays',()=>{
 const meta={default_f0:120,presets:{a:[1,2]},...sourceRules,source_presets:{modal:{mode:'modal',vibration:1}},
  default_poses:{a:{params:[5,6],lip_shape:[.1,0,0,0],source:{vibration:.7}}}};
 const p=builtinPose(meta,'a');assert.deepEqual(p.params,[5,6]);assert.equal(p.source.vibration,.7);
 p.lip_shape[0]=.4;assert.equal(meta.default_poses.a.lip_shape[0],.1);
});
