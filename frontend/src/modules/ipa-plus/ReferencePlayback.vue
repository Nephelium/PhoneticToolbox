<script setup lang="ts">
import {computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch} from 'vue';
import {tr} from '../../i18n/index.ts';
import {useMediaAudition} from '../../state/media-audition.ts';
import type {SymbolEntry} from './types.ts';
import ReferenceFigures from './ReferenceFigures.vue';
import {referenceIndex,referenceAsset,type ReferenceIndex,type ReferenceVisual} from './reference-media.ts';
const props=defineProps<{entry:SymbolEntry;request:number}>();
const index=shallowRef<ReferenceIndex>(), visual=shallowRef<ReferenceVisual>();
const choices=computed(()=>index.value?.symbols[props.entry.id]??[]);
const choice=ref(0), record=computed(()=>index.value?.records[choices.value[choice.value]]);
const audio=ref<HTMLAudioElement>(), time=ref(0), status=ref(''), figureError=ref(false);
const gainMessage=useMediaAudition(audio);
let closed=false, animation=0;
function stopClock(){cancelAnimationFrame(animation);}
function playLoaded(){
  const element=audio.value;
  void element?.play().catch((error:DOMException)=>{
    if(!closed&&audio.value===element&&error.name!=='AbortError')status.value=error.name==='NotAllowedError'?'playManually':'audioError';
  });
}
function seek(seconds:number){if(audio.value){audio.value.currentTime=seconds;tick();}}
function tick(){if(audio.value)time.value=audio.value.currentTime;}
function runClock(){stopClock();tick();if(audio.value&&!audio.value.paused)animation=requestAnimationFrame(runClock);}
watch(record,async(item,_,onCleanup)=>{
  const abort=new AbortController();onCleanup(()=>abort.abort());
  stopClock();visual.value=undefined;time.value=0;figureError.value=false;status.value='';
  if(!item)return;
  await nextTick();if(abort.signal.aborted)return;
  try{
    const response=await fetch(referenceAsset(item.visual),{signal:abort.signal});
    if(!response.ok)throw new Error(String(response.status));
    const data=await response.json();if(!abort.signal.aborted)visual.value=data;
  }catch{if(!abort.signal.aborted)figureError.value=true;}
});
onMounted(async()=>{try{const result=await referenceIndex();if(!closed)index.value=result;}catch{if(!closed)status.value='noLibrary';}});
onBeforeUnmount(()=>{closed=true;stopClock();audio.value?.pause();});
</script>
<template>
 <div class="reference-playback" :data-symbol-playback="entry.id">
  <template v-if="record&&index">
   <label v-if="choices.length>1">{{tr('modules.ipa-plus.media.example')}}
    <select v-model.number="choice"><option v-for="(id,i) in choices" :key="id" :value="i">{{index.records[id].title}} · {{index.records[id].id}}</option></select>
   </label>
   <p v-else>{{record.title}}</p>
   <small>VoxFigura · {{tr('modules.ipa-plus.media.recording')}} · {{record.sampleRate}} Hz</small>
   <audio :key="record.audio" ref="audio" :src="referenceAsset(record.audio)" controls preload="auto"
     @loadedmetadata="playLoaded" @playing="status='';runClock()" @pause="stopClock();tick()" @ended="stopClock();tick()" @timeupdate="tick" @seeked="tick" @error="status='audioError'"/>
   <ReferenceFigures v-if="visual" :key="record.visual" :visual="visual" :renderer="index.renderer" :time="time" @seek="seek"/>
   <p v-if="figureError" role="status">{{tr('modules.ipa-plus.media.visualError')}}</p>
  </template>
  <p v-else-if="index" role="status">{{tr('modules.ipa-plus.media.noExample')}}</p>
  <p v-else-if="!status" role="status">{{tr('modules.ipa-plus.media.loading')}}</p>
  <p v-if="status" role="status">{{tr('modules.ipa-plus.media.'+status)}}</p>
  <p v-if="gainMessage" role="status">{{gainMessage}}</p>
 </div>
</template>
<style scoped>
.reference-playback{display:grid;gap:10px}.reference-playback p{margin:0}.reference-playback audio{width:100%}.reference-playback label{display:flex;gap:8px;align-items:center}.reference-playback select{min-width:0;max-width:100%}.reference-playback small{color:var(--muted)}
</style>
