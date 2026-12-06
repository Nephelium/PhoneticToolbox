<script setup lang="ts">
import {computed,ref,shallowRef,watch,watchEffect} from 'vue';
import {tr} from '../../i18n/index.ts';
import {referenceAsset,type ReferenceVisual,type TractRenderer} from './reference-media.ts';
const props=defineProps<{visual:ReferenceVisual;time:number;renderer?:string}>();
const emit=defineEmits<{seek:[seconds:number]}>();
const fullScale=computed(()=>Math.max(.03125,1.08*Math.max(...props.visual.wave.map(([lo,hi])=>Math.max(-lo,hi)))));
const wave=computed(()=>{
  const samples=props.visual.wave;
  const point=(i:number,y:number)=> (i*1000/Math.max(1,samples.length-1)).toFixed(2)+','+(49-48*y/fullScale.value).toFixed(2);
  return [...samples.map((p,i)=>point(i,p[1])),...samples.map((p,i)=>point(i,p[0])).reverse()].join(' ');
});
const progress=computed(()=>100*Math.min(1,Math.max(0,props.time/props.visual.duration)));
function seek(event:PointerEvent){
  const rect=(event.currentTarget as HTMLElement).getBoundingClientRect();
  emit('seek',Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width))*props.visual.duration);
}
const tractSvg=ref<SVGSVGElement>();
const painter=shallowRef<TractRenderer>();
const rendererFailed=ref(false);
watch(()=>props.renderer,async(name,_,onCleanup)=>{
  let current=true;
  onCleanup(()=>{current=false;});
  painter.value=undefined;
  rendererFailed.value=false;
  if(!name || !props.visual.tract)return;
  try {
    const module=await import(/* @vite-ignore */ referenceAsset(name)) as TractRenderer;
    if(current)painter.value=module;
  } catch {if(current)rendererFailed.value=true;}
},{immediate:true});
// Render at the trajectory's native frame rate, including paused seeks.
const frameTime=computed(()=>{
  const fps=props.visual.tract?.fps || 25;
  return Math.floor(props.time*fps)/fps;
});
watchEffect(()=>{
  const svg=tractSvg.value, animation=props.visual.tract, renderer=painter.value;
  if(svg && animation && renderer){
    const frame=renderer.interpM27AnimState(animation,frameTime.value);
    renderer.renderM27TractSvg(svg,animation,frame,{
      showHead:true,showGhost:false,showLabels:false,theme:{anatomyBg:'var(--panel)'},
    });
  }
},{flush:'post'});
</script>
<template>
 <div class="reference-figures">
  <div class="timeline">
   <figure><figcaption>{{tr('modules.ipa-plus.media.wave')}} <small>±{{fullScale.toFixed(3)}} FS</small></figcaption>
    <div class="plot" @pointerdown="seek"><svg viewBox="0 0 1000 98" preserveAspectRatio="none" aria-hidden="true"><path d="M0 49H1000" class="guide"/><polygon :points="wave"/></svg><i :style="{left:progress+'%'}"/></div></figure>
   <figure><figcaption>{{tr('modules.ipa-plus.media.spectrogram')}} <small>0–{{(visual.maximumHz/1000).toFixed(1)}} kHz · −90…0 dBFS</small></figcaption>
    <div class="plot gram" @pointerdown="seek"><div class="heat" :style="{maskImage:'url('+referenceAsset(visual.spectrogram)+')'}"></div><div class="freq-axis" aria-hidden="true"><span>{{(visual.maximumHz/1000).toFixed(1)}} kHz</span><span>{{(visual.maximumHz/2000).toFixed(1)}}</span><span>0</span></div><i :style="{left:progress+'%'}"/></div>
    <div class="time-axis"><span>0 s</span><span>{{(visual.duration/2).toFixed(2)}} s</span><span>{{visual.duration.toFixed(2)}} s</span></div></figure>
   <div v-if="visual.phones.length" class="phones" :aria-label="tr('modules.ipa-plus.media.phones')"><button v-for="(p,i) in visual.phones" :key="i" type="button" class="m17-ipa" :aria-current="time>=p.start_s&&time<p.end_s?'time':undefined" :title="p.start_s.toFixed(2)+'–'+p.end_s.toFixed(2)+' s'" @click="emit('seek',p.start_s)">{{p.label}}</button></div>
  </div>
  <figure class="tract"><figcaption>{{tr('modules.ipa-plus.media.tract')}}</figcaption>
   <svg v-if="visual.tract && renderer && !rendererFailed" ref="tractSvg" role="img" :aria-label="tr('modules.ipa-plus.media.tract')"/>
   <p v-else>{{tr(rendererFailed?'modules.ipa-plus.media.visualError':'modules.ipa-plus.media.noTrack')}}</p></figure>
 </div>
</template>
<style scoped>
.reference-figures{display:grid;grid-template-columns:minmax(0,1.75fr) minmax(210px,1fr);gap:18px;container-type:inline-size}.timeline{display:grid;align-content:start;gap:12px}.reference-figures figure{margin:0;min-width:0}.reference-figures figcaption{font-weight:600;color:var(--text);margin-bottom:5px}.reference-figures small,.time-axis{font-weight:400;font-variant-numeric:tabular-nums;color:var(--muted);font-size:.85rem}.time-axis{display:flex;justify-content:space-between;margin-top:4px}.plot,.tract svg{position:relative;background:var(--panel);border:1px solid var(--border);border-radius:4px;overflow:hidden}.plot{cursor:crosshair;height:66px}.plot svg,.heat{display:block;width:100%;height:100%}.plot i{position:absolute;top:0;bottom:0;width:2px;background:var(--accent);pointer-events:none}.gram{height:150px}.freq-axis{position:absolute;inset:2px auto 2px 2px;display:flex;flex-direction:column;align-items:flex-start;justify-content:space-between;font-size:.72rem;color:var(--muted);pointer-events:none}.freq-axis span{background:var(--panel);padding:0 2px}.heat{background:var(--text);mask-size:100% 100%;mask-repeat:no-repeat}.guide{stroke:var(--border);vector-effect:non-scaling-stroke}polygon{fill:var(--teal)}.tract svg{display:block;width:100%;height:240px}.phones{display:flex;gap:4px;flex-wrap:wrap}.phones button{min-width:28px}.phones button[aria-current]{background:var(--selected);border-color:var(--accent)}
@media(max-width:720px){.reference-figures{grid-template-columns:1fr}.tract svg{height:145px}}
</style>
