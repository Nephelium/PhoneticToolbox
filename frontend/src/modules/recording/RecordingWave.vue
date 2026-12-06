<script setup lang="ts">
import {tr} from '../../i18n/index.ts';
import {computed,ref,watch,nextTick,onMounted,onBeforeUnmount} from 'vue';
import type {Preview,Role} from './types.ts';
import {channelName} from './state.ts';
const props=defineProps<{preview:Preview|null;selection:[number,number];roles:Role[];spectrum:boolean;disabled:boolean;scale:number;channel?:number;allChannels?:boolean;browser?:boolean;capturing?:boolean}>();
const emit=defineEmits<{selection:[value:[number,number]];focus:[value:boolean];zoom:[ratio:number,delta:number]}>();
const host=ref<HTMLElement>(),canvas=ref<HTMLCanvasElement>();let anchor:number|null=null,observer:ResizeObserver|undefined,drawFrame=0;
const wave=computed(()=>props.allChannels?props.preview?.wave??[]:(props.preview?.wave??[]).slice(props.browser?(props.channel??0):0,props.browser?(props.channel??0)+1:1)),start=computed(()=>props.preview?.start_frame??0),length=computed(()=>props.preview?.window_frames??0),rate=computed(()=>props.preview?.sample_rate??48000);
function waveGain(bins:number[][]){let peak=0;for(const pair of bins)peak=Math.max(peak,Math.abs(pair[0]),Math.abs(pair[1]));const gain=(peak>1e-4?1/peak:1)*props.scale;return {gain,limit:1/gain};}
function formatAmp(value:number){return value>=0.1?value.toFixed(3):value.toFixed(4);}
function formatDbfs(value:number){return `${(20*Math.log10(Math.max(value,1e-6))).toFixed(1)} dBFS`;}
function points(bins:number[][]){if(!bins.length)return '';const {gain}=waveGain(bins);return bins.flatMap((pair,i)=>{const x=bins.length===1?500:i/(bins.length-1)*1000;return [`${x},${50-Math.max(-1,Math.min(1,pair[0]*gain))*43}`,`${x},${50-Math.max(-1,Math.min(1,pair[1]*gain))*43}`];}).join(' ');}
const waveLimits=computed(()=>wave.value.map(bins=>waveGain(bins).limit));
const wavePaths=computed(()=>wave.value.map(points));
function frame(event:PointerEvent){const box=host.value!.querySelector('.m16-wave-lanes')!.getBoundingClientRect();return Math.round(start.value+Math.max(0,Math.min(1,(event.clientX-box.left)/box.width))*length.value);}
function down(event:PointerEvent){if(props.disabled||!length.value||event.button!==0)return;host.value?.focus();anchor=frame(event);(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);emit('selection',[anchor,anchor]);}
function move(event:PointerEvent){if(anchor===null)return;const at=frame(event);emit('selection',[Math.min(anchor,at),Math.max(anchor,at)]);}
function up(){anchor=null;}
function wheel(event:WheelEvent){if(!event.ctrlKey||props.disabled||!length.value||!event.deltaY)return;event.preventDefault();event.stopPropagation();const box=host.value!.querySelector('.m16-wave-lanes')!.getBoundingClientRect();emit('zoom',Math.max(0,Math.min(1,(event.clientX-box.left)/box.width)),event.deltaY);}
const selectionStyle=computed(()=>{const a=Math.max(0,Math.min(length.value,props.selection[0]-start.value)),b=Math.max(a,Math.min(length.value,props.selection[1]-start.value));return {left:`${a/Math.max(1,length.value)*100}%`,width:`${(b-a)/Math.max(1,length.value)*100}%`};});
const maxFrequency=computed(()=>Math.min(5000,rate.value/2));
const spectrumStart=computed(()=>props.preview?.spectrum_start_frame??start.value),spectrumLength=computed(()=>props.preview?.spectrum_window_frames??length.value);
function draw(){
 const el=canvas.value;if(!el)return;
 const rect=el.getBoundingClientRect();if(rect.width<=0||rect.height<=0)return;
 const ratio=window.devicePixelRatio||1,width=Math.max(1,Math.round(rect.width*ratio)),height=Math.max(1,Math.round(rect.height*ratio));
 if(el.width!==width)el.width=width;if(el.height!==height)el.height=height;
 const ctx=el.getContext('2d');if(!ctx)return;ctx.clearRect(0,0,width,height);
 const spec=props.preview?.spectrum;if(!spec?.rows.length)return;
 const count=spec.frequencies.filter(f=>f<=maxFrequency.value).length;if(!count)return;
 const image=ctx.createImageData(spec.rows.length,count);
 for(let x=0;x<spec.rows.length;x++)for(let y=0;y<count;y++){
  const value=spec.pixels?.[x]?.[y]??255,at=((count-y-1)*spec.rows.length+x)*4;
  image.data[at]=image.data[at+1]=image.data[at+2]=value;image.data[at+3]=255;
 }
 const buffer=document.createElement('canvas');buffer.width=image.width;buffer.height=image.height;buffer.getContext('2d')!.putImageData(image,0,0);ctx.imageSmoothingEnabled=false;
 const first=spec.times[0]??0,last=spec.times.at(-1)??first,step=spec.times.length>1?(last-first)/(spec.times.length-1):256/rate.value;
 const left=Math.max(0,spec.time_edges?.[0]??first-step/2)*rate.value/Math.max(1,spectrumLength.value),right=Math.min(spectrumLength.value/rate.value,spec.time_edges?.at(-1)??last+step/2)*rate.value/Math.max(1,spectrumLength.value);
 // Frequency cells are positioned by actual FFT bin spacing, then cropped to 5 kHz.
 const df=spec.frequency_step??(spec.frequencies[1]-spec.frequencies[0]||rate.value/1024),top=(1-(spec.frequencies[count-1]+df/2)/maxFrequency.value)*height;
 ctx.drawImage(buffer,width*left,top,width*Math.max(0,right-left),count*df/maxFrequency.value*height);
}
watch(()=>[props.preview,props.spectrum],()=>nextTick(draw),{deep:false});onMounted(()=>{observer=new ResizeObserver(entries=>{if(entries[0].contentRect.width<=0||entries[0].contentRect.height<=0)return;cancelAnimationFrame(drawFrame);drawFrame=requestAnimationFrame(draw);});if(host.value)observer.observe(host.value);draw();});onBeforeUnmount(()=>{observer?.disconnect();cancelAnimationFrame(drawFrame);});
</script>
<template>
 <div ref="host" class="m16-wave" :class="{'has-spectrum':spectrum}" tabindex="0" role="group" :aria-label="tr('modules.recording.text.be4db6d30594')" @focus="emit('focus',true)" @blur="emit('focus',false)" @wheel="wheel">
  <div class="m16-wave-lanes" data-background-surface :title="tr('modules.recording.text.d45085b182c7')" @pointerdown="down" @pointermove="move" @pointerup="up" @pointercancel="up">
   <div v-if="!wave.length" class="empty-wave">{{capturing?tr('modules.recording.waitingSamples'):tr('modules.recording.text.24c1b7548980')}}<br v-if="!capturing"><small v-if="!capturing">{{browser?tr('modules.recording.text.5124a32feefd'):tr('modules.recording.text.299123831e2b')}}</small></div>
   <div v-for="(bins,index) in wave" :key="index" class="wave-lane">
    <span class="lane-label">{{channelName(browser&&!allChannels?(channel??0):index,roles)}}</span>
    <span class="wave-axis-top">+{{formatAmp(waveLimits[index])}} ({{formatDbfs(waveLimits[index])}})</span>
    <span class="wave-axis-bottom">-{{formatAmp(waveLimits[index])}}</span>
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true"><line x1="0" x2="1000" y1="50" y2="50" class="zero"/><polyline :points="wavePaths[index]" class="wave-line"/></svg>
   </div>
   <div v-if="selection[1]>selection[0]&&wave.length" class="selection" :style="selectionStyle"/>
  </div>
  <div v-if="spectrum&&preview?.spectrum_start_frame!==undefined" class="m16-time-axis"><span>{{(start/rate).toFixed(3)}} s</span><span>{{tr('modules.recording.text.0a40ad0e8d8f')}}</span><span>{{((start+length)/rate).toFixed(3)}} s</span></div>
  <div v-if="spectrum" class="m16-spectrum" @pointerdown="down" @pointermove="move" @pointerup="up" @pointercancel="up">
   <canvas ref="canvas" :aria-label="tr('modules.recording.text.060e7651af70')"/>
   <span class="spectrum-label" :title="tr('modules.recording.text.93b1d2d1c753')">{{channelName(channel??0,roles)}} {{tr('modules.recording.text.210fe58bf99a')}}</span>
   <span class="frequency-top">{{maxFrequency}} Hz</span><span class="frequency-bottom">0 Hz</span>
   <div v-if="selection[1]>selection[0]&&wave.length" class="selection" :style="selectionStyle"/>
   <small v-if="preview?.spectrum?.time_sampled" class="spectrum-hint">{{tr('modules.recording.text.6a035d8fb1dc')}}</small>
  </div>
  <div class="m16-time-axis"><template v-if="spectrum&&preview?.spectrum_start_frame!==undefined"><span>{{(spectrumStart/rate).toFixed(3)}} s</span><span>{{tr('modules.recording.text.058361432b0d')}}</span><span>{{((spectrumStart+spectrumLength)/rate).toFixed(3)}} s</span></template><template v-else><span>{{(start/rate).toFixed(3)}} s</span><span>{{((start+length/2)/rate).toFixed(3)}} s</span><span>{{((start+length)/rate).toFixed(3)}} s</span></template></div>
 </div>
</template>
<style scoped>
.m16-wave{height:100%;min-height:280px;display:flex;flex-direction:column;outline:none;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--panel)}.m16-wave:focus{box-shadow:0 0 0 2px var(--accent)}.m16-wave-lanes{flex:1;min-height:140px;position:relative;display:flex;flex-direction:column;touch-action:none;overflow:hidden}.wave-lane{position:relative;min-height:0;flex:1 1 0;border-bottom:1px solid var(--border)}.wave-lane svg{width:100%;height:100%;position:absolute;inset:0}.lane-label{position:absolute;left:8px;top:6px;font-size:0.857143rem;max-height:100%;overflow:hidden;z-index:1;background:var(--panel);padding:2px 5px;color:var(--muted)}.wave-axis-top,.wave-axis-bottom{position:absolute;right:6px;z-index:1;padding:1px 4px;background:var(--panel);color:var(--muted);font-size:0.785714rem;font-variant-numeric:tabular-nums;pointer-events:none}.wave-axis-top{top:3px}.wave-axis-bottom{bottom:3px}.zero{stroke:var(--border);stroke-width:.5}.wave-line{fill:none;stroke:var(--waveform-color,var(--wave));stroke-width:.7;vector-effect:non-scaling-stroke}.selection{position:absolute;inset-block:0;background:var(--selection);border-inline:1px solid var(--accent);pointer-events:none}.empty-wave{margin:auto;text-align:center;color:var(--muted);line-height:2}.m16-spectrum{position:relative;height:38%;min-height:100px;background:var(--panel);touch-action:none;overflow:hidden}.m16-spectrum canvas{width:100%;height:100%;display:block}.m16-spectrum span,.m16-spectrum small{position:absolute;padding:2px 4px;background:var(--panel);color:var(--muted);font-size:0.785714rem;pointer-events:none}.spectrum-label{left:8px;top:6px;pointer-events:auto!important}.frequency-top{right:6px;top:6px}.frequency-bottom{right:6px;bottom:4px}.spectrum-hint{left:8px;bottom:4px}.m16-time-axis{display:flex;justify-content:space-between;padding:5px 0;color:var(--muted);font:0.857143rem var(--font-figure,var(--font));background:var(--app)}
</style>
