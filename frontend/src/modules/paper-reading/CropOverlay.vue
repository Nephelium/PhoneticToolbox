<script setup lang="ts">
import {computed,ref} from 'vue';
type Point=[number,number];
const props=defineProps<{corners?:number[][];inner?:number[];drawing?:boolean;disabled?:boolean}>();
const emit=defineEmits<{change:[number[][]];create:[number[]]}>();
const draft=ref<Point[]>(),origin=ref<Point>(),last=ref<Point>();
const points=computed(()=>draft.value??props.corners??(props.inner?[[props.inner[0],props.inner[1]],[props.inner[2],props.inner[1]],[props.inner[2],props.inner[3]],[props.inner[0],props.inner[3]]]:[]));
let start:Point=[0,0],base:number[][]=[],index=0,mode:'corner'|'edge'|'draw'='draw',pointer=-1;
function position(e:PointerEvent):Point{const b=(e.currentTarget as SVGSVGElement).getBoundingClientRect();return [Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)),Math.min(1,Math.max(0,(e.clientY-b.top)/b.height))];}
function down(e:PointerEvent){
 if(props.disabled||pointer!==-1||e.button!==0)return;
 const el=e.target as SVGElement;mode=props.drawing?'draw':el.dataset.corner!==undefined?'corner':'edge';
 index=Number(el.dataset.corner??el.dataset.edge??0);base=points.value.map(p=>[...p]);start=position(e);pointer=e.pointerId;
 (e.currentTarget as SVGSVGElement).setPointerCapture(pointer);if(mode==='draw'){origin.value=start;last.value=start;}e.preventDefault();e.stopPropagation();
}
function move(e:PointerEvent){
 if(e.pointerId!==pointer)return;const p=position(e);if(mode==='draw'){last.value=p;return;}
 const changed=base.map(v=>[...v] as Point);const ids=mode==='corner'?[index]:[index,(index+1)%4];
 const delta=[p[0]-start[0],p[1]-start[1]];
 if(mode==='edge'){
  const r=(e.currentTarget as SVGSVGElement).getBoundingClientRect(),a=base[index],b=base[(index+1)%4];
  const nx=-(b[1]-a[1])*r.height,ny=(b[0]-a[0])*r.width;
  const scale=(delta[0]*r.width*nx+delta[1]*r.height*ny)/(nx*nx+ny*ny);
  delta[0]=scale*nx/r.width;delta[1]=scale*ny/r.height;
 }
 for(let d=0;d<2;d++){const offset=Math.max(-Math.min(...ids.map(i=>base[i][d])),Math.min(1-Math.max(...ids.map(i=>base[i][d])),delta[d]));for(const i of ids)changed[i][d]+=offset;}
 if(changed.every((a,i)=>{const b=changed[(i+1)%4],c=changed[(i+2)%4];return (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])>0.000001;}))draft.value=changed;
}
function finish(e:PointerEvent){if(e.pointerId!==pointer)return;move(e);
 if(mode==='draw'&&origin.value&&last.value){const [a,b]=origin.value,[c,d]=last.value;if(Math.abs(a-c)>.003&&Math.abs(b-d)>.003)emit('create',[Math.min(a,c),Math.min(b,d),Math.max(a,c),Math.max(b,d)]);}
 else if(draft.value&&JSON.stringify(draft.value)!==JSON.stringify(base))emit('change',draft.value);
 cancel();
}
function cancel(){pointer=-1;draft.value=undefined;origin.value=undefined;last.value=undefined;}
</script>
<template><svg class="crop-overlay" :class="{drawing}" @pointerdown="down" @pointermove="move" @pointerup="finish" @pointercancel="cancel" @click.stop>
<rect v-if="origin&&last" :x="Math.min(origin[0],last[0])*100+'%'" :y="Math.min(origin[1],last[1])*100+'%'" :width="Math.abs(origin[0]-last[0])*100+'%'" :height="Math.abs(origin[1]-last[1])*100+'%'" fill="none" stroke="var(--teal,#008e97)"/>
<g v-for="(p,i) in points" :key="'edge'+i"><line v-for="hit in [false,true]" :key="String(hit)" :data-edge="i" :x1="p[0]*100+'%'" :y1="p[1]*100+'%'" :x2="points[(i+1)%4][0]*100+'%'" :y2="points[(i+1)%4][1]*100+'%'" :stroke="hit?'transparent':'var(--teal,#008e97)'" :stroke-width="hit?10:2" class="edge"/></g>
<circle v-for="(p,i) in points" :key="i" :data-corner="i" :cx="p[0]*100+'%'" :cy="p[1]*100+'%'" r="5" fill="var(--teal,#008e97)" stroke="var(--panel,#fff)" class="corner"/></svg></template>
<style scoped>.crop-overlay{position:absolute;inset:0;width:100%;height:100%;z-index:6;pointer-events:none;touch-action:none}.drawing{pointer-events:all;cursor:crosshair;z-index:8}.edge{pointer-events:stroke;cursor:move}.corner{pointer-events:all;cursor:crosshair}</style>
