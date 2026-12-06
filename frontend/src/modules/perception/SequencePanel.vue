<script setup lang="ts">
import {computed} from 'vue';
import {tr} from '../../i18n/index.ts';
import {
 copy,effectivePlayCount,effectiveRepeatCount,effectiveRepeatPlayGapMs,keys,LIMITS,refFor,roles,uid,
 type Asset,type Project,type RepeatLayout,type Role,type Trial,
} from './model.ts';

const props=defineProps<{project:Project;seed:number;busy:boolean}>();
const emit=defineEmits<{
 'update:seed':[value:number];
 generate:[];
 shuffle:[rangesOnly:boolean];
}>();

let dragIndex=-1;

const xAssets=computed(()=>props.project.assets.filter(a=>a.group==='X'));
const defaultRepeat=computed(()=>props.project.config.defaultRepeatCount??1);
const repeatLayout=computed<RepeatLayout>(()=>(props.project.config.repeatLayout??'rounds'));
const avoidAdjacent=computed(()=>props.project.config.avoidAdjacentRepeat??true);
const defaultPlay=computed(()=>props.project.config.defaultPlayCount??1);
const repeatGapMs=computed(()=>effectiveRepeatPlayGapMs(props.project));
const plannedTotalTrials=computed(()=>xAssets.value.reduce((sum,a)=>sum+effectiveRepeatCount(props.project,a),0));

function parsePositiveInt(raw:string,min:number,max:number):number|undefined{
 const trimmed=raw.trim();
 if(!trimmed)return undefined;
 const n=Number(trimmed);
 if(!Number.isInteger(n)||n<min||n>max)return undefined;
 return n;
}

function setDefaultRepeat(e:Event){
 const n=parsePositiveInt((e.target as HTMLInputElement).value,1,LIMITS.maxRepeatCount);
 props.project.config.defaultRepeatCount=n??1;
}

function applyRepeatToAll(){
 for(const a of xAssets.value)delete a.repeatCount;
}

function setAssetRepeat(a:Asset,e:Event){
 const raw=(e.target as HTMLInputElement).value.trim();
 if(!raw){delete a.repeatCount;return;}
 const n=Number(raw);
 if(Number.isInteger(n)&&n>=1&&n<=LIMITS.maxRepeatCount)a.repeatCount=n;
}

function setRepeatLayout(e:Event){
 props.project.config.repeatLayout=(e.target as HTMLSelectElement).value as RepeatLayout;
}

function setAvoidAdjacent(e:Event){
 props.project.config.avoidAdjacentRepeat=(e.target as HTMLInputElement).checked;
}

function setDefaultPlay(e:Event){
 const n=parsePositiveInt((e.target as HTMLInputElement).value,1,LIMITS.maxPlayCount);
 props.project.config.defaultPlayCount=n??1;
}

function setRepeatGap(e:Event){
 const raw=(e.target as HTMLInputElement).value.trim();
 const n=raw===''?0:Number(raw);
 if(Number.isFinite(n)&&n>=0&&n<=3600000)props.project.config.repeatPlayGapMs=n;
}

function resetAllTrialPlayCounts(){
 for(const t of props.project.trials)delete t.playCount;
}

function setTrialPlayCount(t:Trial,e:Event){
 const raw=(e.target as HTMLInputElement).value.trim();
 if(!raw){delete t.playCount;return;}
 const n=Number(raw);
 if(Number.isInteger(n)&&n>=1&&n<=LIMITS.maxPlayCount)t.playCount=n;
}

function move(i:number,delta:number){
 const j=i+delta;
 if(j<0||j>=props.project.trials.length)return;
 const [t]=props.project.trials.splice(i,1);
 props.project.trials.splice(j,0,t);
}

function drop(i:number){
 if(dragIndex<0)return;
 const [t]=props.project.trials.splice(dragIndex,1);
 props.project.trials.splice(i,0,t);
 dragIndex=-1;
}

function sort(reverse=false){
 props.project.trials.sort((a,b)=>(a.stimuli.X?.name??'').localeCompare(b.stimuli.X?.name??'')*(reverse?-1:1));
}

function bind(index:number,r:Role,e:Event){
 const id=(e.target as HTMLSelectElement).value;
 const a=props.project.assets.find(item=>item.id===id);
 props.project.trials[index].stimuli[r]=a?refFor(a):{id:null,name:props.project.trials[index].stimuli[r]?.name??'',hash:null};
}
</script>
<template>
 <div class="seq-panel">
  <section class="seq-card">
   <strong>{{tr('modules.perception.repeat.sectionTitle')}}</strong>
   <div class="seq-row">
    <label>{{tr('modules.perception.repeat.defaultCount')}}
     <input :value="defaultRepeat" type="number" min="1" :max="LIMITS.maxRepeatCount" :disabled="busy" :aria-label="tr('modules.perception.repeat.defaultCount')" @change="setDefaultRepeat"/>
    </label>
    <button type="button" :disabled="busy||!xAssets.length" @click="applyRepeatToAll">{{tr('modules.perception.repeat.applyAll')}}</button>
    <label>{{tr('modules.perception.repeat.layout')}}
     <select :value="repeatLayout" :disabled="busy" :aria-label="tr('modules.perception.repeat.layout')" @change="setRepeatLayout">
      <option value="rounds">{{tr('modules.perception.repeat.layoutRounds')}}</option>
      <option value="consecutive">{{tr('modules.perception.repeat.layoutConsecutive')}}</option>
      <option value="random">{{tr('modules.perception.repeat.layoutRandom')}}</option>
     </select>
    </label>
    <label class="seq-check">
     <input :checked="avoidAdjacent" type="checkbox" :disabled="busy" @change="setAvoidAdjacent"/>
     {{tr('modules.perception.repeat.avoidAdjacent')}}
    </label>
   </div>
   <p class="muted">{{tr('modules.perception.repeat.hint')}}</p>
   <details v-if="xAssets.length" class="seq-details">
    <summary>{{tr('modules.perception.repeat.perItemSummary',{items:xAssets.length,trials:plannedTotalTrials})}}</summary>
    <div class="seq-item-grid">
     <label v-for="a in xAssets" :key="a.id" class="seq-item-row">
      <span>{{a.name}}</span>
      <input :value="a.repeatCount??''" type="number" min="1" :max="LIMITS.maxRepeatCount" :placeholder="tr('modules.perception.repeat.inheritDefault',{v0:defaultRepeat})" :disabled="busy" :aria-label="tr('modules.perception.repeat.itemCountLabel',{v0:a.name})" @change="setAssetRepeat(a,$event)"/>
     </label>
    </div>
   </details>
  </section>

  <section class="seq-card">
   <strong>{{tr('modules.perception.playCount.sectionTitle')}}</strong>
   <div class="seq-row">
    <label>{{tr('modules.perception.playCount.defaultLabel')}}
     <input :value="defaultPlay" type="number" min="1" :max="LIMITS.maxPlayCount" :disabled="busy" :aria-label="tr('modules.perception.playCount.defaultLabel')" @change="setDefaultPlay"/>
    </label>
    <label>{{tr('modules.perception.playCount.gapLabel')}}
     <input :value="repeatGapMs" type="number" min="0" max="3600000" :disabled="busy" :aria-label="tr('modules.perception.playCount.gapLabel')" @change="setRepeatGap"/>
    </label>
    <button type="button" :disabled="busy||!project.trials.length" @click="resetAllTrialPlayCounts">{{tr('modules.perception.playCount.applyAll')}}</button>
   </div>
   <p class="muted">{{tr('modules.perception.playCount.hint')}}</p>
  </section>

  <div class="seq-row">
   <button class="primary" :disabled="busy" @click="emit('generate')">{{tr('modules.perception.text.31a41706bab4')}}</button>
   <button :disabled="busy" @click="sort()">{{tr('modules.perception.text.ce0e8a16f88d')}}</button>
   <button :disabled="busy" @click="sort(true)">{{tr('modules.perception.text.26c232ccf54e')}}</button>
   <label>{{tr('modules.perception.text.30eca98dc1ab')}}
    <input :value="seed" type="number" min="0" max="4294967295" :disabled="busy" :aria-label="tr('modules.perception.text.30eca98dc1ab')" @input="emit('update:seed',Number(($event.target as HTMLInputElement).value))"/>
   </label>
   <button :disabled="busy" @click="emit('shuffle',true)">{{tr('modules.perception.text.5ba6e39abf03')}}</button>
   <button :disabled="busy" @click="emit('shuffle',false)">{{tr('modules.perception.text.a521e6dc2a80')}}</button>
  </div>

  <div v-for="(r,i) in project.config.shuffleRanges" :key="i" class="seq-row">
   <label>{{tr('modules.perception.text.eb9758e23a47')}}<input v-model.number="r.start" type="number"/></label>
   <label>{{tr('modules.perception.text.785092747ce1')}}<input v-model.number="r.end" type="number"/></label>
   <button @click="project.config.shuffleRanges.splice(i,1)">{{tr('modules.perception.text.350687147815')}}</button>
  </div>
  <button @click="project.config.shuffleRanges.push({start:1,end:project.trials.length||1})">{{tr('modules.perception.text.3c7d1e3ebf28')}}</button>
  <p class="muted">{{tr('modules.perception.text.a9156d7e114a')}}</p>

  <div class="seq-table">
   <table>
    <thead>
     <tr>
      <th>{{tr('modules.perception.text.9249ca6c2aab')}}</th>
      <th v-for="r in roles(project.paradigm)" :key="r">{{r}} {{tr('modules.perception.text.7c457ce6fbea')}}</th>
      <th>{{tr('modules.perception.playCount.column')}}</th>
      <th>{{tr('modules.perception.text.b12ff5a259ca')}}</th>
      <th>{{tr('modules.perception.text.573c4209a9eb')}}</th>
      <th>{{tr('modules.perception.text.ed31fbb483ee')}}</th>
     </tr>
    </thead>
    <tbody>
     <tr v-for="(t,i) in project.trials" :key="t.id" draggable="true" @dragstart="dragIndex=i" @dragover.prevent @drop.prevent="drop(i)">
      <td>{{i+1}}</td>
      <td v-for="r in roles(project.paradigm)" :key="r">
       <select :aria-label="tr('modules.perception.text.3b7f73a22372')+(i+1)+' '+r" :value="t.stimuli[r]?.id??''" @change="bind(i,r,$event)">
        <option value="">{{tr('modules.perception.text.95ba36a79a6b')}} {{t.stimuli[r]?.name}}</option>
        <option v-for="a in project.assets" :key="a.id" :value="a.id">{{a.name}} · {{a.hash.slice(0,8)}} [{{a.group}}]</option>
       </select>
      </td>
      <td>
       <input class="seq-play-input" :value="t.playCount??''" type="number" min="1" :max="LIMITS.maxPlayCount" :placeholder="tr('modules.perception.repeat.inheritDefault',{v0:defaultPlay})" :aria-label="tr('modules.perception.playCount.trialAria',{v0:i+1})" @change="setTrialPlayCount(t,$event)"/>
      </td>
      <td><input v-model="t.instruction" :aria-label="tr('modules.perception.text.3b7f73a22372')+(i+1)+tr('modules.perception.text.61e3c50538d5')"/></td>
      <td>
       <select :value="t.correctKey??''" :aria-label="tr('modules.perception.text.3b7f73a22372')+(i+1)+tr('modules.perception.text.cde480ea1549')" @change="t.correctKey=($event.target as HTMLSelectElement).value">
        <option value="">{{tr('modules.perception.text.32b2119768c0')}}</option>
        <option v-if="t.correctKey&&!keys(project,i).some(k=>k.key.toLowerCase()===t.correctKey?.toLowerCase())" :value="t.correctKey">{{t.correctKey}}{{tr('modules.perception.text.a62b9491b5cf')}}</option>
        <option v-for="k in keys(project,i)" :key="k.key" :value="k.key.toLowerCase()">{{k.key===' '?tr('modules.perception.text.bfa4a6e0fe42'):k.key.toUpperCase()}} · {{k.label}}</option>
       </select>
      </td>
      <td class="seq-actions">
       <button :disabled="i===0" @click="move(i,-1)">↑</button>
       <button :disabled="i===project.trials.length-1" @click="move(i,1)">↓</button>
       <button @click="project.trials.splice(i,1)">{{tr('modules.perception.text.6135d4159e89')}}</button>
       <button @click="project.trials.splice(i+1,0,{...copy(t),id:uid()})">{{tr('modules.perception.text.63d90d977348')}}</button>
      </td>
     </tr>
    </tbody>
   </table>
  </div>
  <p v-if="!project.trials.length">{{tr('modules.perception.text.27631223ab20')}}</p>
 </div>
</template>
<style scoped>
.seq-panel {
 display: flex;
 flex-direction: column;
 gap: 8px;
}
.seq-card {
 border: 1px solid var(--border);
 border-radius: var(--radius);
 padding: 10px 12px;
 background: var(--panel);
 display: flex;
 flex-direction: column;
 gap: 6px;
}
.seq-row {
 display: flex;
 gap: var(--control-gap);
 flex-wrap: wrap;
 align-items: center;
 margin: 4px 0;
}
.seq-row label {
 display: inline-flex;
 align-items: center;
 gap: 6px;
}
.seq-row input[type=number] {
 width: 100px;
}
.seq-check {
 cursor: pointer;
}
.seq-details {
 border-top: 1px solid var(--border);
 padding-top: 6px;
}
.seq-details summary {
 cursor: pointer;
 font-weight: 500;
}
.seq-item-grid {
 display: grid;
 grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
 gap: 8px;
 margin-top: 8px;
 max-height: 220px;
 overflow: auto;
}
.seq-item-row {
 display: flex;
 align-items: center;
 justify-content: space-between;
 gap: 8px;
 padding: 4px 8px;
 border: 1px solid var(--border);
 border-radius: 5px;
}
.seq-item-row span {
 flex: 1;
 min-width: 0;
 overflow-wrap: anywhere;
 font-size: .9rem;
}
.seq-item-row input {
 width: 88px;
 flex-shrink: 0;
}
.seq-table {
 overflow: auto;
 margin: 8px 0;
}
.seq-table table {
 width: 100%;
 border-collapse: collapse;
}
.seq-table td,
.seq-table th {
 padding: 7px;
 text-align: left;
 border-bottom: 1px solid var(--border);
}
.seq-table select {
 max-width: 220px;
}
.seq-play-input {
 width: 92px;
}
.seq-actions {
 white-space: nowrap;
}
.muted {
 color: var(--muted);
 margin: 0;
}
</style>
