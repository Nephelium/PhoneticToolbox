<script setup lang="ts">
import {localized} from '../module-localization.ts';
import {tr} from '../../i18n/index.ts';
import {computed,ref} from 'vue';
import {catalog,entries,searchEntries,localizedSymbol} from './catalog.ts';
import {localizedChartSections} from './chart-localization.ts';
import SymbolButton from './SymbolButton.vue';
import type {ChartSection,ChartSystem,SymbolEntry} from './types.ts';
import type {HoverTarget} from './hover-position.ts';
const props=defineProps<{system:ChartSystem;query:string;selected?:string;playOnClick?:boolean}>();
const emit=defineEmits<{insert:[entry:SymbolEntry];inspect:[entry:SymbolEntry];hover:[value:HoverTarget|null]}>();
const sections=computed(()=>localizedChartSections(props.system,catalog.charts[props.system]));const results=computed(()=>searchEntries(props.system,props.query));
const entry=(id:string)=>localizedSymbol(entries.get(id)!);
function groupStarts(section:ChartSection):Set<number>{const starts=new Set<number>();let offset=0;for(let i=0;i<(section.columnGroups?.length??0);i++){if(i>0)starts.add(offset);offset+=section.columnGroups![i]!.span;}return starts;}
const partitions=localized(()=>({
 ipa:[{id:'base',label:tr('modules.ipa-plus.text.4867416191e5'),groups:[['extended'],['vowels','extras']]},{id:'marks',label:tr('modules.ipa-plus.text.182cb206ca6f'),groups:[['diacritics'],['tones'],['suprasegmentals']]}],
 extipa:[{id:'base',label:tr('modules.ipa-plus.text.8c1cf1117ff2'),groups:[['consonants']]},{id:'marks',label:tr('modules.ipa-plus.text.838f6dcc30ef'),groups:[['diacritics'],['voicing'],['articulatory']]},{id:'context',label:tr('modules.ipa-plus.text.735b0adfab9e'),groups:[['rhythm'],['uncertainty'],['other']]},{id:'combinations',label:tr('modules.ipa-plus.text.b537272da165'),groups:[['combinations'],['historical']]}],
 voqs:[{id:'base',label:'VoQS',groups:[['phonation'],['lingual'],['labial','velum','jaw'],['airstream','larynx','scope']]}],
}));
const views=localized(()=>({
 ipa:[{id:'all',label:tr('modules.ipa-plus.text.84941ac6e844'),groups:partitions.ipa.flatMap(view=>view.groups)},...partitions.ipa],
 extipa:[{id:'all',label:tr('modules.ipa-plus.text.84941ac6e844'),groups:partitions.extipa.flatMap(view=>view.groups)},...partitions.extipa],
 voqs:partitions.voqs,
}));
const activeView=ref<Record<ChartSystem,string>>({ipa:'all',extipa:'all',voqs:'base'});
const currentView=computed(()=>views[props.system].find(v=>v.id===activeView.value[props.system])!);
const groups=computed(()=>currentView.value.groups.map(ids=>ids.map(id=>sections.value.find(s=>s.id===id)!)));
</script>
<template>
 <nav v-if="system!=='voqs'&&!query.trim()" class="m17-section-tabs" :aria-label="system.toUpperCase()+tr('modules.ipa-plus.text.398d9548103c')"><button v-for="view in views[system]" :key="view.id" type="button" :data-chart-view="view.id" :aria-pressed="activeView[system]===view.id" :class="{primary:activeView[system]===view.id}" @click="activeView[system]=view.id">{{view.label}}</button><span>{{tr('modules.ipa-plus.text.6f2b94ad167f')}}</span></nav>
 <div v-if="query.trim()" class="m17-search-results"><p class="hint">{{tr('modules.ipa-plus.text.0ccc285138ce')}} {{results.length}} {{tr('modules.ipa-plus.text.413707e1f80d')}} {{system.toUpperCase()}} {{tr('modules.ipa-plus.text.c35f80840b4b')}}</p><div class="m17-search-grid"><SymbolButton :play-on-click="playOnClick" v-for="item in results" :key="item.id" :entry="item" :selected="selected===item.id" named @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/></div><p v-if="!results.length">{{tr('modules.ipa-plus.text.317648a583b6')}}</p></div>
 <div v-else class="m17-chart-grid" :class="['m17-chart-'+system,'m17-view-'+currentView.id]" :data-chart="system" :data-chart-view-active="currentView.id">
  <div v-for="(group,gi) in groups" :key="gi" class="m17-chart-column" :class="'m17-group-'+gi"><section v-for="section in group" :key="section.id" class="m17-chart-section" :class="'m17-section-'+section.id" :aria-label="section.title">
   <h3 :title="system!=='voqs'?section.subtitle:undefined">{{section.title}}</h3>
   <table v-if="section.kind==='matrix'" class="m17-matrix"><thead><tr v-if="section.columnGroups?.length" class="m17-col-groups"><th scope="col"></th><th v-for="(cg,cgi) in section.columnGroups" :key="cgi" :colspan="cg.span" scope="colgroup" class="m17-col-group" :class="{'m17-group-start':cgi>0}">{{cg.label}}</th></tr><tr><th scope="col"></th><th v-for="(column,ci) in section.columns" :key="ci" scope="col" :class="{'m17-group-start':groupStarts(section).has(ci)}">{{column}}</th></tr></thead><tbody><tr v-for="(row,ri) in section.rows" :key="ri"><th scope="row">{{row.label}}</th><td v-for="(cell,ci) in row.cells" :key="ci" :colspan="cell.span??1" :class="{'m17-impossible':cell.shaded,'m17-half-impossible':cell.rightHalfShaded,'m17-group-start':groupStarts(section).has(ci),'m17-cell-left':cell.align==='left','m17-cell-right':cell.align==='right','m17-cell-split':cell.split}" :aria-label="cell.shaded?tr('modules.ipa-plus.text.441123c4e5bf'):cell.rightHalfShaded?tr('modules.ipa-plus.text.89cbe6af9cf7'):undefined"><div v-if="cell.split" class="m17-split-wrap"><div class="m17-split-left"><SymbolButton :play-on-click="playOnClick" v-for="id in cell.ids" :key="id" :entry="entry(id)" :selected="selected===id" @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/></div><div class="m17-split-right" aria-hidden="true"></div></div><template v-else-if="cell.rows?.length"><div v-for="(subrow,sri) in cell.rows" :key="sri" class="m17-cell-row" :class="{'m17-cell-row-left':cell.align==='left','m17-cell-row-right':cell.align==='right'}"><template v-for="(slot,si) in subrow" :key="si"><SymbolButton v-if="slot" :play-on-click="playOnClick" :entry="entry(slot)" :selected="selected===slot" @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/><span v-else class="m17-cell-spacer" aria-hidden="true"></span></template></div></template><template v-else><SymbolButton :play-on-click="playOnClick" v-for="id in cell.ids" :key="id" :entry="entry(id)" :selected="selected===id" @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/></template></td></tr></tbody></table>
   <div v-else-if="section.kind==='vowels'" class="m17-vowels"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path d="M20 9 L83 9 L83 91 L42 91 Z M27 37 L83 37 M34 65 L83 65 M50 9 L66 91"/></svg><span class="m17-vowel-label m17-vowel-front">{{tr('modules.ipa-plus.text.6044e9f095e0')}}</span><span class="m17-vowel-label m17-vowel-central">{{tr('modules.ipa-plus.text.65a7341f8fe3')}}</span><span class="m17-vowel-label m17-vowel-back">{{tr('modules.ipa-plus.text.60be66d61586')}}</span><div v-for="(point,i) in section.points" :key="i" class="m17-vowel-point" :style="{left:point.x+'%',top:point.y+'%'}"><SymbolButton :play-on-click="playOnClick" v-for="id in point.ids" :key="id" :entry="entry(id)" :selected="selected===id" @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/></div></div>
   <div v-else-if="system!=='voqs'&&section.groups" class="m17-explained-groups" :class="{'m17-combination-groups':section.id==='combinations'}"><div v-for="(row,ri) in section.groups" :key="ri" class="m17-explained-row"><div class="m17-row-caption" :title="row.hint"><b>{{row.label}}</b></div><div class="m17-row-symbols"><SymbolButton :play-on-click="playOnClick" v-for="id in row.ids" :key="id" :entry="entry(id)" :selected="selected===id" @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/></div></div></div>
   <div v-else class="m17-symbol-flow"><SymbolButton :play-on-click="playOnClick" v-for="id in section.ids" :key="id" :entry="entry(id)" :named="system==='voqs'&&section.id!=='scope'" :selected="selected===id" @insert="emit('insert',$event)" @inspect="emit('inspect',$event)" @hover="emit('hover',$event)"/></div>
  </section></div>
 </div>
</template>
<style scoped>
.m17-chart-grid{display:grid;gap:5px;align-content:start;min-width:max(900px,calc(var(--m17-font-size,26px) * 40))}
.m17-chart-section{border:1px solid var(--border);border-radius:5px;min-width:0;overflow:visible;background:var(--panel)}
h3{font-size:0.857143rem;line-height:1.2;color:var(--muted);background:var(--app);padding:3px 6px;border-bottom:1px solid var(--border);font-weight:600}
.m17-matrix{width:100%;border-collapse:collapse;table-layout:fixed}.m17-matrix th{font-size:0.857143rem;font-weight:400;line-height:1.15;padding:1px;border:1px solid var(--border)}
.m17-matrix th:first-child{width:67px}.m17-matrix td{padding:0;text-align:center;border:1px solid var(--border);height:30px;white-space:nowrap}.m17-matrix .m17-impossible{background:var(--border)}
.m17-matrix .m17-half-impossible{background:linear-gradient(to right,transparent 50%,var(--border) 50%)}.m17-half-impossible :deep(.m17-symbol){margin-right:50%}
.m17-symbol-flow{display:flex;flex-wrap:wrap;align-items:center;align-content:start;padding:2px 3px;gap:0}
.m17-chart-column{display:flex;flex-direction:column;gap:4px;min-width:0}.m17-chart-ipa{grid-template-columns:2.4fr 1.1fr .9fr 1fr}
.m17-chart-ipa .m17-group-0{grid-column:1/-1;display:grid;grid-template-columns:3.6fr 1fr;gap:5px}
.m17-section-nonpulmonic .m17-matrix th:first-child{width:14px}.m17-section-nonpulmonic .m17-matrix th{font-size:0.714286rem}.m17-section-nonpulmonic .m17-matrix td{height:24px}
.m17-vowels{position:relative;height:calc(var(--m17-font-size,26px) * 7.5);min-width:calc(var(--m17-font-size,26px) * 10);margin:10px 1px 2px}.m17-vowels svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}.m17-vowels path{fill:none;stroke:var(--border);stroke-width:.7}.m17-vowel-point{position:absolute;display:flex;transform:translate(-50%,-50%);background:var(--panel);border-radius:3px}
.m17-vowel-point :deep(.m17-symbol){min-width:23px;padding:0 2px}.m17-vowel-label{position:absolute;top:-10px;font-size:0.857143rem;color:var(--muted)}.m17-vowel-front{left:18%}.m17-vowel-central{left:47%}.m17-vowel-back{left:81%}
.m17-chart-extipa{grid-template-columns:repeat(16,minmax(0,1fr))}.m17-chart-extipa .m17-group-0{grid-column:1/12}.m17-chart-extipa .m17-group-1{grid-column:12/-1}.m17-chart-extipa .m17-group-2{grid-column:1/10}.m17-chart-extipa .m17-group-3{grid-column:10/14}.m17-chart-extipa .m17-group-4{grid-column:14/-1}
.m17-chart-extipa .m17-matrix th:first-child{width:55px}.m17-chart-extipa .m17-matrix th{font-size:0.785714rem}.m17-chart-extipa .m17-matrix :deep(.m17-symbol){min-width:21px;padding:0 1px}.m17-chart-extipa .m17-matrix :deep(.m17-symbol>.m17-ipa){font-size:calc(var(--m17-font-size,26px) - 6px)}.m17-chart-extipa .m17-matrix td{height:30px}
.m17-chart-voqs{grid-template-columns:2.1fr 1.05fr 1.1fr 1.1fr}
.m17-chart-voqs .m17-section-phonation .m17-symbol-flow{display:grid;grid-template-columns:1fr 1fr}.m17-chart-voqs .m17-section-phonation :deep(.m17-symbol-name){font-size:0.785714rem}.m17-chart-voqs .m17-section-phonation :deep(.m17-named>.m17-ipa){min-width:34px}
.m17-section-scope :deep(.m17-named){width:auto}.m17-section-scope :deep(.m17-example){width:100%;flex-wrap:wrap}.m17-section-scope :deep(.m17-example>.m17-ipa){font-size:calc(var(--m17-font-size,26px) - 10px)}
.m17-section-scope :deep(.m17-example>.m17-ipa){white-space:normal;overflow-wrap:anywhere;line-height:1.2}.m17-section-scope :deep(.m17-symbol){max-width:100%}
.m17-search-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:5px}.m17-search-results>p{padding:5px}
.m17-matrix td{height:24px}.m17-chart-extipa .m17-matrix td{height:26px}.m17-chart-extipa .m17-matrix :deep(.m17-symbol>.m17-ipa){font-size:calc(var(--m17-font-size,26px) - 6px)}
.m17-section-tabs{display:flex;align-items:center;gap:5px;padding:3px 0 7px;min-width:0;flex-wrap:wrap}.m17-section-tabs button{font-size:0.857143rem;min-height:28px;padding:3px 10px}.m17-section-tabs>span{font-size:0.785714rem;color:var(--muted);margin-left:auto}
.m17-section-note{font-size:0.785714rem;line-height:1.5;color:var(--muted);padding:4px 7px}
.m17-chart-ipa.m17-view-base{grid-template-columns:1fr}.m17-chart-ipa.m17-view-base .m17-group-0{grid-column:1/-1;display:block}.m17-chart-ipa.m17-view-base .m17-group-1{grid-column:1/-1;display:grid;grid-template-columns:calc(var(--m17-font-size,26px) * 12.3) minmax(0,1fr);align-items:start}
.m17-section-extended .m17-matrix{min-width:calc(var(--m17-font-size,26px) * 40)}
.m17-section-extended .m17-matrix thead th{overflow-wrap:break-word;word-break:normal;padding:2px 1px}
.m17-col-group{font-weight:600;background:var(--app);color:var(--text)}
.m17-matrix .m17-group-start{border-left:2px solid var(--muted)}
.m17-section-extended .m17-matrix td{white-space:nowrap;padding:2px 0;vertical-align:middle}
.m17-section-extended .m17-matrix td.m17-cell-left{text-align:left;padding:2px 2px 2px 3px}
.m17-section-extended .m17-matrix td.m17-cell-right{text-align:right;padding:2px 3px 2px 2px}
.m17-section-extended .m17-matrix td.m17-cell-split{padding:0}
.m17-split-wrap{display:grid;grid-template-columns:1fr 1fr;width:100%;height:100%;min-height:28px;align-items:center}
.m17-split-left{display:flex;align-items:center;justify-content:center;height:100%;border-right:1px solid var(--border)}
.m17-split-right{height:100%}
.m17-cell-row{display:flex;align-items:center;justify-content:space-evenly;flex-wrap:nowrap;gap:1px;width:100%}
.m17-cell-row+.m17-cell-row{margin-top:1px}
.m17-cell-row-left{justify-content:flex-start}
.m17-cell-row-right{justify-content:flex-end}
.m17-cell-spacer{display:inline-block;min-width:18px;min-height:24px;pointer-events:none}
.m17-section-extended .m17-matrix th:first-child{width:76px}
.m17-section-extended .m17-matrix :deep(.m17-symbol){min-width:24px;padding:1px;min-height:24px}
.m17-section-extras .m17-explained-groups{grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}
.m17-chart-extipa.m17-view-base{grid-template-columns:1fr}.m17-chart-extipa.m17-view-base .m17-group-0{grid-column:1/-1}.m17-chart-extipa.m17-view-base .m17-matrix td{height:32px}
.m17-chart-grid.m17-view-marks,.m17-chart-grid.m17-view-context,.m17-chart-grid.m17-view-combinations{grid-template-columns:1fr;align-items:start}.m17-chart-grid.m17-view-marks>.m17-chart-column,.m17-chart-grid.m17-view-context>.m17-chart-column,.m17-chart-grid.m17-view-combinations>.m17-chart-column{grid-column:1/-1;display:flex}
.m17-explained-groups{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));padding:0 8px 4px;gap:0 16px}.m17-explained-row{display:flex;align-items:center;justify-content:space-between;gap:8px;border-bottom:1px solid var(--border);padding:4px 0;min-width:0}.m17-row-caption{min-width:0;flex:1;cursor:help}.m17-row-caption b{font-size:0.928571rem;line-height:1.4;font-weight:500}.m17-row-symbols{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:3px;max-width:62%;flex-shrink:0}.m17-row-symbols :deep(.m17-symbol){min-height:29px;padding:2px 3px}.m17-row-symbols :deep(.m17-symbol>.m17-ipa){line-height:1.2;white-space:normal;overflow-wrap:anywhere;min-width:0}
.m17-combination-groups{grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:0 16px}.m17-combination-groups .m17-explained-row{flex-direction:column;align-items:stretch;justify-content:flex-start;padding:7px 0}.m17-combination-groups .m17-row-caption{flex:none}.m17-combination-groups .m17-row-symbols{justify-content:flex-start;max-width:100%}.m17-combination-groups .m17-row-symbols :deep(.m17-symbol){min-height:32px;min-width:36px;border-color:var(--border);background:var(--app);padding:2px 5px}.m17-combination-groups .m17-row-symbols :deep(.m17-example>.m17-ipa){font-size:calc(var(--m17-font-size,26px) - 5px)}
.m17-section-rhythm .m17-explained-groups,.m17-section-uncertainty .m17-explained-groups{grid-template-columns:repeat(auto-fit,minmax(285px,1fr))}.m17-section-rhythm .m17-row-symbols,.m17-section-uncertainty .m17-row-symbols{max-width:68%}.m17-row-symbols :deep(.m17-symbol){max-width:100%}.m17-section-rhythm :deep(.m17-example>.m17-ipa),.m17-section-uncertainty :deep(.m17-example>.m17-ipa){white-space:normal;overflow-wrap:anywhere;font-size:calc(var(--m17-font-size,26px) - 9px)}.m17-section-historical{border-style:dashed}
.m17-section-tabs button{transition:none}.m17-section-tabs button[aria-pressed=true],.m17-section-tabs button[aria-pressed=true]:hover{background:var(--accent);color:var(--on-accent);border-color:var(--accent);opacity:1;filter:none}
.m17-chart-grid.m17-view-all{grid-template-columns:minmax(0,1fr)}.m17-chart-grid.m17-view-all .m17-chart-column{grid-column:1/-1;display:flex}.m17-chart-ipa.m17-view-all .m17-group-1{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start}
@container module (max-width:1050px){.m17-section-extended .m17-matrix th[scope=row]{position:sticky;left:0;z-index:1;background:var(--panel)}}
@container module (min-width:1500px){.m17-matrix :deep(.m17-symbol){min-width:24px;min-height:24px}.m17-chart-grid{gap:8px}.m17-matrix td{height:30px}.m17-chart-extipa .m17-matrix td{height:30px}.m17-chart-ipa.m17-view-base{grid-template-columns:minmax(0,1fr) calc(var(--m17-font-size,26px) * 11.54)}.m17-chart-ipa.m17-view-base .m17-group-0{grid-column:1}.m17-chart-ipa.m17-view-base .m17-group-1{grid-column:2;display:flex}.m17-vowels{height:calc(var(--m17-font-size,26px) * 9)}.m17-symbol-flow{gap:2px;padding:4px}}
</style>
