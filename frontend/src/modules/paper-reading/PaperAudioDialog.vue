<script setup lang="ts">
import {computed,ref,watch} from 'vue';
import {tr} from '../../i18n/index.ts';
import ModalDialog from '../../components/ModalDialog.vue';
import {usageLabel,type Usage} from '../../platform/assistant-usage.ts';
import type {Figure} from './paper-audio.ts';

type Backend = 'griffin_lim' | 'nspp' | 'amplitude_aoki_mel';
const props = defineProps<{
 paperKey: string;
 pageCount: number;
 figures: Figure[];
 usage: Usage;
 hasResults: boolean;
 loaded: boolean;
 backend: Backend;
 busy: boolean;
 status: string;
 errors: string[];
 ready: (row: Figure) => boolean;
}>();
const emit = defineEmits<{
 close: [];
 'update:backend': [value: Backend];
 draw: [];
 scan: [local: boolean];
 batch: [];
 cancel: [];
 clear: [action: 'removeFigure' | 'clearFigures' | 'clearUsage', uid?: string];
 edit: [row: Figure];
 confirm: [row: Figure];
 align: [row: Figure, undo?: boolean];
 one: [row: Figure];
 estimate: [row: Figure];
}>();

const confirmAction = ref<'clearFigures' | 'clearUsage'>();
watch(() => props.paperKey, () => { confirmAction.value = undefined; });
const selectedBackend = computed({
 get: () => props.backend,
 set: (value: Backend) => emit('update:backend', value),
});
const cornerNames = computed(() => [
 tr('modules.paper-reading.audio.corner_tl'),
 tr('modules.paper-reading.audio.corner_tr'),
 tr('modules.paper-reading.audio.corner_br'),
 tr('modules.paper-reading.audio.corner_bl'),
]);

function confirmClear() {
 const action = confirmAction.value;
 confirmAction.value = undefined;
 if (action) emit('clear', action);
}
function phasePlan(r: Figure) {
 if (props.backend === 'nspp') return tr('modules.paper-reading.audio.plan_nspp');
 if (props.backend === 'amplitude_aoki_mel') return tr('modules.paper-reading.audio.plan_cascade');
 const ms = r.window_override || r.prediction?.win_length_ms;
 if (!ms) return tr('modules.paper-reading.audio.plan_gl_pending');
 const applied = Math.max(1, Math.round(ms));
 return tr(applied < 15 ? 'modules.paper-reading.audio.plan_gl_pulse' : 'modules.paper-reading.audio.plan_gl_random', { ms: applied });
}
function lastPhase(r: Figure) {
 if (r.backend === 'nspp') return tr('modules.paper-reading.audio.last_nspp');
 if (r.backend === 'amplitude_aoki_mel') return tr('modules.paper-reading.audio.last_cascade');
 if (r.synthesis?.phase_initialization === 'pulse') {
  return tr(r.synthesis.pulse_count === 0 ? 'modules.paper-reading.audio.last_gl_pulse_fallback' : 'modules.paper-reading.audio.last_gl_pulse');
 }
 return tr(r.synthesis?.phase_initialization === 'random' ? 'modules.paper-reading.audio.last_gl_random' : 'modules.paper-reading.audio.last_gl_unknown');
}
function figureStateLabel(r: Figure) {
 if (r.review?.status === 'needs_review') return tr('modules.paper-reading.audio.state_needs_review');
 if (!props.ready(r)) return tr('modules.paper-reading.audio.state_missing_params');
 if (r.dirty) return tr('modules.paper-reading.audio.state_dirty');
 return tr(r.wav ? 'modules.paper-reading.audio.state_synthesized' : 'modules.paper-reading.audio.state_ready');
}
</script>
<template>
<ModalDialog class="spectrum-dialog" :title="tr('modules.paper-reading.audio.dialog_title')" wide @close="emit('close')">
 <section class="figure-panel">
  <div class="figure-toolbar">
   <strong>{{tr('modules.paper-reading.audio.pdf_summary',{pages:pageCount,figures:figures.length})}}</strong>
   <label>{{tr('modules.paper-reading.audio.method_label')}} <select v-model="selectedBackend" :disabled="busy"><option value="griffin_lim">Griffin–Lim</option><option value="nspp">{{tr('modules.paper-reading.audio.method_nspp')}}</option><option value="amplitude_aoki_mel">{{tr('modules.paper-reading.audio.method_cascade')}}</option></select></label>
   <div class="figure-actions">
    <button :disabled="busy" @click="emit('draw')">{{tr('modules.paper-reading.audio.back_to_draw')}}</button>
    <button :disabled="busy||!pageCount" @click="emit('scan',true)">{{tr('modules.paper-reading.audio.local_locate_all')}}</button>
    <button :disabled="busy||!pageCount" @click="emit('scan',false)">{{tr('modules.paper-reading.audio.api_scan_all')}}</button>
    <button :disabled="busy||!figures.some(ready)" @click="emit('batch')">{{tr('modules.paper-reading.audio.batch_synth_ready')}}</button>
    <button v-if="busy" @click="emit('cancel')">{{tr('modules.paper-reading.audio.pause_after_current')}}</button>
   </div>
   <small v-if="backend==='nspp'">{{tr('modules.paper-reading.audio.nspp_note')}}</small>
   <small v-if="backend==='amplitude_aoki_mel'">{{tr('modules.paper-reading.audio.cascade_note')}}</small>
   <small>{{tr('modules.paper-reading.audio.api_note')}}</small>
   <div class="figure-actions"><button :disabled="busy||!(hasResults||figures.length)" @click="confirmAction='clearFigures'">{{tr('modules.paper-reading.audio.clear_results')}}</button></div>
   <div class="figure-status"><span role="status">{{status}}</span><span v-if="loaded">{{tr('modules.paper-reading.audio.pdf_usage_prefix',{usage:usageLabel(usage)})}} <button :disabled="busy||(!usage.calls&&!usage.legacy)" @click="confirmAction='clearUsage'">{{tr('modules.paper-reading.audio.clear_usage')}}</button></span></div>
   <div v-if="confirmAction" class="figure-actions" role="group">
    <span>{{tr(confirmAction==='clearFigures'?'modules.paper-reading.audio.confirm_clear_figures':'modules.paper-reading.audio.confirm_clear_usage')}}</span>
    <button :disabled="busy" @click="confirmClear">{{tr('modules.paper-reading.audio.confirm_clear_btn')}}</button>
    <button @click="confirmAction=undefined">{{tr('modules.paper-reading.audio.cancel_btn')}}</button>
   </div>
   <p v-for="error in errors" :key="error">{{error}}</p>
  </div>
  <details v-for="(r,i) in figures" :key="r.uid" class="figure-entry" :open="i===0">
   <summary><strong>{{tr('modules.paper-reading.audio.figure_heading',{page:r.page,index:i+1})}}</strong><span>{{r.prediction?tr('modules.paper-reading.audio.predicted_pair',{win:(r.prediction.predicted_window_ms??r.prediction.win_length_ms).toFixed(2),db:r.prediction.dynamic_range_db.toFixed(2)}):tr('modules.paper-reading.audio.pending_prediction')}} · {{figureStateLabel(r)}}</span><span v-if="r.wav">{{lastPhase(r)}}</span></summary>
   <fieldset :aria-label="tr('modules.paper-reading.audio.figure_params_aria',{index:i+1})" :id="'figure-params-'+r.uid" :disabled="busy" @change="emit('edit',r)">
    <details v-if="r.evidence"><summary>{{tr('modules.paper-reading.audio.view_evidence')}}</summary>{{r.evidence}}</details>
    <p v-if="r.review" role="status">{{tr(r.review.status==='verified'?'modules.paper-reading.audio.review_verified':r.review.status==='manual'?'modules.paper-reading.audio.review_manual':'modules.paper-reading.audio.review_pending')}} · {{r.review.reason}}<button v-if="r.review.status==='needs_review'" @click="emit('confirm',r)">{{tr('modules.paper-reading.audio.confirm_corners_btn')}}</button></p>
    <small v-if="r.review?.corner_checks">{{tr('modules.paper-reading.audio.corner_checks_label')}}<span v-for="(name,index) in cornerNames" :key="name">{{name}} {{r.review.corner_checks[index]?'✓':tr('modules.paper-reading.audio.corner_pending')}}　</span></small>
    <div class="figure-fields">
     <label>{{tr('modules.paper-reading.audio.field_duration')}}<input v-model.number="r.duration" type="number" step="any"></label>
     <label>{{tr('modules.paper-reading.audio.field_low')}}<input v-model.number="r.low" type="number" step="any"></label>
     <label>{{tr('modules.paper-reading.audio.field_high')}}<input v-model.number="r.high" type="number" step="any"></label>
     <label>{{tr('modules.paper-reading.audio.field_axis')}}<select v-model="r.axis"><option :value="null">{{tr('modules.paper-reading.audio.axis_pending')}}</option><option value="linear">{{tr('modules.paper-reading.audio.axis_linear')}}</option><option value="log">{{tr('modules.paper-reading.audio.axis_log')}}</option></select></label>
     <label>{{tr('modules.paper-reading.audio.field_window')}}<input v-model.number="r.window_override" type="number" min="0" max="160" step="any" :placeholder="tr('modules.paper-reading.audio.auto_predict_placeholder')"><small>{{r.prediction?tr('modules.paper-reading.audio.predicted_win_arrow',{raw:(r.prediction.predicted_window_ms??r.prediction.win_length_ms).toFixed(2),applied:r.prediction.win_length_ms}):tr('modules.paper-reading.audio.pending_prediction')}}</small></label>
     <label>{{tr('modules.paper-reading.audio.field_db')}}<input v-model.number="r.db_override" type="number" min="0" max="160" step="any" :placeholder="tr('modules.paper-reading.audio.auto_predict_placeholder')"><small>{{r.prediction?tr('modules.paper-reading.audio.predicted_db',{db:r.prediction.dynamic_range_db.toFixed(2)}):tr('modules.paper-reading.audio.pending_prediction')}}</small></label>
    </div>
    <div class="figure-plan">{{phasePlan(r)}}<span v-if="r.db_override||r.prediction"> · {{(r.db_override||r.prediction?.dynamic_range_db)?.toFixed(2)}} dB</span></div>
    <div class="figure-actions"><button :disabled="!ready(r)" @click="emit('one',r)">{{tr('modules.paper-reading.audio.btn_predict_and_synth')}}</button><button :disabled="!ready(r)" @click="emit('estimate',r)">{{tr('modules.paper-reading.audio.btn_predict_only')}}</button><button @click="emit('align',r,false)">{{tr('modules.paper-reading.audio.btn_align_local')}}</button><button v-if="r.alignment_before" @click="emit('align',r,true)">{{tr('modules.paper-reading.audio.btn_undo_align')}}</button><button @click="emit('clear','removeFigure',r.uid)">{{tr('modules.paper-reading.audio.btn_remove_frame')}}</button></div>
    <small v-if="r.wav">{{tr('modules.paper-reading.audio.last_synth_prefix',{phase:lastPhase(r)})}}<span v-if="r.backend==='nspp'||r.backend==='amplitude_aoki_mel'"> · {{r.synthesis?.gpu||r.synthesis?.device}}</span>{{r.dirty?tr('modules.paper-reading.audio.modified_rebuild'):''}}</small>
   </fieldset>
  </details>
 </section>
</ModalDialog>
</template>
<style scoped>
dialog.spectrum-dialog{width:min(60rem,calc(100vw / var(--page-scale,1) - 24px))}
.figure-panel,.figure-toolbar{display:grid;gap:.9rem;min-width:0}
.figure-toolbar{grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr));align-items:center}
.figure-toolbar label{justify-self:start}
.figure-toolbar select{max-width:min(100%,30rem);min-width:0}
.figure-toolbar .figure-actions,.figure-toolbar small,.figure-status,.figure-toolbar p{grid-column:1/-1}
.figure-status{display:flex;flex-wrap:wrap;gap:.75rem;justify-content:space-between;color:var(--muted)}
.figure-entry{border:1px solid var(--border);border-radius:.65rem;overflow:hidden}
.figure-entry>summary{padding:.8rem 1rem;color:var(--text);overflow-wrap:anywhere}
.figure-entry>summary span{margin-inline-start:.75rem;font-size:.9em;color:var(--muted)}
.figure-entry[open]>summary{border-bottom:1px solid var(--border)}
.figure-panel fieldset{min-width:0;margin:0;padding:.85rem 1rem 1rem;border:0}
.figure-panel legend{color:var(--text);font-weight:650;padding:0 .35rem}
.figure-panel fieldset details,.figure-panel small{display:block;color:var(--muted);font-size:.86em;overflow-wrap:anywhere}
.figure-panel summary{cursor:pointer}
.figure-fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,10em),1fr));gap:.7rem 1rem;margin:.8rem 0}
.figure-fields label{display:grid;align-content:start;gap:.25rem;min-width:0}
.figure-fields input,.figure-fields select{width:100%;min-width:0;box-sizing:border-box;font:inherit}
.figure-actions{display:flex;flex-wrap:wrap;gap:.5rem}
.figure-plan{padding:.5rem 0;border-top:1px solid var(--border);margin-top:.4rem}
.figure-actions+small{margin-top:.5rem}
</style>
