<script setup lang="ts">
import {computed,nextTick,onMounted,onUnmounted,ref,watch} from 'vue';
import {tr} from '../i18n/index.ts';
import {renderAiMarkdown} from '../ai/markdown.ts';
import {collectActiveContext} from '../ai/context-collector.ts';
import {
  aiState,
  analyzeActiveScreen,
  checkAiConnection,
  clearAiHistory,
  getHealthStatusText,
  isAiBubbleDormant,
  sendAiPrompt,
  setAiEnabled,
  setPermissionMode,
} from '../ai/store.ts';
import AiConnectionPanel from './AiConnectionPanel.vue';

const emit=defineEmits<{openSettings:[]}>();

const rootEl=ref<HTMLElement|null>(null);
const timelineEl=ref<HTMLElement|null>(null);
const draft=ref('');
const showInlineConfig=ref(false);

// Floating bubble viewport coordinates (bottom-right offset from top-left initialized on mount).
const pos=ref({x:0,y:0});
const posReady=ref(false);
let dragging=false;
let dragMoved=false;
let dragStart={x:0,y:0,origX:0,origY:0};

const activeSnapshot=computed(()=>collectActiveContext(false));
const isDormant=computed(()=>isAiBubbleDormant());
const bulbClass=computed(()=>{
  if(aiState.health.state==='checking')return 'checking';
  return aiState.health.connected?'on':'off';
});
const healthStatusText=computed(()=>getHealthStatusText());

const bubbleStyle=computed(()=>{
  if(isDormant.value&&!aiState.open){
    return {right:'0px',bottom:'36px'};
  }
  if(!posReady.value){
    return {right:'20px',bottom:'36px'};
  }
  return {left:`${pos.value.x}px`,top:`${pos.value.y}px`};
});

async function handleToggleMaster(){
  await setAiEnabled(!aiState.config.aiEnabled);
}

function clampPosition(x:number,y:number){
  const maxX=Math.max(16,(typeof window!=='undefined'?window.innerWidth:1200)-68);
  const maxY=Math.max(16,(typeof window!=='undefined'?window.innerHeight:800)-68);
  return {
    x:Math.max(12,Math.min(maxX,x)),
    y:Math.max(12,Math.min(maxY,y)),
  };
}

function initDefaultPosition(){
  if(typeof window==='undefined'||posReady.value)return;
  pos.value=clampPosition(window.innerWidth-76,window.innerHeight-92);
  posReady.value=true;
}

function ensureTopLayer(){
  const el=rootEl.value as (HTMLElement&{showPopover?:()=>void;matches?:(sel:string)=>boolean})|null;
  if(!el)return;
  try{
    if(typeof el.showPopover==='function'&&!el.matches?.(':popover-open')){
      el.showPopover();
    }
  }catch{
    // Fall back to fixed max z-index when Popover API is unavailable or blocked.
  }
}

function onPointerDown(e:PointerEvent){
  if(e.button!==0)return;
  initDefaultPosition();
  dragging=true;
  dragMoved=false;
  dragStart={x:e.clientX,y:e.clientY,origX:pos.value.x,origY:pos.value.y};
  (e.currentTarget as HTMLElement)?.setPointerCapture?.(e.pointerId);
}

function onPointerMove(e:PointerEvent){
  if(!dragging)return;
  const dx=e.clientX-dragStart.x;
  const dy=e.clientY-dragStart.y;
  if(Math.abs(dx)>4||Math.abs(dy)>4)dragMoved=true;
  if(dragMoved){
    pos.value=clampPosition(dragStart.origX+dx,dragStart.origY+dy);
  }
}

function onPointerUp(){
  if(!dragging)return;
  const clicked=!dragMoved;
  dragging=false;
  if(clicked){
    aiState.open=!aiState.open;
    if(aiState.open&&!aiState.config.isConfigured){
      showInlineConfig.value=true;
    }
    void nextTick(()=>{
      ensureTopLayer();
      scrollTimeline();
    });
  }
}

function onViewportResize(){
  if(!posReady.value)return;
  pos.value=clampPosition(pos.value.x,pos.value.y);
}

function scrollTimeline(){
  const el=timelineEl.value;
  if(el)el.scrollTop=el.scrollHeight;
}

watch(()=>aiState.messages.length,()=>{
  void nextTick(scrollTimeline);
});

async function submitPrompt(){
  const text=draft.value.trim();
  if(!text||aiState.busy)return;
  draft.value='';
  await sendAiPrompt(text,aiState.config.sendScreenshot);
}

function handleTextareaKeydown(e:KeyboardEvent){
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){
    e.preventDefault();
    void submitPrompt();
  }
}

onMounted(()=>{
  initDefaultPosition();
  ensureTopLayer();
  if(typeof window!=='undefined'){
    window.addEventListener('resize',onViewportResize);
  }
});

onUnmounted(()=>{
  if(typeof window!=='undefined'){
    window.removeEventListener('resize',onViewportResize);
  }
});
</script>

<template>
<div
  ref="rootEl"
  class="ptb-ai-root"
  data-ptb-ai-root
  data-ai-protected="true"
  popover="manual"
>
  <button
    type="button"
    class="ptb-ai-fab"
    :class="{dormant:isDormant&&!aiState.open,takeover:aiState.config.aiEnabled&&aiState.permissionMode==='takeover',busy:aiState.busy,open:aiState.open}"
    :style="bubbleStyle"
    :title="isDormant?tr('ai-assistant.bubble_dormant_tooltip'):tr('ai-assistant.bubble_tooltip')"
    :aria-label="isDormant?tr('ai-assistant.bubble_dormant_tooltip'):tr('ai-assistant.bubble_tooltip')"
    :aria-expanded="aiState.open"
    @pointerdown="onPointerDown"
    @pointermove="onPointerMove"
    @pointerup="onPointerUp"
  >
    <span class="ptb-ai-bulb mini" :class="bulbClass" aria-hidden="true"/>
    <span class="ptb-ai-fab-label">{{isDormant&&!aiState.open?tr('ai-assistant.bubble_dormant_label'):'AI'}}</span>
    <span v-if="!isDormant||aiState.open" class="ptb-ai-fab-badge" aria-hidden="true">
      {{aiState.permissionMode==='takeover'?'⚡':'🔒'}}
    </span>
  </button>

  <section
    v-if="aiState.open"
    class="ptb-ai-drawer"
    role="dialog"
    :aria-label="tr('ai-assistant.title')"
  >
    <header class="ptb-ai-head">
      <div class="ptb-ai-title-wrap">
        <strong>{{tr('ai-assistant.title')}}</strong>
        <span class="ptb-ai-ctx-chip">{{activeSnapshot.moduleId}} · {{activeSnapshot.moduleTitle}}</span>
      </div>
      <div class="ptb-ai-head-btns">
        <button type="button" :title="tr('ai-assistant.toggle_connection')" @click="showInlineConfig=!showInlineConfig">⚙</button>
        <button type="button" :title="tr('ai-assistant.open_full_settings')" @click="emit('openSettings')">↗</button>
        <button type="button" :title="tr('ai-assistant.clear_chat')" @click="clearAiHistory">⌫</button>
        <button type="button" :title="tr('ai-assistant.close_panel')" @click="aiState.open=false">✕</button>
      </div>
    </header>

    <!-- Independent AI Master Switch + Green/Red Status Bulb -->
    <div class="ptb-ai-master-bar">
      <div class="ptb-ai-master-left">
        <button
          type="button"
          role="switch"
          class="ptb-ai-master-switch"
          :class="{on:aiState.config.aiEnabled}"
          :aria-checked="aiState.config.aiEnabled"
          :aria-label="tr('ai-assistant.master_switch_label')"
          :disabled="!aiState.config.isConfigured"
          @click="handleToggleMaster"
        >
          <span class="ptb-ai-master-knob"/>
          <span>{{aiState.config.aiEnabled?tr('ai-assistant.master_on'):tr('ai-assistant.master_off')}}</span>
        </button>
      </div>
      <div class="ptb-ai-bulb-status">
        <span class="ptb-ai-bulb" :class="bulbClass" aria-hidden="true"/>
        <span class="ptb-ai-bulb-text" :title="healthStatusText">{{healthStatusText}}</span>
        <button type="button" class="ptb-ai-recheck" :title="tr('ai-assistant.recheck_connection')" :disabled="aiState.health.state==='checking'" @click="checkAiConnection">↻</button>
      </div>
    </div>

    <!-- Strict LEFT / RIGHT Permission Switch -->
    <div class="ptb-ai-switch-bar" :class="{takeover:aiState.permissionMode==='takeover',disabled:!aiState.config.aiEnabled}">
      <div class="ptb-ai-switch-pill" role="radiogroup" :aria-label="tr('ai-assistant.permission_switch_label')">
        <button
          type="button"
          role="radio"
          class="ptb-ai-switch-side left"
          :aria-checked="aiState.permissionMode==='analyze_only'"
          :class="{active:aiState.permissionMode==='analyze_only'}"
          :disabled="!aiState.config.aiEnabled"
          @click="setPermissionMode('analyze_only')"
        >
          🔒 {{tr('ai-assistant.mode_left_analyze')}}
        </button>
        <button
          type="button"
          role="radio"
          class="ptb-ai-switch-side right"
          :aria-checked="aiState.permissionMode==='takeover'"
          :class="{active:aiState.permissionMode==='takeover'}"
          :disabled="!aiState.config.aiEnabled"
          @click="setPermissionMode('takeover')"
        >
          ⚡ {{tr('ai-assistant.mode_right_takeover')}}
        </button>
      </div>
      <p class="ptb-ai-switch-desc">
        {{aiState.permissionMode==='takeover'?tr('ai-assistant.mode_right_desc'):tr('ai-assistant.mode_left_desc')}}
      </p>
    </div>

    <div class="ptb-ai-status-row">
      <span>
        {{aiState.config.connectionMode==='api'
          ?`${tr('ai-assistant.status_api')}: ${aiState.config.model}`
          :`${tr('ai-assistant.status_agent')}: ${aiState.agent.running?aiState.agent.baseUrl:tr('ai-assistant.bridge_stopped_short')}`}}
      </span>
      <button type="button" class="link" @click="showInlineConfig=!showInlineConfig">
        {{showInlineConfig?tr('ai-assistant.hide_config'):tr('ai-assistant.show_config')}}
      </button>
    </div>

    <div v-if="showInlineConfig" class="ptb-ai-inline-config">
      <AiConnectionPanel/>
    </div>

    <div class="ptb-ai-quick-row">
      <button type="button" class="primary" :disabled="aiState.busy||!aiState.config.aiEnabled" @click="analyzeActiveScreen">
        {{aiState.busy?tr('ai-assistant.analyzing'):tr('ai-assistant.analyze_current_view')}}
      </button>
      <label class="ptb-ai-shot-toggle">
        <input v-model="aiState.config.sendScreenshot" type="checkbox"/>
        <span>{{tr('ai-assistant.with_screenshot')}}</span>
      </label>
    </div>

    <div ref="timelineEl" class="ptb-ai-timeline">
      <div v-if="!aiState.messages.length" class="ptb-ai-empty">
        <p>{{tr('ai-assistant.empty_intro')}}</p>
      </div>

      <article
        v-for="msg in aiState.messages"
        :key="msg.id"
        class="ptb-ai-msg"
        :class="[msg.role,{error:msg.error,pending:msg.pending}]"
      >
        <div class="ptb-ai-msg-meta">
          <strong>{{msg.role==='user'?tr('ai-assistant.role_user'):msg.role==='system'?tr('ai-assistant.role_system'):tr('ai-assistant.role_ai')}}</strong>
          <span v-if="msg.moduleId">{{msg.moduleId}}</span>
          <span v-if="msg.screenshotAttached">🖼</span>
        </div>

        <div
          v-if="msg.role==='assistant'"
          class="ptb-ai-markdown"
          v-html="renderAiMarkdown(msg.text)"
        />
        <p v-else class="ptb-ai-plain">{{msg.text}}</p>

        <ul v-if="msg.actionLogs?.length" class="ptb-ai-action-list">
          <li v-for="act in msg.actionLogs" :key="act.id" :class="{ok:act.ok,fail:!act.ok}">
            <code>{{act.name}}</code>
            <span>{{act.message}}</span>
          </li>
        </ul>
      </article>
    </div>

    <footer class="ptb-ai-composer">
      <textarea
        v-model="draft"
        rows="2"
        :disabled="!aiState.config.aiEnabled"
        :placeholder="!aiState.config.aiEnabled?tr('ai-assistant.notice_disabled_cannot_send'):(aiState.permissionMode==='takeover'?tr('ai-assistant.input_placeholder_takeover'):tr('ai-assistant.input_placeholder_analyze'))"
        @keydown="handleTextareaKeydown"
      />
      <button type="button" class="primary" :disabled="aiState.busy||!aiState.config.aiEnabled||!draft.trim()" @click="submitPrompt">
        {{tr('ai-assistant.send')}}
      </button>
    </footer>
  </section>
</div>
</template>

<style scoped>
.ptb-ai-root{margin:0;padding:0;border:none;background:transparent;position:fixed;inset:0;pointer-events:none;z-index:2147483000;width:100vw;height:100vh;overflow:visible}
.ptb-ai-fab,.ptb-ai-drawer{pointer-events:auto}
.ptb-ai-fab{position:fixed;width:54px;height:54px;border-radius:999px;border:2px solid var(--accent);background:var(--panel);color:var(--text);box-shadow:0 10px 28px rgba(0,0,0,.22);display:flex;align-items:center;justify-content:center;gap:4px;cursor:grab;user-select:none;touch-action:none;transition:transform .15s ease,border-color .15s ease,background .15s ease,opacity .15s ease}
.ptb-ai-fab:hover{transform:scale(1.06)}
.ptb-ai-fab.dormant{width:auto;height:30px;padding:0 10px 0 8px;border-radius:999px 0 0 999px;border-right:none;border-width:1px;border-color:var(--border);opacity:.78;cursor:pointer;box-shadow:0 4px 14px rgba(0,0,0,.15)}
.ptb-ai-fab.dormant:hover{opacity:1;transform:translateX(-2px)}
.ptb-ai-fab.open{background:var(--accent);color:var(--on-accent)}
.ptb-ai-fab.takeover{border-color:#d97706}
.ptb-ai-fab.busy{animation:ptb-ai-spin-border 1.4s ease-in-out infinite}
.ptb-ai-fab-label{font-weight:800;font-size:.82rem;letter-spacing:.03em}
.ptb-ai-fab-badge{position:absolute;top:-5px;right:-5px;width:21px;height:21px;border-radius:999px;background:var(--panel);border:1px solid var(--border);display:flex;align-items:center;justify-content:center;font-size:.72rem;box-shadow:var(--shadow)}

.ptb-ai-master-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:7px 12px;border-bottom:1px solid var(--border);background:var(--panel)}
.ptb-ai-master-left{display:flex;align-items:center;gap:6px;flex:none}
.ptb-ai-master-switch{display:inline-flex;align-items:center;gap:6px;padding:3px 10px 3px 4px;border:1px solid var(--border);border-radius:999px;background:var(--app);color:var(--muted);cursor:pointer;font-size:.75rem;font-weight:600;transition:all .15s ease}
.ptb-ai-master-switch.on{border-color:#16a34a;background:rgba(22,163,74,.12);color:#15803d}
.ptb-ai-master-switch:disabled{opacity:.55;cursor:not-allowed}
.ptb-ai-master-knob{width:14px;height:14px;border-radius:999px;background:var(--muted);transition:background .15s ease}
.ptb-ai-master-switch.on .ptb-ai-master-knob{background:#22c55e}
.ptb-ai-bulb-status{display:flex;align-items:center;gap:6px;min-width:0;flex:1;justify-content:flex-end}
.ptb-ai-bulb{width:10px;height:10px;border-radius:999px;flex:none;display:inline-block}
.ptb-ai-bulb.mini{width:8px;height:8px}
.ptb-ai-bulb.on{background:#22c55e;box-shadow:0 0 8px rgba(34,197,94,.75)}
.ptb-ai-bulb.off{background:#ef4444;box-shadow:0 0 7px rgba(239,68,68,.65)}
.ptb-ai-bulb.checking{background:#f59e0b;box-shadow:0 0 7px rgba(245,158,11,.7);animation:ptb-ai-spin-border 1s ease-in-out infinite}
.ptb-ai-bulb-text{font-size:.74rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ptb-ai-recheck{width:22px;height:22px;padding:0;border:1px solid var(--border);border-radius:6px;background:var(--app);color:var(--text);cursor:pointer;flex:none;font-size:.78rem}
.ptb-ai-switch-bar.disabled{opacity:.65}

.ptb-ai-drawer{position:fixed;right:20px;bottom:92px;width:min(430px,calc(100vw - 32px));max-height:min(680px,calc(100vh - 112px));display:flex;flex-direction:column;border:1px solid var(--border);border-radius:14px;background:var(--panel);color:var(--text);box-shadow:0 18px 48px rgba(0,0,0,.28);overflow:hidden}
.ptb-ai-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 12px;border-bottom:1px solid var(--border);background:var(--sidebar,var(--panel))}
.ptb-ai-title-wrap{display:flex;align-items:center;gap:8px;min-width:0}
.ptb-ai-ctx-chip{font-size:.74rem;padding:2px 8px;border-radius:999px;background:var(--selected);color:var(--accent);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:190px}
.ptb-ai-head-btns{display:flex;gap:4px}
.ptb-ai-head-btns button{width:26px;height:26px;border:1px solid var(--border);border-radius:6px;background:var(--panel);color:var(--text);cursor:pointer}

.ptb-ai-switch-bar{padding:8px 12px;border-bottom:1px solid var(--border);background:var(--app);display:flex;flex-direction:column;gap:5px}
.ptb-ai-switch-bar.takeover{background:rgba(217,119,6,.09)}
.ptb-ai-switch-pill{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:3px;border:1px solid var(--border);border-radius:999px;background:var(--panel)}
.ptb-ai-switch-side{padding:5px 10px;border:none;border-radius:999px;background:transparent;color:var(--muted);cursor:pointer;font-size:.79rem;font-weight:600;transition:all .15s ease}
.ptb-ai-switch-side.left.active{background:var(--selected);color:var(--accent)}
.ptb-ai-switch-side.right.active{background:#d97706;color:#fff}
.ptb-ai-switch-desc{margin:0;font-size:.74rem;color:var(--muted);line-height:1.35}

.ptb-ai-status-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 12px;border-bottom:1px solid var(--border);font-size:.77rem;color:var(--muted)}
.ptb-ai-status-row button.link{border:none;background:transparent;color:var(--accent);cursor:pointer;font-size:.77rem;padding:0;text-decoration:underline}

.ptb-ai-inline-config{padding:10px 12px;border-bottom:1px solid var(--border);max-height:290px;overflow-y:auto;background:var(--panel)}

.ptb-ai-quick-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 12px;border-bottom:1px solid var(--border)}
.ptb-ai-quick-row button.primary,.ptb-ai-composer button.primary{padding:6px 12px;border:1px solid var(--accent);border-radius:8px;background:var(--accent);color:var(--on-accent);cursor:pointer;font-size:.82rem;font-weight:600}
.ptb-ai-quick-row button:disabled,.ptb-ai-composer button:disabled{opacity:.55;cursor:not-allowed}
.ptb-ai-shot-toggle{display:flex;align-items:center;gap:6px;font-size:.78rem;color:var(--muted);cursor:pointer}

.ptb-ai-timeline{flex:1;min-height:170px;overflow-y:auto;padding:10px 12px;display:flex;flex-direction:column;gap:8px;background:var(--app)}
.ptb-ai-empty{padding:16px 10px;text-align:center;color:var(--muted);font-size:.84rem}
.ptb-ai-msg{padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--panel);font-size:.84rem;line-height:1.45}
.ptb-ai-msg.user{align-self:flex-end;max-width:90%;background:var(--selected)}
.ptb-ai-msg.assistant{align-self:stretch}
.ptb-ai-msg.system{font-size:.78rem;color:var(--muted);background:transparent}
.ptb-ai-msg.error{border-color:var(--danger,#b63838);color:var(--danger,#b63838)}
.ptb-ai-msg-meta{display:flex;align-items:center;gap:6px;font-size:.72rem;color:var(--muted);margin-bottom:4px}
.ptb-ai-plain{margin:0;white-space:pre-wrap;word-break:break-word}
.ptb-ai-markdown :deep(p){margin:0 0 6px}
.ptb-ai-markdown :deep(p:last-child){margin-bottom:0}
.ptb-ai-markdown :deep(pre){margin:6px 0;padding:6px 8px;border-radius:6px;background:var(--app);overflow-x:auto;font-size:.78rem}
.ptb-ai-markdown :deep(ul),.ptb-ai-markdown :deep(ol){margin:4px 0;padding-left:18px}
.ptb-ai-action-list{margin:6px 0 0;padding:0;list-style:none;display:flex;flex-direction:column;gap:4px}
.ptb-ai-action-list li{padding:4px 7px;border-radius:6px;border:1px solid var(--border);background:var(--app);font-size:.76rem;display:flex;gap:6px;align-items:baseline}
.ptb-ai-action-list li.ok code{color:var(--success,#2b8a3e);font-weight:700}
.ptb-ai-action-list li.fail code{color:var(--danger,#b63838);font-weight:700}

.ptb-ai-composer{display:flex;gap:8px;align-items:flex-end;padding:8px 12px;border-top:1px solid var(--border);background:var(--panel)}
.ptb-ai-composer textarea{flex:1;padding:7px 9px;border:1px solid var(--border);border-radius:8px;background:var(--app);color:var(--text);font:inherit;font-size:.84rem;resize:none}

@keyframes ptb-ai-spin-border{0%,100%{box-shadow:0 0 0 0 rgba(59,130,246,.35)}50%{box-shadow:0 0 0 7px rgba(59,130,246,.08)}}
</style>

<style>
.ptb-ai-action-pulse{
  outline:2px solid #d97706 !important;
  outline-offset:2px;
  box-shadow:0 0 0 5px rgba(217,119,6,.28) !important;
  transition:box-shadow .2s ease;
}
</style>
