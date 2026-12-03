<script setup lang="ts">
import {computed,reactive,ref,watch} from 'vue';
import {tr} from '../i18n/index.ts';
import {copyText} from '../platform/clipboard.ts';
import {
  aiState,
  checkAiConnection,
  getHealthStatusText,
  rotateAgentToken,
  saveAiConfig,
  setAiEnabled,
  startAgentBridge,
  stopAgentBridge,
  testAiConnection,
} from '../ai/store.ts';
import type {AiConnectionMode,AiProtocol} from '../ai/types.ts';

const form=reactive({
  preset:aiState.config.preset,
  protocol:aiState.config.protocol as AiProtocol,
  baseUrl:aiState.config.baseUrl,
  model:aiState.config.model,
  apiKey:'',
  clearApiKey:false,
  temperature:aiState.config.temperature,
  maxTokens:aiState.config.maxTokens,
  timeoutSec:aiState.config.timeoutSec,
  sendScreenshot:aiState.config.sendScreenshot,
  systemPrompt:aiState.config.systemPrompt,
  agentAutoStart:aiState.config.agentAutoStart,
});

watch(()=>aiState.config,cfg=>{
  form.preset=cfg.preset;
  form.protocol=cfg.protocol;
  form.baseUrl=cfg.baseUrl;
  form.model=cfg.model;
  form.temperature=cfg.temperature;
  form.maxTokens=cfg.maxTokens;
  form.timeoutSec=cfg.timeoutSec;
  form.sendScreenshot=cfg.sendScreenshot;
  form.systemPrompt=cfg.systemPrompt;
  form.agentAutoStart=cfg.agentAutoStart;
},{deep:true});

const saving=ref(false);
const testing=ref(false);
const statusText=ref('');
const statusError=ref(false);
const snippetTab=ref<'prompt'|'mcp'|'python'>('prompt');
const copiedNotice=ref(false);

const activeSnippet=computed(()=>{
  if(snippetTab.value==='mcp')return aiState.agent.mcpConfig||'';
  if(snippetTab.value==='python')return aiState.agent.pythonOneLiner||'';
  return aiState.agent.universalPrompt||'';
});

const bulbClass=computed(()=>{
  if(aiState.health.state==='checking')return 'checking';
  return aiState.health.connected?'on':'off';
});
const healthStatusText=computed(()=>getHealthStatusText());

async function toggleMasterSwitch(){
  statusText.value='';
  statusError.value=false;
  const ok=await setAiEnabled(!aiState.config.aiEnabled);
  if(!ok&&aiState.lastError){
    statusError.value=true;
    statusText.value=aiState.lastError;
  }
}

function setMode(mode:AiConnectionMode){
  statusText.value='';
  statusError.value=false;
  void saveAiConfig({connectionMode:mode});
}

function applyPreset(presetId:string){
  form.preset=presetId;
  const preset=aiState.config.presets.find(p=>p.id===presetId);
  if(preset){
    form.protocol=preset.protocol;
    form.baseUrl=preset.baseUrl;
    form.model=preset.model;
  }
}

async function handleSave(){
  saving.value=true;
  statusText.value='';
  statusError.value=false;
  try{
    await saveAiConfig({
      connectionMode:aiState.config.connectionMode,
      preset:form.preset,
      protocol:form.protocol,
      baseUrl:form.baseUrl,
      model:form.model,
      apiKey:form.apiKey||undefined,
      clearApiKey:form.clearApiKey,
      temperature:form.temperature,
      maxTokens:form.maxTokens,
      timeoutSec:form.timeoutSec,
      sendScreenshot:form.sendScreenshot,
      systemPrompt:form.systemPrompt,
      agentAutoStart:form.agentAutoStart,
    });
    form.apiKey='';
    form.clearApiKey=false;
    statusText.value=tr('ai-assistant.config_saved');
  }catch(err){
    statusError.value=true;
    statusText.value=err instanceof Error?err.message:String(err);
  }finally{
    saving.value=false;
  }
}

async function handleTest(){
  testing.value=true;
  statusText.value='';
  statusError.value=false;
  try{
    const res=await testAiConnection({
      protocol:form.protocol,
      baseUrl:form.baseUrl,
      model:form.model,
      apiKey:form.apiKey||undefined,
      timeoutSec:form.timeoutSec,
    });
    statusText.value=`${tr('ai-assistant.test_ok')} (${res.model}): ${res.replyPreview}`;
  }catch(err){
    statusError.value=true;
    statusText.value=err instanceof Error?err.message:String(err);
  }finally{
    testing.value=false;
  }
}

async function handleCopySnippet(){
  if(!activeSnippet.value)return;
  try{
    await copyText(activeSnippet.value);
    copiedNotice.value=true;
    setTimeout(()=>{copiedNotice.value=false;},1800);
  }catch(err){
    statusError.value=true;
    statusText.value=err instanceof Error?err.message:String(err);
  }
}
</script>

<template>
<div class="ptb-ai-conn" data-ptb-ai-root data-ai-protected="true">
  <div class="ptb-ai-master-card">
    <button
      type="button"
      role="switch"
      class="ptb-ai-master-switch"
      :class="{on:aiState.config.aiEnabled}"
      :aria-checked="aiState.config.aiEnabled"
      :aria-label="tr('ai-assistant.master_switch_label')"
      :disabled="!aiState.config.isConfigured"
      @click="toggleMasterSwitch"
    >
      <span class="ptb-ai-master-knob"/>
      <span>{{aiState.config.aiEnabled?tr('ai-assistant.master_on'):tr('ai-assistant.master_off')}}</span>
    </button>
    <div class="ptb-ai-bulb-row">
      <span class="ptb-ai-bulb" :class="bulbClass" aria-hidden="true"/>
      <span class="ptb-ai-bulb-msg">{{healthStatusText}}</span>
      <button type="button" class="ptb-ai-recheck-btn" :title="tr('ai-assistant.recheck_connection')" :disabled="aiState.health.state==='checking'" @click="checkAiConnection">↻</button>
    </div>
  </div>

  <div class="ptb-ai-mode-tabs" role="tablist" :aria-label="tr('ai-assistant.connection_mode')">
    <button
      type="button"
      role="tab"
      :aria-selected="aiState.config.connectionMode==='api'"
      :class="{active:aiState.config.connectionMode==='api'}"
      @click="setMode('api')"
    >{{tr('ai-assistant.mode_api')}}</button>
    <button
      type="button"
      role="tab"
      :aria-selected="aiState.config.connectionMode==='agent'"
      :class="{active:aiState.config.connectionMode==='agent'}"
      @click="setMode('agent')"
    >{{tr('ai-assistant.mode_agent')}}</button>
  </div>

  <div v-if="!aiState.desktopAvailable" class="ptb-ai-banner warn" role="status">
    {{tr('ai-assistant.desktop_required')}}
  </div>

  <div v-if="aiState.config.connectionMode==='api'" class="ptb-ai-form">
    <p class="ptb-ai-hint">{{tr('ai-assistant.api_mode_desc')}}</p>
    <div class="ptb-ai-grid">
      <label class="ptb-ai-field">
        <span>{{tr('ai-assistant.provider_preset')}}</span>
        <select :value="form.preset" @change="applyPreset(($event.target as HTMLSelectElement).value)">
          <option v-for="p in aiState.config.presets" :key="p.id" :value="p.id">{{p.id}}</option>
          <option value="custom">{{tr('ai-assistant.preset_custom')}}</option>
        </select>
      </label>

      <label class="ptb-ai-field">
        <span>{{tr('ai-assistant.protocol')}}</span>
        <select v-model="form.protocol">
          <option value="openai_compatible">OpenAI Compatible</option>
          <option value="anthropic">Anthropic Claude</option>
          <option value="gemini">Google Gemini</option>
        </select>
      </label>

      <label class="ptb-ai-field wide">
        <span>{{tr('ai-assistant.base_url')}}</span>
        <input v-model="form.baseUrl" type="url" placeholder="https://api.deepseek.com/v1"/>
      </label>

      <label class="ptb-ai-field">
        <span>{{tr('ai-assistant.model')}}</span>
        <input v-model="form.model" type="text" placeholder="deepseek-chat"/>
      </label>

      <label class="ptb-ai-field">
        <span>
          {{tr('ai-assistant.api_key')}}
          <small v-if="aiState.config.hasApiKey" class="ptb-ai-mask">{{aiState.config.apiKeyMask}}</small>
        </span>
        <input v-model="form.apiKey" type="password" autocomplete="off" :placeholder="aiState.config.hasApiKey?tr('ai-assistant.api_key_saved_placeholder'):tr('ai-assistant.api_key_placeholder')"/>
      </label>

      <label class="ptb-ai-field">
        <span>{{tr('ai-assistant.temperature')}}</span>
        <input v-model.number="form.temperature" type="number" min="0" max="2" step="0.1"/>
      </label>

      <label class="ptb-ai-field">
        <span>{{tr('ai-assistant.max_tokens')}}</span>
        <input v-model.number="form.maxTokens" type="number" min="128" max="32768" step="128"/>
      </label>
    </div>

    <label class="ptb-ai-check">
      <input v-model="form.sendScreenshot" type="checkbox"/>
      <span>{{tr('ai-assistant.attach_screenshot')}}</span>
    </label>

    <label class="ptb-ai-field wide">
      <span>{{tr('ai-assistant.custom_system_prompt')}}</span>
      <textarea v-model="form.systemPrompt" rows="2" :placeholder="tr('ai-assistant.custom_prompt_placeholder')"/>
    </label>

    <div class="ptb-ai-actions">
      <button type="button" class="primary" :disabled="saving" @click="handleSave">{{saving?tr('ai-assistant.saving'):tr('ai-assistant.save_config')}}</button>
      <button type="button" :disabled="testing" @click="handleTest">{{testing?tr('ai-assistant.testing'):tr('ai-assistant.test_connection')}}</button>
      <button v-if="aiState.config.hasApiKey" type="button" @click="form.clearApiKey=true;void handleSave()">{{tr('ai-assistant.clear_api_key')}}</button>
    </div>
  </div>

  <div v-else class="ptb-ai-form">
    <p class="ptb-ai-hint">{{tr('ai-assistant.agent_mode_desc')}}</p>
    <div class="ptb-ai-agent-status">
      <span class="ptb-ai-badge" :class="{ok:aiState.agent.running}">
        {{aiState.agent.running?tr('ai-assistant.bridge_running',{port:aiState.agent.port}):tr('ai-assistant.bridge_stopped')}}
      </span>
      <button v-if="!aiState.agent.running" type="button" class="primary" @click="startAgentBridge">{{tr('ai-assistant.start_bridge')}}</button>
      <button v-else type="button" @click="stopAgentBridge">{{tr('ai-assistant.stop_bridge')}}</button>
      <button v-if="aiState.agent.running" type="button" @click="rotateAgentToken">{{tr('ai-assistant.rotate_token')}}</button>
    </div>

    <div class="ptb-ai-kv" v-if="aiState.agent.running">
      <div><strong>Base URL</strong><code>{{aiState.agent.baseUrl}}</code></div>
      <div><strong>MCP URL</strong><code>{{aiState.agent.mcpUrl}}</code></div>
      <div><strong>Discovery</strong><code>{{aiState.agent.discoveryPath}}</code></div>
    </div>

    <label class="ptb-ai-check">
      <input v-model="form.sendScreenshot" type="checkbox" @change="handleSave"/>
      <span>{{tr('ai-assistant.attach_screenshot')}}</span>
    </label>

    <div class="ptb-ai-snippet-box">
      <div class="ptb-ai-snippet-head">
        <div class="ptb-ai-snippet-tabs">
          <button type="button" :class="{active:snippetTab==='prompt'}" @click="snippetTab='prompt'">{{tr('ai-assistant.snippet_universal')}}</button>
          <button type="button" :class="{active:snippetTab==='mcp'}" @click="snippetTab='mcp'">{{tr('ai-assistant.snippet_mcp')}}</button>
          <button type="button" :class="{active:snippetTab==='python'}" @click="snippetTab='python'">{{tr('ai-assistant.snippet_python')}}</button>
        </div>
        <button type="button" class="primary" @click="handleCopySnippet">
          {{copiedNotice?tr('ai-assistant.copied'):tr('ai-assistant.copy_code')}}
        </button>
      </div>
      <textarea class="ptb-ai-code" :value="activeSnippet" readonly rows="7"/>
    </div>
  </div>

  <p v-if="statusText" class="ptb-ai-banner" :class="{error:statusError}" role="status">{{statusText}}</p>
</div>
</template>

<style scoped>
.ptb-ai-conn{display:flex;flex-direction:column;gap:10px;font-size:.9rem}
.ptb-ai-master-card{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:var(--app)}
.ptb-ai-master-switch{display:inline-flex;align-items:center;gap:7px;padding:4px 12px 4px 5px;border:1px solid var(--border);border-radius:999px;background:var(--panel);color:var(--muted);cursor:pointer;font-size:.8rem;font-weight:600;transition:all .15s ease}
.ptb-ai-master-switch.on{border-color:#16a34a;background:rgba(22,163,74,.12);color:#15803d}
.ptb-ai-master-switch:disabled{opacity:.55;cursor:not-allowed}
.ptb-ai-master-knob{width:14px;height:14px;border-radius:999px;background:var(--muted)}
.ptb-ai-master-switch.on .ptb-ai-master-knob{background:#22c55e}
.ptb-ai-bulb-row{display:flex;align-items:center;gap:7px;min-width:0;flex:1;justify-content:flex-end}
.ptb-ai-bulb{width:11px;height:11px;border-radius:999px;flex:none;display:inline-block}
.ptb-ai-bulb.on{background:#22c55e;box-shadow:0 0 8px rgba(34,197,94,.75)}
.ptb-ai-bulb.off{background:#ef4444;box-shadow:0 0 7px rgba(239,68,68,.65)}
.ptb-ai-bulb.checking{background:#f59e0b;box-shadow:0 0 7px rgba(245,158,11,.7)}
.ptb-ai-bulb-msg{font-size:.8rem;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ptb-ai-recheck-btn{padding:3px 8px;border:1px solid var(--border);border-radius:6px;background:var(--panel);color:var(--text);cursor:pointer;font-size:.8rem}
.ptb-ai-mode-tabs{display:flex;gap:6px;flex-wrap:wrap}
.ptb-ai-mode-tabs button{padding:6px 12px;border:1px solid var(--border);border-radius:8px;background:var(--panel);color:var(--text);cursor:pointer;font-weight:600}
.ptb-ai-mode-tabs button.active{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.ptb-ai-hint{margin:0;color:var(--muted);font-size:.84rem;line-height:1.45}
.ptb-ai-form{display:flex;flex-direction:column;gap:10px}
.ptb-ai-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.ptb-ai-field{display:flex;flex-direction:column;gap:4px;font-size:.82rem}
.ptb-ai-field.wide{grid-column:1 / -1}
.ptb-ai-field input,.ptb-ai-field select,.ptb-ai-field textarea{padding:6px 8px;border:1px solid var(--border);border-radius:6px;background:var(--app);color:var(--text);font:inherit}
.ptb-ai-mask{margin-left:6px;padding:1px 6px;border-radius:999px;background:var(--selected);color:var(--accent);font-family:monospace}
.ptb-ai-check{display:flex;align-items:center;gap:8px;font-size:.84rem;cursor:pointer}
.ptb-ai-actions{display:flex;gap:8px;flex-wrap:wrap}
.ptb-ai-actions button,.ptb-ai-agent-status button,.ptb-ai-snippet-head button{padding:6px 11px;border:1px solid var(--border);border-radius:6px;background:var(--panel);color:var(--text);cursor:pointer;font-size:.82rem}
.ptb-ai-actions button.primary,.ptb-ai-agent-status button.primary,.ptb-ai-snippet-head button.primary{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.ptb-ai-agent-status{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.ptb-ai-badge{padding:4px 10px;border-radius:999px;border:1px solid var(--border);background:var(--app);font-size:.8rem;color:var(--muted)}
.ptb-ai-badge.ok{border-color:var(--success,#2b8a3e);color:var(--success,#2b8a3e);font-weight:600}
.ptb-ai-kv{display:flex;flex-direction:column;gap:4px;padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:var(--app);font-size:.78rem}
.ptb-ai-kv div{display:flex;gap:8px;align-items:center;overflow:hidden}
.ptb-ai-kv strong{min-width:74px;color:var(--muted)}
.ptb-ai-kv code{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ptb-ai-snippet-box{display:flex;flex-direction:column;gap:6px}
.ptb-ai-snippet-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.ptb-ai-snippet-tabs{display:flex;gap:4px}
.ptb-ai-snippet-tabs button.active{background:var(--selected);border-color:var(--accent);color:var(--accent);font-weight:600}
.ptb-ai-code{width:100%;box-sizing:border-box;padding:8px;border:1px solid var(--border);border-radius:8px;background:var(--app);color:var(--text);font-family:Consolas,monospace;font-size:.78rem;line-height:1.4;resize:vertical}
.ptb-ai-banner{margin:0;padding:8px 10px;border:1px solid var(--border);border-radius:6px;background:var(--app);font-size:.82rem}
.ptb-ai-banner.error{border-color:var(--danger,#b63838);color:var(--danger,#b63838)}
.ptb-ai-banner.warn{border-color:var(--warning,#c97a00);color:var(--warning,#c97a00)}
</style>
