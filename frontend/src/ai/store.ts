import {reactive} from 'vue';
import {
  desktopAiPort,
  isDesktopAiAvailable,
  onAiChannelEvent,
  resolveDesktopAgentAction,
  syncDesktopPermissionMode,
} from '../platform/ai.ts';
import {locale,tr} from '../i18n/index.ts';
import {executeAiAction} from './action-executor.ts';
import {captureCanvasSnapshot,collectActiveContext} from './context-collector.ts';
import type {
  AiActionLogEntry,
  AiAgentStatus,
  AiChatMessage,
  AiPermissionMode,
  AiPublicConfig,
} from './types.ts';

const DEFAULT_CONFIG:AiPublicConfig={
  connectionMode:'api',
  preset:'deepseek',
  protocol:'openai_compatible',
  baseUrl:'https://api.deepseek.com/v1',
  model:'deepseek-chat',
  hasApiKey:false,
  apiKeyMask:'',
  temperature:0.3,
  maxTokens:2048,
  systemPrompt:'',
  sendScreenshot:true,
  timeoutSec:60,
  agentAutoStart:true,
  agentPreferredPort:0,
  presets:[],
};

const DEFAULT_AGENT:AiAgentStatus={
  running:false,
  port:0,
  baseUrl:'',
  mcpUrl:'',
  token:'',
  discoveryPath:'',
  permissionMode:'analyze_only',
  startedAt:'',
  unreadInboxCount:0,
  inboxCount:0,
  universalPrompt:'',
  mcpConfig:'',
  pythonOneLiner:'',
};

const MAX_TOOL_STEPS=8;
let msgSeq=0;
let initialized=false;
let unsubscribeChannel:(()=>void)|null=null;

export const aiState=reactive({
  open:false,
  settingsVisible:false,
  busy:false,
  activeRunId:0,
  permissionMode:'analyze_only' as AiPermissionMode,
  config:{...DEFAULT_CONFIG} as AiPublicConfig,
  agent:{...DEFAULT_AGENT} as AiAgentStatus,
  messages:[] as AiChatMessage[],
  lastError:'',
  desktopAvailable:false,
});

function nextId(prefix:string):string {
  return `${prefix}_${Date.now()}_${++msgSeq}`;
}

function appendSystemNotice(text:string,error=false){
  aiState.messages.push({
    id:nextId('sys'),
    role:'system',
    text,
    createdAt:Date.now(),
    error,
  });
}

function resolveScreenshotDataUrl():Promise<string> {
  const canvasUrl=captureCanvasSnapshot();
  if(!aiState.config.sendScreenshot)return Promise.resolve('');
  if(!isDesktopAiAvailable())return Promise.resolve(canvasUrl);
  return desktopAiPort.captureScreenshot()
    .then(res=>res?.dataUrl||canvasUrl)
    .catch(()=>canvasUrl);
}

export async function refreshAiState():Promise<void> {
  aiState.desktopAvailable=isDesktopAiAvailable();
  if(!aiState.desktopAvailable)return;
  try{
    const res=await desktopAiPort.getState(locale.value);
    aiState.config=res.config;
    aiState.agent=res.agent;
    // Always preserve safety invariant: initial launch starts on LEFT analyze_only unless user explicitly switches.
    syncDesktopPermissionMode(aiState.permissionMode);
    aiState.lastError='';
  }catch(err){
    aiState.lastError=err instanceof Error?err.message:String(err);
  }
}

export function setPermissionMode(mode:AiPermissionMode):void {
  const normalized:AiPermissionMode=mode==='takeover'?'takeover':'analyze_only';
  if(aiState.permissionMode===normalized)return;
  aiState.permissionMode=normalized;
  syncDesktopPermissionMode(normalized);
  if(normalized==='analyze_only'){
    aiState.activeRunId+=1;
    aiState.busy=false;
    for(const msg of aiState.messages){
      if(msg.pending)msg.pending=false;
    }
    appendSystemNotice(tr('ai-assistant.notice_switched_left'));
  }else{
    appendSystemNotice(tr('ai-assistant.notice_switched_right'));
  }
  if(isDesktopAiAvailable()){
    const ctx=collectActiveContext(true);
    desktopAiPort.updateContext(ctx).catch(()=>{});
  }
}

export async function saveAiConfig(patch:Record<string,unknown>):Promise<void> {
  if(!isDesktopAiAvailable()){
    Object.assign(aiState.config,patch);
    return;
  }
  const res=await desktopAiPort.saveConfig({...patch,locale:locale.value});
  aiState.config=res.config;
  aiState.agent=res.agent;
}

export async function testAiConnection(override?:Record<string,unknown>):Promise<{ok:boolean;protocol:string;model:string;replyPreview:string}> {
  if(!isDesktopAiAvailable()){
    throw new Error(tr('ai-assistant.desktop_required'));
  }
  return desktopAiPort.testConnection(override);
}

export async function startAgentBridge():Promise<void> {
  if(!isDesktopAiAvailable())return;
  const res=await desktopAiPort.startAgentBridge(locale.value);
  aiState.config=res.config;
  aiState.agent=res.agent;
}

export async function stopAgentBridge():Promise<void> {
  if(!isDesktopAiAvailable())return;
  const res=await desktopAiPort.stopAgentBridge(locale.value);
  aiState.config=res.config;
  aiState.agent=res.agent;
}

export async function rotateAgentToken():Promise<void> {
  if(!isDesktopAiAvailable())return;
  const res=await desktopAiPort.rotateAgentToken(locale.value);
  aiState.config=res.config;
  aiState.agent=res.agent;
}

export function syncCurrentContextToDesktop():void {
  if(!isDesktopAiAvailable()||aiState.config.connectionMode!=='agent'||!aiState.agent.running)return;
  const ctx=collectActiveContext(true);
  desktopAiPort.updateContext(ctx).catch(()=>{});
}

export async function sendAiPrompt(promptText:string,includeScreenshot=aiState.config.sendScreenshot):Promise<void> {
  const text=promptText.trim();
  if(!text)return;
  aiState.lastError='';
  const ctx=collectActiveContext(true);
  const runId=++aiState.activeRunId;
  aiState.busy=true;

  aiState.messages.push({
    id:nextId('usr'),
    role:'user',
    text,
    createdAt:Date.now(),
    source:aiState.config.connectionMode,
    moduleId:ctx.moduleId,
    moduleTitle:ctx.moduleTitle,
    screenshotAttached:includeScreenshot,
  });

  if(!isDesktopAiAvailable()){
    aiState.busy=false;
    appendSystemNotice(tr('ai-assistant.desktop_required'),true);
    return;
  }

  try{
    const shotUrl=includeScreenshot?await resolveScreenshotDataUrl():'';
    if(runId!==aiState.activeRunId)return;

    if(aiState.config.connectionMode==='agent'){
      if(!aiState.agent.running){
        await startAgentBridge();
      }
      const queued=await desktopAiPort.enqueueAgentPrompt({
        prompt:text,
        context:ctx,
        includeScreenshot,
        screenshotDataUrl:shotUrl,
      });
      aiState.messages.push({
        id:nextId('agt_wait'),
        role:'assistant',
        source:'agent',
        text:tr('ai-assistant.agent_prompt_queued',{id:queued.id}),
        createdAt:Date.now(),
        pending:true,
      });
      aiState.busy=false;
      await refreshAiState();
      return;
    }

    // Mode 1: Direct Custom AI API with optional multi-step takeover loop
    const apiMessages:Array<Record<string,unknown>>=aiState.messages
      .filter(m=>m.role==='user'||(m.role==='assistant'&&!m.pending&&!m.error))
      .slice(-12)
      .map(m=>({role:m.role,content:m.text}));

    const assistantMsg:AiChatMessage={
      id:nextId('ast'),
      role:'assistant',
      source:'api',
      text:'',
      createdAt:Date.now(),
      actionLogs:[],
      pending:true,
    };
    aiState.messages.push(assistantMsg);

    for(let step=0;step<MAX_TOOL_STEPS;step++){
      if(runId!==aiState.activeRunId){
        assistantMsg.pending=false;
        return;
      }
      const currentCtx=collectActiveContext(true);
      const turn=await desktopAiPort.chatTurn({
        messages:apiMessages,
        context:currentCtx,
        includeScreenshot:step===0&&includeScreenshot,
        screenshotDataUrl:step===0?shotUrl:'',
      });
      if(runId!==aiState.activeRunId){
        assistantMsg.pending=false;
        return;
      }

      if(turn.text){
        assistantMsg.text=assistantMsg.text?`${assistantMsg.text}\n\n${turn.text}`:turn.text;
      }

      if(!turn.toolCalls||turn.toolCalls.length===0||aiState.permissionMode!=='takeover'){
        break;
      }

      apiMessages.push({
        role:'assistant',
        content:turn.text||'',
        toolCalls:turn.toolCalls,
      });

      for(const call of turn.toolCalls){
        if(runId!==aiState.activeRunId||aiState.permissionMode!=='takeover'){
          const blocked={ok:false,error:'takeover_disabled',message:'Takeover cancelled when switch moved LEFT.'};
          apiMessages.push({role:'tool',toolCallId:call.id,name:call.name,content:JSON.stringify(blocked)});
          assistantMsg.pending=false;
          return;
        }
        const execRes=await executeAiAction(call.name,call.arguments||{},aiState.permissionMode);
        const logEntry:AiActionLogEntry={
          id:call.id,
          source:'api',
          name:call.name,
          arguments:call.arguments||{},
          ok:execRes.ok,
          error:execRes.error,
          message:execRes.message,
          timestamp:Date.now(),
        };
        assistantMsg.actionLogs=[...(assistantMsg.actionLogs||[]),logEntry];
        apiMessages.push({
          role:'tool',
          toolCallId:call.id,
          name:call.name,
          content:JSON.stringify(execRes),
        });
      }
    }
    assistantMsg.pending=false;
    if(!assistantMsg.text){
      assistantMsg.text=tr('ai-assistant.action_completed_no_text');
    }
  }catch(err){
    const msg=err instanceof Error?err.message:String(err);
    aiState.lastError=msg;
    appendSystemNotice(msg,true);
  }finally{
    if(runId===aiState.activeRunId){
      aiState.busy=false;
    }
  }
}

export async function analyzeActiveScreen():Promise<void> {
  const ctx=collectActiveContext(true);
  const prompt=tr('ai-assistant.quick_analyze_prompt',{
    moduleId:ctx.moduleId,
    moduleTitle:ctx.moduleTitle,
  });
  await sendAiPrompt(prompt,aiState.config.sendScreenshot);
}

export function clearAiHistory():void {
  aiState.messages=[];
  aiState.lastError='';
}

export function initAiStore():void {
  if(initialized)return;
  initialized=true;
  syncDesktopPermissionMode('analyze_only');
  unsubscribeChannel=onAiChannelEvent(async evt=>{
    if(evt.type==='permission_changed'){
      aiState.permissionMode=evt.payload.permissionMode==='takeover'?'takeover':'analyze_only';
      return;
    }
    if(evt.type==='agent_reply'){
      for(const msg of aiState.messages){
        if(msg.pending&&msg.source==='agent')msg.pending=false;
      }
      aiState.messages.push({
        id:evt.payload.id||nextId('agt'),
        role:'assistant',
        source:'agent',
        text:evt.payload.markdown,
        createdAt:Date.now(),
      });
      await refreshAiState();
      return;
    }
    if(evt.type==='action_request'){
      const {actionId,name,arguments:args}=evt.payload;
      const result=await executeAiAction(name,args||{},aiState.permissionMode);
      resolveDesktopAgentAction(actionId,result);
      aiState.messages.push({
        id:nextId('act'),
        role:'system',
        text:`[${name}] ${result.message}`,
        createdAt:Date.now(),
        error:!result.ok,
        actionLogs:[{
          id:actionId,
          source:'agent',
          name,
          arguments:args||{},
          ok:result.ok,
          error:result.error,
          message:result.message,
          timestamp:Date.now(),
        }],
      });
    }
  });
  void refreshAiState();
}

export function disposeAiStore():void {
  unsubscribeChannel?.();
  unsubscribeChannel=null;
  initialized=false;
}
