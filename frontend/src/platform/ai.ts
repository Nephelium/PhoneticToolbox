import type {
  AiAgentActionEvent,
  AiAgentReplyEvent,
  AiAgentStatus,
  AiChatTurnResponse,
  AiConnectionHealth,
  AiContextSnapshot,
  AiPermissionMode,
  AiStatePayload,
} from '../ai/types.ts';

export interface AiChannel {
  request:(id:string,payload:string)=>void;
  setPermissionMode?:(mode:string)=>void;
  resolveAction?:(actionId:string,body:string)=>void;
  ready:{connect:(fn:(id:string,payload:string)=>void)=>void;disconnect?:(fn:(id:string,payload:string)=>void)=>void};
  event?:{connect:(fn:(eventType:string,payload:string)=>void)=>void;disconnect?:(fn:(eventType:string,payload:string)=>void)=>void};
}

export type AiChannelEvent =
  | {type:'agent_reply';payload:AiAgentReplyEvent}
  | {type:'action_request';payload:AiAgentActionEvent}
  | {type:'permission_changed';payload:{permissionMode:AiPermissionMode}}
  | {type:'agent_connection_changed';payload:AiAgentStatus}
  | {type:'ai_enabled_changed';payload:{aiEnabled:boolean}};

let channel:AiChannel|undefined;
let sequence=0;
const jobs=new Map<string,{resolve:(value:any)=>void;reject:(err:Error)=>void;timer:ReturnType<typeof setTimeout>}>();
const listeners=new Set<(evt:AiChannelEvent)=>void>();

function onReady(id:string,raw:string){
  const job=jobs.get(id);
  if(!job)return;
  jobs.delete(id);
  clearTimeout(job.timer);
  try{
    const parsed=JSON.parse(raw);
    if(parsed?.ok)job.resolve(parsed.data);
    else job.reject(new Error(String(parsed?.error||'AI bridge request failed')));
  }catch(err){
    job.reject(err instanceof Error?err:new Error('Malformed AI bridge response'));
  }
}

function onEvent(eventType:string,raw:string){
  try{
    const payload=JSON.parse(raw||'{}');
    if(
      eventType==='agent_reply'
      ||eventType==='action_request'
      ||eventType==='permission_changed'
      ||eventType==='agent_connection_changed'
      ||eventType==='ai_enabled_changed'
    ){
      const evt={type:eventType,payload} as AiChannelEvent;
      for(const fn of listeners)fn(evt);
    }
  }catch{
    // Ignore malformed event notifications.
  }
}

export function installAiChannel(next:AiChannel|undefined){
  channel?.ready.disconnect?.(onReady);
  channel?.event?.disconnect?.(onEvent);
  for(const job of jobs.values()){
    clearTimeout(job.timer);
    job.reject(new Error('AI bridge disconnected'));
  }
  jobs.clear();
  channel=next;
  channel?.ready.connect(onReady);
  channel?.event?.connect(onEvent);
}

export function isDesktopAiAvailable():boolean {
  return Boolean(channel);
}

export function onAiChannelEvent(listener:(evt:AiChannelEvent)=>void):()=>void {
  listeners.add(listener);
  return ()=>listeners.delete(listener);
}

export function syncDesktopPermissionMode(mode:AiPermissionMode):void {
  try{
    channel?.setPermissionMode?.(mode);
  }catch{
    // Ignore when running outside desktop shell.
  }
}

export function resolveDesktopAgentAction(actionId:string,result:Record<string,unknown>):void {
  try{
    channel?.resolveAction?.(actionId,JSON.stringify(result));
  }catch{
    // Ignore when running outside desktop shell.
  }
}

function callDesktopAi<T>(action:string,args:Record<string,unknown>={},timeoutMs=90000):Promise<T>{
  const current=channel;
  if(!current)return Promise.reject(new Error('DESKTOP_AI_UNAVAILABLE'));
  const id=`ai_${++sequence}`;
  return new Promise<T>((resolve,reject)=>{
    const timer=setTimeout(()=>{
      jobs.delete(id);
      reject(new Error('AI bridge request timed out'));
    },timeoutMs);
    jobs.set(id,{resolve,reject,timer});
    try{
      current.request(id,JSON.stringify({action,args}));
    }catch(err){
      jobs.delete(id);
      clearTimeout(timer);
      reject(err instanceof Error?err:new Error('Failed to dispatch AI request'));
    }
  });
}

export const desktopAiPort={
  getState(locale:string):Promise<AiStatePayload>{
    return callDesktopAi<AiStatePayload>('getState',{locale},15000);
  },
  saveConfig(patch:Record<string,unknown>):Promise<AiStatePayload>{
    return callDesktopAi<AiStatePayload>('saveConfig',patch,15000);
  },
  setAiEnabled(enabled:boolean,locale:string):Promise<AiStatePayload>{
    return callDesktopAi<AiStatePayload>('setAiEnabled',{enabled,locale},15000);
  },
  checkConnection(locale:string):Promise<Omit<AiConnectionHealth,'checkedAt'>>{
    return callDesktopAi<Omit<AiConnectionHealth,'checkedAt'>>('checkConnection',{locale},20000);
  },
  testConnection(config?:Record<string,unknown>):Promise<{ok:boolean;protocol:string;model:string;replyPreview:string}> {
    return callDesktopAi('testConnection',config?{config}:{},45000);
  },
  chatTurn(payload:{
    messages:Array<Record<string,unknown>>;
    context:AiContextSnapshot;
    includeScreenshot?:boolean;
    screenshotDataUrl?:string;
  }):Promise<AiChatTurnResponse>{
    return callDesktopAi<AiChatTurnResponse>('chatTurn',payload as unknown as Record<string,unknown>,120000);
  },
  startAgentBridge(locale:string,port?:number):Promise<AiStatePayload>{
    return callDesktopAi<AiStatePayload>('startAgentBridge',port!==undefined?{locale,port}:{locale},15000);
  },
  stopAgentBridge(locale:string):Promise<AiStatePayload>{
    return callDesktopAi<AiStatePayload>('stopAgentBridge',{locale},15000);
  },
  rotateAgentToken(locale:string):Promise<AiStatePayload>{
    return callDesktopAi<AiStatePayload>('rotateAgentToken',{locale},15000);
  },
  getAgentSnippets(locale:string):Promise<AiAgentStatus>{
    return callDesktopAi<AiAgentStatus>('getAgentSnippets',{locale},15000);
  },
  updateContext(context:AiContextSnapshot,screenshotDataUrl?:string):Promise<{ok:boolean}>{
    return callDesktopAi<{ok:boolean}>('updateContext',{context,screenshotDataUrl:screenshotDataUrl||''},10000);
  },
  enqueueAgentPrompt(payload:{
    prompt:string;
    context:AiContextSnapshot;
    includeScreenshot?:boolean;
    screenshotDataUrl?:string;
  }):Promise<{id:string;createdAt:string;hasScreenshot:boolean}>{
    return callDesktopAi('enqueueAgentPrompt',payload as unknown as Record<string,unknown>,15000);
  },
  captureScreenshot():Promise<{dataUrl?:string;width?:number;height?:number}>{
    return callDesktopAi('captureScreenshot',{},10000);
  },
};
