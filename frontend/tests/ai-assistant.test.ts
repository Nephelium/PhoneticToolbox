import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  aiState,
  checkAiConnection,
  clearAiHistory,
  disposeAiStore,
  getHealthStatusText,
  initAiStore,
  isAiBubbleDormant,
  sendAiPrompt,
  setAiEnabled,
  setPermissionMode,
} from '../src/ai/store.ts';
import {installAiChannel,type AiChannel} from '../src/platform/ai.ts';
import {setLocale} from '../src/i18n/index.ts';
import {
  collectActiveContext,
  isProtectedAiElement,
  registerAiContextProvider,
  setAppStateProvider,
} from '../src/ai/context-collector.ts';
import {executeAiAction,MUTATING_AI_ACTIONS,READONLY_AI_ACTIONS,setAppControlCallbacks} from '../src/ai/action-executor.ts';
import {renderAiMarkdown} from '../src/ai/markdown.ts';

test('ai assistant starts locked on LEFT (analyze_only) and blocks all mutating actions',async()=>{
  clearAiHistory();
  setPermissionMode('analyze_only');
  assert.equal(aiState.permissionMode,'analyze_only');

  let called=false;
  setAppControlCallbacks({
    openTarget:()=>{called=true;return {ok:true,message:'opened'};},
    setSetting:()=>{called=true;return {ok:true,message:'updated'};},
    getDiagnostics:()=>['diag: sample ok'],
  });

  for(const action of MUTATING_AI_ACTIONS){
    const res=await executeAiAction(action,{target:'M02',theme:'dark',direction:'down',command:'preset',value:'x'},aiState.permissionMode);
    assert.equal(res.ok,false,`${action} must fail in analyze_only mode`);
    assert.equal(res.error,'takeover_disabled');
  }
  assert.equal(called,false,'callbacks must not be invoked when switch is LEFT');

  for(const ro of READONLY_AI_ACTIONS){
    const res=await executeAiAction(ro,{},aiState.permissionMode);
    assert.equal(res.ok,true,`${ro} must remain permitted in analyze_only mode`);
  }
});

test('sliding switch RIGHT allows takeover actions and sliding LEFT relocks immediately',async()=>{
  let opened='';
  let appliedTheme='';
  setAppControlCallbacks({
    openTarget:target=>{opened=target;return {ok:true,message:`Opened ${target}`};},
    setSetting:args=>{if(args.theme)appliedTheme=args.theme;return {ok:true,message:'Applied setting'};},
    getDiagnostics:()=>[],
  });

  setPermissionMode('takeover');
  assert.equal(aiState.permissionMode,'takeover');

  const navRes=await executeAiAction('navigate_module',{target:'M10'},aiState.permissionMode);
  assert.equal(navRes.ok,true);
  assert.equal(opened,'M10');

  const setRes=await executeAiAction('set_app_setting',{theme:'dark'},aiState.permissionMode);
  assert.equal(setRes.ok,true);
  assert.equal(appliedTheme,'dark');

  setPermissionMode('analyze_only');
  const blockedRes=await executeAiAction('navigate_module',{target:'M01'},aiState.permissionMode);
  assert.equal(blockedRes.ok,false);
  assert.equal(blockedRes.error,'takeover_disabled');
});

test('context collector merges active module state and enforces AI self-protection',()=>{
  setAppStateProvider(()=>({
    activeId:'M04',
    activeTitle:'LPC Spectrum',
    activeTabId:'M04',
    openTabs:[{id:'home',title:'Home'},{id:'M04',title:'LPC Spectrum'}],
    theme:'light',
    palette:'slate',
    locale:'en',
    permissionMode:'analyze_only',
    diagnostics:['warn: test'],
  }));
  const unregister=registerAiContextProvider('M04',()=>({
    moduleId:'M04',
    moduleTitle:'LPC Spectrum',
    summary:'Frame at 0.42s',
    metrics:{f1:520,f2:1480},
    diagnostics:['lpc order 12'],
  }));
  const ctx=collectActiveContext(false);
  unregister();
  assert.equal(ctx.moduleId,'M04');
  assert.equal(ctx.summary,'Frame at 0.42s');
  assert.deepEqual(ctx.metrics,{f1:520,f2:1480});
  assert.deepEqual(ctx.diagnostics,['warn: test','lpc order 12']);

  const protectedStub={closest:(sel:string)=>sel.includes('data-ptb-ai-root')?{}:null} as unknown as Element;
  const normalStub={closest:()=>null} as unknown as Element;
  assert.equal(isProtectedAiElement(protectedStub),true);
  assert.equal(isProtectedAiElement(normalStub),false);
});

test('markdown renderer sanitizes raw HTML and unsafe URLs',()=>{
  const html=renderAiMarkdown('<script>alert(1)</script>\n[bad](javascript:alert(1))\n[good](https://example.com)');
  assert.doesNotMatch(html,/<script>/i);
  assert.doesNotMatch(html,/href=["']?javascript:/i);
  assert.doesNotMatch(html,/<a[^>]*>\s*bad\s*<\/a>/i);
  assert.match(html,/href="https:\/\/example\.com"/);
  assert.match(html,/rel="noopener noreferrer"/);
});

test('ai-assistant i18n keys match across all configured languages',()=>{
  const i18nRoot=path.resolve(import.meta.dirname,'../src/i18n');
  const root=path.join(i18nRoot,'locales');
  const languages=JSON.parse(fs.readFileSync(path.join(i18nRoot,'languages.json'),'utf8')) as Array<{code:string}>;
  const codes=languages.map(row=>row.code);
  const base=JSON.parse(fs.readFileSync(path.join(root,'zh-CN/ai-assistant.json'),'utf8')) as Record<string,string>;
  for(const code of codes){
    const current=JSON.parse(fs.readFileSync(path.join(root,code,'ai-assistant.json'),'utf8')) as Record<string,string>;
    assert.deepEqual(Object.keys(current),Object.keys(base),`Locale ${code} keys must match zh-CN`);
  }
});

test('unconfigured bubble stays collapsed/disabled, manual OFF disconnects, and startup probe updates localized green/red bulb',async()=>{
  clearAiHistory();
  aiState.open=false;
  assert.equal(aiState.config.isConfigured,false);
  assert.equal(aiState.config.aiEnabled,false);
  assert.equal(isAiBubbleDormant(),true);

  const blockedEnable=await setAiEnabled(true);
  assert.equal(blockedEnable,false);
  assert.equal(aiState.config.aiEnabled,false);
  assert.equal(aiState.health.state,'unconfigured');

  let storedEnabled=true;
  let agentRunning=false;
  let healthOk=true;
  const readyListeners=new Set<(id:string,payload:string)=>void>();
  const mockChannel:AiChannel={
    ready:{
      connect:fn=>readyListeners.add(fn),
      disconnect:fn=>readyListeners.delete(fn),
    },
    event:{
      connect:()=>{},
      disconnect:()=>{},
    },
    request(id,raw){
      const parsed=JSON.parse(raw) as {action:string;args:Record<string,unknown>};
      const emit=(ok:boolean,data:unknown,error='')=>{
        const body=JSON.stringify({ok,data,error});
        queueMicrotask(()=>{for(const fn of readyListeners)fn(id,body);});
      };
      const buildState=()=>({
        config:{
          ...aiState.config,
          connectionMode:'api',
          hasApiKey:true,
          isConfigured:true,
          aiEnabled:storedEnabled,
          model:'deepseek-chat',
        },
        permissionMode:aiState.permissionMode,
        agent:{...aiState.agent,running:agentRunning},
      });
      if(parsed.action==='getState'){
        emit(true,buildState());
      }else if(parsed.action==='setAiEnabled'){
        storedEnabled=Boolean(parsed.args.enabled);
        agentRunning=false;
        emit(true,buildState());
      }else if(parsed.action==='checkConnection'){
        if(!storedEnabled){
          emit(true,{state:'disabled',connected:false,mode:'api',error:'ai_disabled'});
        }else if(healthOk){
          emit(true,{state:'connected',connected:true,mode:'api',target:'deepseek-chat',latencyMs:42,error:''});
        }else{
          emit(true,{state:'error',connected:false,mode:'api',target:'deepseek-chat',latencyMs:15,error:'HTTP 401'});
        }
      }else{
        emit(true,{});
      }
    },
  };

  try{
    installAiChannel(mockChannel);
    initAiStore();
    await new Promise(r=>setTimeout(r,30));

    // Startup auto-check turned bulb green and activated configured bubble
    assert.equal(aiState.config.isConfigured,true);
    assert.equal(aiState.config.aiEnabled,true);
    assert.equal(isAiBubbleDormant(),false);
    assert.equal(aiState.health.state,'connected');
    assert.equal(aiState.health.connected,true);
    assert.match(getHealthStatusText(),/deepseek-chat/);

    // Turning AI OFF disconnects immediately, locks takeover, collapses bubble, and blocks prompts
    setPermissionMode('takeover');
    const offOk=await setAiEnabled(false);
    assert.equal(offOk,true);
    assert.equal(aiState.config.aiEnabled,false);
    assert.equal(aiState.permissionMode,'analyze_only');
    assert.equal(isAiBubbleDormant(),true);
    assert.equal(aiState.health.state,'disabled');

    const beforeMsgs=aiState.messages.length;
    await sendAiPrompt('Should be blocked when OFF');
    assert.equal(aiState.messages.length,beforeMsgs+1);
    assert.equal(aiState.messages.at(-1)?.role,'system');

    // Turning AI back ON reconnects and shows red bulb when connectivity fails, with localized text
    healthOk=false;
    await setAiEnabled(true);
    assert.equal(aiState.config.aiEnabled,true);
    assert.equal(aiState.health.connected,false);
    assert.equal(aiState.health.state,'error');

    await setLocale('en');
    assert.match(getHealthStatusText(),/AI disconnected/i);
    await setLocale('zh-CN');
    assert.match(getHealthStatusText(),/未连接 AI/);

    // Redo probe after network recovers -> green bulb again
    healthOk=true;
    const rec=await checkAiConnection();
    assert.equal(rec.connected,true);
    assert.equal(rec.state,'connected');
  }finally{
    disposeAiStore();
    installAiChannel(undefined);
    await setLocale('zh-CN');
  }
});
