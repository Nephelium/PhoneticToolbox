import {
  collectActiveContext,
  findControlElement,
  isProtectedAiElement,
  listVisibleControls,
} from './context-collector.ts';
import type {AiAppControlCallbacks,AiPermissionMode} from './types.ts';

export const READONLY_AI_ACTIONS=new Set([
  'get_active_context',
  'list_controls',
  'get_diagnostics',
]);

export const MUTATING_AI_ACTIONS=new Set([
  'navigate_module',
  'click_control',
  'set_input_value',
  'set_app_setting',
  'scroll_view',
  'vocal_tract_control',
]);

let appCallbacks:AiAppControlCallbacks={
  openTarget:target=>({ok:false,message:`Navigation callback unavailable for target: ${target}`}),
  setSetting:()=>({ok:false,message:'Setting callback unavailable.'}),
  getDiagnostics:()=>[],
};

export function setAppControlCallbacks(next:AiAppControlCallbacks):void {
  appCallbacks=next;
}

function pulseElement(el:HTMLElement|null):void {
  if(!el||typeof el.classList==='undefined')return;
  el.classList.remove('ptb-ai-action-pulse');
  void el.offsetWidth;
  el.classList.add('ptb-ai-action-pulse');
  setTimeout(()=>el.classList.remove('ptb-ai-action-pulse'),950);
}

export async function executeAiAction(
  name:string,
  args:Record<string,unknown>={},
  permissionMode:AiPermissionMode='analyze_only',
):Promise<{ok:boolean;error?:string;message:string;data?:unknown}>{
  const actionName=String(name||'').trim();
  const isMutating=MUTATING_AI_ACTIONS.has(actionName);
  const isReadOnly=READONLY_AI_ACTIONS.has(actionName);

  if(!isMutating&&!isReadOnly){
    return {ok:false,error:'unknown_action',message:`Unknown action: ${actionName}`};
  }

  // Hard invariant: LEFT (analyze_only) blocks every mutating software operation.
  if(isMutating&&permissionMode!=='takeover'){
    return {
      ok:false,
      error:'takeover_disabled',
      message:'Permission switch is on the LEFT (analyze_only). Slide the switch RIGHT before modifying the software.',
    };
  }

  if(actionName==='get_active_context'){
    const includeControls=args.includeControls!==false;
    const ctx=collectActiveContext(includeControls);
    return {ok:true,message:`Captured context for ${ctx.moduleId} (${ctx.moduleTitle}).`,data:ctx};
  }

  if(actionName==='list_controls'){
    const filter=typeof args.filter==='string'?args.filter:'';
    const controls=listVisibleControls(filter);
    return {ok:true,message:`Found ${controls.length} visible controls.`,data:{controls}};
  }

  if(actionName==='get_diagnostics'){
    const diagnostics=appCallbacks.getDiagnostics();
    return {ok:true,message:`Retrieved ${diagnostics.length} diagnostic entries.`,data:{diagnostics}};
  }

  if(actionName==='navigate_module'){
    const target=String(args.target||'').trim();
    if(!target)return {ok:false,error:'invalid_arguments',message:'Missing target module id.'};
    const res=await appCallbacks.openTarget(target);
    return {ok:res.ok,error:res.ok?undefined:'navigation_failed',message:res.message};
  }

  if(actionName==='set_app_setting'){
    const res=await appCallbacks.setSetting({
      theme:typeof args.theme==='string'?args.theme:undefined,
      palette:typeof args.palette==='string'?args.palette:undefined,
      locale:typeof args.locale==='string'?args.locale:undefined,
      settingsSection:typeof args.settingsSection==='string'?args.settingsSection:undefined,
    });
    return {ok:res.ok,error:res.ok?undefined:'setting_failed',message:res.message};
  }

  if(actionName==='scroll_view'){
    if(typeof document==='undefined')return {ok:false,error:'dom_unavailable',message:'DOM unavailable.'};
    const target=document.querySelector('main.workspace')||document.documentElement;
    if(!(target instanceof HTMLElement))return {ok:false,error:'workspace_not_found',message:'Workspace container not found.'};
    const dir=String(args.direction||'down');
    const px=typeof args.pixels==='number'?args.pixels:320;
    if(dir==='top')target.scrollTo({top:0,behavior:'smooth'});
    else if(dir==='bottom')target.scrollTo({top:target.scrollHeight,behavior:'smooth'});
    else if(dir==='up')target.scrollBy({top:-Math.abs(px),behavior:'smooth'});
    else target.scrollBy({top:Math.abs(px),behavior:'smooth'});
    return {ok:true,message:`Scrolled workspace (${dir}).`};
  }

  if(actionName==='click_control'){
    const el=findControlElement(
      typeof args.controlId==='string'?args.controlId:undefined,
      typeof args.label==='string'?args.label:undefined,
    );
    if(!el)return {ok:false,error:'control_not_found',message:'Target control was not found on the active screen.'};
    if(isProtectedAiElement(el))return {ok:false,error:'protected_element',message:'AI assistant controls are protected.'};
    pulseElement(el);
    el.click();
    return {ok:true,message:`Clicked control: ${el.getAttribute('aria-label')||el.textContent?.trim()||el.tagName}`};
  }

  if(actionName==='set_input_value'){
    const el=findControlElement(
      typeof args.controlId==='string'?args.controlId:undefined,
      typeof args.label==='string'?args.label:undefined,
    );
    if(!el)return {ok:false,error:'control_not_found',message:'Target input control was not found on the active screen.'};
    if(isProtectedAiElement(el))return {ok:false,error:'protected_element',message:'AI assistant controls are protected.'};
    if(el instanceof HTMLInputElement&&(el.type==='checkbox'||el.type==='radio')){
      const boolVal=typeof args.value==='boolean'?args.value:String(args.value).toLowerCase()==='true';
      el.checked=boolVal;
      el.dispatchEvent(new Event('change',{bubbles:true}));
      pulseElement(el);
      return {ok:true,message:`Updated ${el.type} to ${String(boolVal)}.`};
    }
    if(el instanceof HTMLInputElement||el instanceof HTMLTextAreaElement||el instanceof HTMLSelectElement){
      const strVal=String(args.value??'');
      el.value=strVal;
      el.dispatchEvent(new Event('input',{bubbles:true}));
      el.dispatchEvent(new Event('change',{bubbles:true}));
      pulseElement(el);
      return {ok:true,message:`Updated value to ${strVal}.`};
    }
    return {ok:false,error:'unsupported_control',message:'Target element does not accept input values.'};
  }

  if(actionName==='vocal_tract_control'){
    const nav=await appCallbacks.openTarget('M10');
    if(!nav.ok)return {ok:false,error:'navigation_failed',message:nav.message};
    const target=typeof args.target==='string'?args.target:'';
    if(target){
      const el=findControlElement(undefined,target);
      if(el&&!isProtectedAiElement(el)){
        if(args.value!==undefined&&(el instanceof HTMLInputElement||el instanceof HTMLSelectElement)){
          el.value=String(args.value);
          el.dispatchEvent(new Event('input',{bubbles:true}));
          el.dispatchEvent(new Event('change',{bubbles:true}));
        }else{
          el.click();
        }
        pulseElement(el);
        return {ok:true,message:`Executed M10 vocal tract command (${args.command}) on ${target}.`};
      }
    }
    return {ok:true,message:`Opened M10 vocal tract (${String(args.command||'')}).`};
  }

  return {ok:false,error:'unhandled_action',message:`Unhandled action: ${actionName}`};
}
