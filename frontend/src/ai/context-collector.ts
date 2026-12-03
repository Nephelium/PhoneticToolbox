import type {
  AiContextSnapshot,
  AiControlDescriptor,
  AiModuleContext,
  AiPermissionMode,
} from './types.ts';

type ModuleContextProvider=()=>Partial<AiModuleContext>|null;
type AppStateProvider=()=>{
  activeId:string;
  activeTitle:string;
  activeTabId?:string;
  openTabs:Array<{id:string;title:string}>;
  theme:string;
  palette:string;
  locale:string;
  permissionMode:AiPermissionMode;
  diagnostics:string[];
};

const moduleProviders=new Map<string,ModuleContextProvider>();
let appStateProvider:AppStateProvider=()=>({
  activeId:'home',
  activeTitle:'Home',
  activeTabId:'',
  openTabs:[],
  theme:'light',
  palette:'slate',
  locale:'zh-CN',
  permissionMode:'analyze_only',
  diagnostics:[],
});

let generatedControlSeq=0;

export function registerAiContextProvider(moduleId:string,provider:ModuleContextProvider):()=>void {
  moduleProviders.set(moduleId,provider);
  return ()=>{
    if(moduleProviders.get(moduleId)===provider){
      moduleProviders.delete(moduleId);
    }
  };
}

export function setAppStateProvider(provider:AppStateProvider):void {
  appStateProvider=provider;
}

export function isProtectedAiElement(el:Element|null|undefined):boolean {
  if(!el||typeof el.closest!=='function')return false;
  return Boolean(el.closest('[data-ptb-ai-root],[data-ai-protected="true"]'));
}

function isElementVisible(el:Element):boolean {
  const htmlEl=el as HTMLElement;
  if(htmlEl.hidden)return false;
  if(typeof window!=='undefined'&&typeof window.getComputedStyle==='function'){
    const style=window.getComputedStyle(htmlEl);
    if(style.display==='none'||style.visibility==='hidden'||style.opacity==='0')return false;
  }
  if(typeof htmlEl.getClientRects==='function'){
    const rects=htmlEl.getClientRects();
    if(rects.length===0)return false;
  }
  return true;
}

function resolveElementLabel(el:Element):string {
  const htmlEl=el as HTMLElement;
  const aria=el.getAttribute('aria-label');
  if(aria?.trim())return aria.trim();
  const labelledBy=el.getAttribute('aria-labelledby');
  if(labelledBy&&typeof document!=='undefined'){
    const labelText=labelledBy
      .split(/\s+/)
      .map(id=>document.getElementById(id)?.textContent?.trim()||'')
      .filter(Boolean)
      .join(' ');
    if(labelText)return labelText;
  }
  if(el instanceof HTMLElement&&el.id&&typeof document!=='undefined'){
    const matching=document.querySelector(`label[for="${CSS?.escape?CSS.escape(el.id):el.id}"]`);
    const txt=matching?.textContent?.trim();
    if(txt)return txt;
  }
  const parentLabel=el.closest('label');
  if(parentLabel){
    const txt=(parentLabel.textContent||'').replace(/\s+/g,' ').trim();
    if(txt)return txt.slice(0,80);
  }
  const titleAttr=el.getAttribute('title');
  if(titleAttr?.trim())return titleAttr.trim();
  const placeholder=el.getAttribute('placeholder');
  if(placeholder?.trim())return placeholder.trim();
  const text=(htmlEl.textContent||'').replace(/\s+/g,' ').trim();
  if(text)return text.slice(0,80);
  return el.getAttribute('name')||el.id||el.tagName.toLowerCase();
}

export function ensureControlId(el:Element):string {
  const existing=el.getAttribute('data-ptb-control-id');
  if(existing)return existing;
  const idAttr=el.getAttribute('id')?.trim();
  const nextId=idAttr?`dom:${idAttr}`:`ctrl_${++generatedControlSeq}`;
  el.setAttribute('data-ptb-control-id',nextId);
  return nextId;
}

export function findControlElement(controlId?:string,label?:string):HTMLElement|null {
  if(typeof document==='undefined')return null;
  if(controlId){
    const byAttr=document.querySelector(`[data-ptb-control-id="${controlId.replace(/"/g,'\\"')}"]`);
    if(byAttr instanceof HTMLElement&&!isProtectedAiElement(byAttr))return byAttr;
    if(controlId.startsWith('dom:')){
      const rawId=controlId.slice(4);
      const byId=document.getElementById(rawId);
      if(byId instanceof HTMLElement&&!isProtectedAiElement(byId))return byId;
    }
  }
  if(label){
    const needle=label.trim().toLowerCase();
    const candidates=Array.from(document.querySelectorAll('button,a,input,select,textarea,[role="tab"],[role="switch"],[role="button"]'));
    for(const el of candidates){
      if(!(el instanceof HTMLElement)||isProtectedAiElement(el)||!isElementVisible(el))continue;
      const text=resolveElementLabel(el).toLowerCase();
      if(text===needle||text.includes(needle))return el;
    }
  }
  return null;
}

export function listVisibleControls(filter='',limit=60):AiControlDescriptor[] {
  if(typeof document==='undefined')return [];
  const root=document.querySelector('main.workspace')||document.querySelector('#app')||document.body;
  if(!root)return [];
  const needle=filter.trim().toLowerCase();
  const nodes=Array.from(root.querySelectorAll('button,input,select,textarea,[role="tab"],[role="switch"],[role="button"],a[href]'));
  const results:AiControlDescriptor[]=[];
  for(const el of nodes){
    if(results.length>=limit)break;
    if(isProtectedAiElement(el)||!isElementVisible(el))continue;
    const tag=el.tagName.toLowerCase();
    const label=resolveElementLabel(el);
    const controlId=ensureControlId(el);
    if(needle&&!label.toLowerCase().includes(needle)&&!controlId.toLowerCase().includes(needle))continue;
    const descriptor:AiControlDescriptor={
      controlId,
      tag,
      label,
      role:el.getAttribute('role')||undefined,
      disabled:(el as HTMLButtonElement).disabled||el.getAttribute('aria-disabled')==='true'||undefined,
    };
    if(el instanceof HTMLInputElement){
      descriptor.type=el.type||'text';
      if(el.type==='checkbox'||el.type==='radio')descriptor.value=el.checked;
      else if(el.type!=='password'&&el.type!=='file')descriptor.value=el.value;
    }else if(el instanceof HTMLSelectElement){
      descriptor.value=el.value;
      descriptor.options=Array.from(el.options).slice(0,20).map(opt=>({value:opt.value,label:opt.text}));
    }else if(el instanceof HTMLTextAreaElement){
      descriptor.value=el.value.slice(0,200);
    }
    results.push(descriptor);
  }
  return results;
}

export function collectActiveContext(includeControls=true):AiContextSnapshot {
  const base=appStateProvider();
  const provider=moduleProviders.get(base.activeId);
  let moduleCtx:Partial<AiModuleContext>|null=null;
  if(provider){
    try{moduleCtx=provider();}catch{moduleCtx=null;}
  }

  let visibleHeadings:string[]=[];
  let visibleTextExcerpt='';
  if(typeof document!=='undefined'){
    const workspace=document.querySelector('main.workspace')||document.body;
    if(workspace){
      visibleHeadings=Array.from(workspace.querySelectorAll('h1,h2,h3'))
        .filter(h=>!isProtectedAiElement(h)&&isElementVisible(h))
        .map(h=>(h.textContent||'').replace(/\s+/g,' ').trim())
        .filter(Boolean)
        .slice(0,12);
      const clone=workspace.cloneNode(true) as HTMLElement;
      clone.querySelectorAll('[data-ptb-ai-root],[data-ai-protected="true"]').forEach(n=>n.remove());
      visibleTextExcerpt=(clone.textContent||'').replace(/\s+/g,' ').trim().slice(0,1500);
    }
  }

  return {
    capturedAt:new Date().toISOString(),
    moduleId:moduleCtx?.moduleId||base.activeId,
    moduleTitle:moduleCtx?.moduleTitle||base.activeTitle,
    activeTabId:base.activeTabId,
    openTabs:base.openTabs,
    theme:base.theme,
    palette:base.palette,
    locale:base.locale,
    permissionMode:base.permissionMode,
    summary:moduleCtx?.summary||'',
    metrics:moduleCtx?.metrics||{},
    params:moduleCtx?.params||{},
    diagnostics:[...(base.diagnostics||[]),...(moduleCtx?.diagnostics||[])].slice(-20),
    visibleHeadings,
    controls:includeControls?listVisibleControls():[],
    visibleTextExcerpt,
  };
}

export function captureCanvasSnapshot():string {
  if(typeof document==='undefined')return '';
  const canvases=Array.from(document.querySelectorAll('canvas'));
  let bestCanvas:HTMLCanvasElement|null=null;
  let bestArea=0;
  for(const canvas of canvases){
    if(isProtectedAiElement(canvas)||!isElementVisible(canvas))continue;
    const area=canvas.width*canvas.height;
    if(canvas.width>=60&&canvas.height>=40&&area>bestArea){
      bestArea=area;
      bestCanvas=canvas;
    }
  }
  if(!bestCanvas)return '';
  try{
    return bestCanvas.toDataURL('image/png');
  }catch{
    return '';
  }
}
