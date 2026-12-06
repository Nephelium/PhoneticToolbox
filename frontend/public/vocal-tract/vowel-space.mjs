import {poseClass} from './coarticulation.js';
import {onLocaleChange,tr} from './i18n.mjs';

const ns='http://www.w3.org/2000/svg',windowMs=10000;
const t=(key,values)=>tr('modules.vocal-tract-frame.vowelSpace.'+key,values);
const symbolOf=name=>name.split('·').at(-1).trim().replace(/^[\[/]|[\]/]$/gu,'').normalize('NFC');

export function vowelReferences(setId,saved,builtins,classes){
  const overwritten=new Set(saved.map(p=>p.name.trim().replace(/^[\[/]|[\]/]$/gu,'').normalize('NFC')));
  const available=setId==='default'?[...builtins.filter(p=>!overwritten.has(p.name.normalize('NFC'))),...saved]:saved;
  const rows=[];
  for(const p of available){
    const kind=poseClass(p,classes);
    if(kind!=='vowel'&&kind!=='approximant')continue;
    const pose={params:p.params,manual_root:p.manual_root??false,lip_width:p.lip_width??1,
      larynx_height:p.larynx_height??0,tongue_shape:p.tongue_shape??[0,0,0,0],lip_shape:p.lip_shape??[0,0,0,0]};
    rows.push({name:p.name,symbol:symbolOf(p.name),kind,pose});
  }
  return rows;
}

export function readPeaks(values){
  if(!Array.isArray(values))return null;
  const [f1,f2]=values;
  return Number.isFinite(f1)&&Number.isFinite(f2)&&f1>0&&f2>f1?{f1,f2}:null;
}
function element(tag,attrs={},text){
  const el=document.createElementNS(ns,tag);
  for(const [key,value] of Object.entries(attrs))el.setAttribute(key,String(value));
  if(text!==undefined)el.textContent=text;
  return el;
}

// Round to a readable Hz grid while keeping every measured point within the view.
export function frequencyAxis(values,kind){
  const isF1=kind==='f1';
  if(!values.length)return isF1?{min:200,max:1000,step:200}:{min:500,max:3000,step:500};
  const low=Math.min(...values),high=Math.max(...values);
  const span=Math.max(high-low,isF1?180:450),mid=(low+high)/2;
  const target=span*1.16/4,magnitude=10**Math.floor(Math.log10(target));
  const step=magnitude*([1,2,2.5,5,10].find(f=>f>=target/magnitude)??10);
  const marginStep=step/4;
  const min=Math.max(Math.min(low,marginStep),Math.floor((mid-span*.58)/marginStep)*marginStep);
  let max=Math.ceil((mid+span*.58)/marginStep)*marginStep;
  if(!isF1&&high<4000&&max>=4000)max=Math.max(high,4000-marginStep);
  if(isF1&&high<=2000)max=Math.min(2000,max);
  return {min,max,step};
}

export function setupVowelSpace({root,speaker,classes,measure}){
  const svg=root.querySelector('svg'),picker=root.querySelector('#vowelPicker'),trigger=root.querySelector('[data-pick-sounds]');
  const status=root.querySelector('[data-status]'),coordinates=root.querySelector('output'),retry=root.querySelector('[data-retry]');
  const grid=element('g',{class:'frequency-grid'}),dots=element('g',{class:'vowel-references'});
  const trail=element('g',{class:'vowel-trail'}),live=element('g',{class:'live-formants'});
  const clip=element('clipPath',{id:'vowel-space-bounds'}),bounds=element('rect'),defs=element('defs');
  clip.append(bounds);defs.append(clip);
  for(const layer of [dots,trail,live])layer.setAttribute('clip-path','url(#vowel-space-bounds)');
  svg.append(defs,grid,dots,trail,live);
  let catalog=[],rows=[],config=null,current=null,currentTime=0,history=[],timer=0;
  let generation=0,running=false,disposed=false,failed=false,coords,graphSignature='';
  let lastSet,optionSymbols='',manualAxes=null,drag=null,lastTap=null;
  const selection=new Map(),cache=new Map();
  const choiceKey=(kind,symbol)=>kind+'|'+symbol;
  const enabled=(kind,symbol)=>selection.get(choiceKey(kind,symbol))??(kind==='vowel');
  function positionPicker(){
    if(!picker.matches(':popover-open'))return;
    const anchor=trigger.getBoundingClientRect(),panel=root.getBoundingClientRect();
    const above=anchor.top-8,below=innerHeight-anchor.bottom-8,openAbove=above>below;
    const width=Math.min(340,panel.width,innerWidth-16);
    Object.assign(picker.style,{width:width+'px',left:Math.max(8,Math.min(anchor.left,innerWidth-width-8))+'px',
      maxHeight:Math.max(32,openAbove?above:below)+'px',top:openAbove?'auto':(anchor.bottom+3)+'px',
      bottom:openAbove?(innerHeight-anchor.top+3)+'px':'auto'});
  }
  const onToggle=()=>{trigger.setAttribute('aria-expanded',String(picker.matches(':popover-open')));positionPicker();};
  picker.addEventListener('toggle',onToggle);
  window.addEventListener('resize',positionPicker);
  document.addEventListener('scroll',positionPicker,true);
  function choices(){
    const groups=['vowel','approximant'].map(kind=>[kind,[...new Set(catalog.filter(p=>p.kind===kind).map(p=>p.symbol))]]);
    const signature=JSON.stringify(groups);
    if(optionSymbols!==signature){
      optionSymbols=signature;picker.replaceChildren();
      for(const [kind,symbols] of groups){
        if(!symbols.length)continue;
        const section=document.createElement('div'),groupLabel=document.createElement('label'),group=document.createElement('input');
        group.type='checkbox';group.dataset.kind=kind;
        const heading=document.createElement('strong');heading.dataset.heading=kind;groupLabel.append(group,heading);section.append(groupLabel);
        group.onchange=()=>{for(const symbol of symbols)selection.set(choiceKey(kind,symbol),group.checked);refresh();};
        const list=document.createElement('div');list.className='sound-options';
        for(const symbol of symbols){
          const label=document.createElement('label'),input=document.createElement('input');
          input.type='checkbox';input.dataset.kind=kind;input.value=symbol;input.dataset.sound=symbol;
          input.onchange=()=>{selection.set(choiceKey(kind,symbol),input.checked);refresh();};
          label.append(input,symbol);list.append(label);
        }
        section.append(list);picker.append(section);
      }
    }
    let total=0;
    for(const section of picker.children){
      const group=section.querySelector('input'),kind=group.dataset.kind,items=[...section.querySelectorAll('[data-sound]')];
      for(const item of items)item.checked=enabled(kind,item.value);
      const count=items.filter(item=>item.checked).length;
      group.checked=count===items.length;group.indeterminate=count>0&&count<items.length;
      section.querySelector('strong').textContent=t(kind);total+=count;
    }
    trigger.textContent=t('select',{n:total})+' ▾';trigger.disabled=!picker.children.length;
  }
  const measured=()=>rows.filter(r=>r.value).map(r=>({...r,...r.value}));
  function referenceMarks(points,x,y,w,h){
    dots.replaceChildren();
    const positions=new Map(),occupied=[];
    for(const p of points){
      const key=p.f1+':'+p.f2;
      if(!positions.has(key))positions.set(key,[]);
      positions.get(key).push(p);
    }
    for(const group of positions.values()){
      const p=group[0],cx=x(p.f2),cy=y(p.f1);
      const names=[...new Set(group.map(row=>row.symbol))].join(' / ');
      const item=element('g',{class:'reference '+(group.some(row=>row.kind==='vowel')?'vowel':'approx'),
        'data-symbol':names,'data-f1':p.f1,'data-f2':p.f2});
      const prefix=p.nasal?'P':'F',frequency=prefix+'1 '+Math.round(p.f1)+' · '+prefix+'2 '+Math.round(p.f2)+' Hz';
      const label=group.map(row=>row.name).join(' / ')+' · '+frequency;
      item.append(element('title',{},label),element('circle',{cx,cy,r:3.1}));
      const width=Math.max(8,[...names].length*7);
      for(const [dx,dy] of [[5,-5],[5,11],[-width-5,-5],[-width-5,11],[4,-17],[4,23]]){
        const a=cx+dx,b=cy+dy;
        if(a<31||a+width>w-2||b<11||b>h-18)continue;
        if(occupied.some(r=>a<r[2]&&a+width>r[0]&&b-10<r[3]&&b+2>r[1]))continue;
        occupied.push([a,b-10,a+width,b+2]);item.append(element('text',{x:a,y:b},names));break;
      }
      dots.append(item);
    }
  }
  function chart(now=performance.now()){
    clearTimeout(timer);timer=0;
    history=history.filter(p=>now-p.time<windowMs);
    if(history.length)timer=setTimeout(()=>chart(),Math.min(160,Math.max(1,windowMs-(now-history[0].time))));
    const w=svg.clientWidth,h=svg.clientHeight;if(w<85||h<60)return;
    const points=measured(),extent=[...points,...history,...(current?[current]:[])];
    const f1=manualAxes?.f1??frequencyAxis(extent.map(p=>p.f1),'f1'),f2=manualAxes?.f2??frequencyAxis(extent.map(p=>p.f2),'f2');
    const signature=JSON.stringify([w,h,f1,f2,generation,rows.filter(r=>r.value!==undefined).length]);
    if(graphSignature!==signature){
      graphSignature=signature;
      const x=f=>32+(f2.max-f)/(f2.max-f2.min)*(w-48),y=f=>18+(f-f1.min)/(f1.max-f1.min)*(h-48);
      coords={x,y,f1,f2,w,h};
      for(const [k,v] of Object.entries({x:27,y:12,width:w-37,height:h-36}))bounds.setAttribute(k,v);
      svg.setAttribute('viewBox',`0 0 ${w} ${h}`);grid.replaceChildren();
      Object.assign(svg.dataset,{f1Min:f1.min,f1Max:f1.max,f2Min:f2.min,f2Max:f2.max});
      grid.append(element('text',{x:2,y:10},'F1 (Hz)'),element('text',{x:w/2,y:h-2,'text-anchor':'middle'},'F2 (Hz)'));
      for(let hz=Math.ceil(f2.min/f2.step)*f2.step;hz<=f2.max;hz+=f2.step){
        const pos=x(hz);
        grid.append(element('line',{x1:pos,y1:y(f1.min),x2:pos,y2:y(f1.max)}),
          element('text',{x:pos,y:h-17,'text-anchor':'middle'},String(hz)));
      }
      for(let hz=Math.ceil(f1.min/f1.step)*f1.step;hz<=f1.max;hz+=f1.step){
        const pos=y(hz);
        grid.append(element('line',{x1:x(f2.max),y1:pos,x2:x(f2.min),y2:pos}),
          element('text',{x:26,y:pos+3,'text-anchor':'end'},String(hz)));
      }
      referenceMarks(points,x,y,w,h);
    }
    const {x,y}=coords;trail.replaceChildren();live.replaceChildren();
    for(let i=0;i<history.length;i++){
      const p=history[i],next=history[i+1]??current,alpha=Math.max(0,1-(now-p.time)/windowMs);
      if(next&&!p.breakAfter)trail.append(element('line',{x1:x(p.f2),y1:y(p.f1),x2:x(next.f2),y2:y(next.f1),opacity:alpha*.72}));
      trail.append(element('circle',{cx:x(p.f2),cy:y(p.f1),r:2,opacity:alpha*.8}));
    }
    if(current)live.append(element('circle',{cx:x(current.f2),cy:y(current.f1),r:4.8,'data-f1':current.f1,'data-f2':current.f2}));
  }
  function viewRange(span,min){
    const low=Math.max(0,min);
    const target=span/4,magnitude=10**Math.floor(Math.log10(target));
    const step=magnitude*([1,2,2.5,5,10].find(f=>f>=target/magnitude)??10);
    return {min:low,max:low+span,step};
  }
  svg.addEventListener('wheel',event=>{
    if(!coords||!event.deltaY)return;
    event.preventDefault();
    const {f1,f2,w,h}=coords,rect=svg.getBoundingClientRect();
    const anchor1=Math.min(1,Math.max(0,(event.clientY-rect.top-18)/(h-48)));
    const anchor2=Math.min(1,Math.max(0,1-(event.clientX-rect.left-32)/(w-48)));
    const delta=event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?h:1);
    const scale=Math.exp(Math.max(-1,Math.min(1,delta*.002)));
    function zoom(axis,anchor){
      const span=axis.max-axis.min,newSpan=Math.max(40,Math.min(32000,span*scale));
      return viewRange(newSpan,axis.min+(span-newSpan)*anchor);
    }
    manualAxes={f1:zoom(f1,anchor1),f2:zoom(f2,anchor2)};chart();
  },{passive:false});
  svg.addEventListener('pointerdown',event=>{
    if(event.button!==0||!coords)return;
    drag={...coords,id:event.pointerId,startX:event.clientX,startY:event.clientY};
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener('pointermove',event=>{
    if(drag?.id!==event.pointerId||Math.hypot(event.clientX-drag.startX,event.clientY-drag.startY)<3)return;
    drag.moved=true;
    const {f1,f2,w,h,startX,startY}=drag,span1=f1.max-f1.min,span2=f2.max-f2.min;
    manualAxes={f1:viewRange(span1,f1.min-(event.clientY-startY)*span1/(h-48)),
      f2:viewRange(span2,f2.min+(event.clientX-startX)*span2/(w-48))};chart();
  });
  // Pointer capture keeps the gesture on the SVG even when the label under it changes.
  svg.addEventListener('pointerup',event=>{
    if(drag?.id!==event.pointerId||drag.moved){lastTap=null;return;}
    const time=performance.now(),x=event.clientX,y=event.clientY;
    if(lastTap&&time-lastTap.time<400&&Math.hypot(x-lastTap.x,y-lastTap.y)<5){
      lastTap=null;manualAxes=null;chart();
    }else lastTap={time,x,y};
  });
  svg.addEventListener('lostpointercapture',()=>{drag=null;});
  svg.addEventListener('dblclick',()=>{manualAxes=null;chart();});
  function display(){
    const unresolved=rows.filter(r=>r.value===null).length,pending=rows.some(r=>r.value===undefined);
    status.textContent=failed?t('failed'):pending?t('loading'):unresolved?t('unresolved',{n:unresolved}):'';
    status.hidden=!status.textContent;retry.hidden=!failed;
    const prefix=current?.nasal?'P':'F';
    coordinates.textContent=current?(current.nasal?t('peaks')+' ':'')+`${prefix}1 ${Math.round(current.f1)} · ${prefix}2 ${Math.round(current.f2)} Hz`:t('noPair');
  }
  function remember(key,value){
    if(cache.size>=512&&!cache.has(key))cache.delete(cache.keys().next().value);
    cache.set(key,value);
  }
  async function load(){
    if(running||!config||disposed)return;
    running=true;const version=generation;
    try{
      const missing=new Map(rows.filter(r=>r.value===undefined).map(r=>[r.key,r]));
      const all=[...missing.values()];
      for(let start=0;start<all.length;start+=8){
        if(version!==generation||disposed)return;
        const batch=all.slice(start,start+8);
        const data=await measure({...config,speaker,poses:batch.map(r=>r.pose)});
        if(!Array.isArray(data?.resonances)||data.resonances.length!==batch.length)throw Error('Invalid reference result');
        batch.forEach((r,i)=>{
          const peaks=readPeaks(data.resonances[i]);remember(r.key,peaks?{...peaks,nasal:data.nasalPorts?.[i]>.01}:null);
        });
        if(version!==generation||disposed)return;
        for(const r of rows)if(r.value===undefined&&cache.has(r.key))r.value=cache.get(r.key);
        chart();display();
        await new Promise(resolve=>setTimeout(resolve,0));
      }
    }catch{if(version===generation&&!disposed){failed=true;display();}}
    finally{running=false;if(version!==generation&&!disposed)void load();}
  }
  function refresh(){
    generation++;manualAxes=null;failed=false;choices();
    rows=catalog.filter(p=>enabled(p.kind,p.symbol)).map(p=>{
      const key=JSON.stringify([speaker,config,p.pose]);return {...p,key,value:cache.get(key)};
    });
    graphSignature='';display();chart();void load();
  }
  function setCatalog(setId,saved,builtins){
    if(lastSet!==setId){history=[];currentTime=performance.now();}lastSet=setId;
    catalog=vowelReferences(setId,saved,builtins,classes);refresh();
  }
  function observe(state,keep){
    const nextConfig={section_count:state.section_count,keep_vowel:!!keep};
    if(!config||config.section_count!==nextConfig.section_count||config.keep_vowel!==nextConfig.keep_vowel){
      config=nextConfig;history=[];current=null;refresh();
    }
    const pair=readPeaks(state.resonances),now=performance.now();
    if(current&&(!pair||current.f1!==pair.f1||current.f2!==pair.f2)&&now-currentTime<windowMs){
      history.push({...current,time:currentTime,breakAfter:!pair});
    }
    current=pair?{...pair,nasal:state.nasal?.port_area>.01}:null;
    currentTime=now;display();chart(now);
  }
  retry.onclick=refresh;
  const observer=new ResizeObserver(()=>chart());observer.observe(svg);
  const offLocale=onLocaleChange(()=>{choices();display();});
  const onVisible=()=>{if(!document.hidden)chart();};
  document.addEventListener('visibilitychange',onVisible);
  return {setCatalog,observe,dispose(){disposed=true;generation++;clearTimeout(timer);observer.disconnect();offLocale();window.removeEventListener('resize',positionPicker);document.removeEventListener('scroll',positionPicker,true);document.removeEventListener('visibilitychange',onVisible);}};
}
