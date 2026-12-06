import {carryTarget} from './jd2-jaw.mjs';
export const ORGAN_PARAMS={tongue:['TCX','TCY','TTX','TTY','TBX','TBY','TRX','TRY','HX','HY','TS1','TS2','TS3'],lips:['LP','LD','JA'],velum:['VO','VS','HX','HY']};
export function surfacePoint(state){return materialPoint(state,state.tongue_surface_rib??16);}
export function bladeSurfacePoint(state){return materialPoint(state,state.tongue_blade_rib??21);}
function materialPoint(state,station){
  // Native fractional station follows the blade segment through re-sampling
  // and hard-tissue contact. Interpolate the actual meridian, never TBX/TBY.
  const points=state.contours.tongue;
  const rib=Math.max(0,Math.min(32,station));
  const lo=Math.floor(rib),hi=Math.ceil(rib),t=rib-lo;
  return [0,1].map(k=>points[lo][k]*(1-t)+points[hi][k]*t);
}
export function editJaw(meta,baseline,angle,advance,{manualRoot=false,linkLips=true}={}){
  const params=[...baseline],index=name=>meta.parameters.findIndex(p=>p.name===name);
  let limited=false;
  function set(name,value){
    const i=index(name),p=meta.parameters[i];
    params[i]=Math.max(p.min,Math.min(p.max,value));
    limited ||= params[i]!==value;
  }
  set('JA',angle);set('JX',advance);
  const from=baseline[index('JA')],to=params[index('JA')],dx=params[index('JX')]-baseline[index('JX')];
  if(linkLips)set('LD',baseline[index('LD')]-(to-from)*.22);
  // The two shipped speaker anatomies share the hinge. Rotate each speaker's
  // own world-space tongue targets only when authoring a new jaw gesture.
  if(['JD2','JD2-2D','W02','W02-2D'].includes(meta.speaker)){
    const anchors=[['TCX','TCY',.55],['TBX','TBY',.75],['TTX','TTY',.85]];
    if(manualRoot)anchors.push(['TRX','TRY',.25]);
    for(const [x,y,share] of anchors){
      const position=[baseline[index(x)],baseline[index(y)]];
      const next=carryTarget(position,from,to,dx,share);
      set(x,next[0]);set(y,next[1]);
    }
  }
  return {params,limited};
}
// The tongue is one muscle of nearly constant volume. A pull on one of its
// controls is followed by the neighbours, so that the part is not stretched
// alone and the outline stays smooth. Each neighbour takes one share of the
// movement along the tongue, from body to tip, and one of the movement
// across it: following along the tongue keeps the section area, following
// across it would only add or remove tissue above the fixed floor. gain is
// the pointer to parameter ratio of the leading control.
const TONGUE_FOLLOW={
  tip:{lead:['TTX','TTY'],gain:1,parts:[['TBX','TBY',.6,.5],['TCX','TCY',.35,0]]},
  blade:{lead:['TBX','TBY'],gain:1.6,parts:[['TTX','TTY',.3,0],['TCX','TCY',.2,0]]},
  tongue:{lead:['TCX','TCY'],gain:1,parts:[['TTX','TTY',.6,0],['TBX','TBY',.8,0],['TRX','TRY',.35,.35]]},
};
export function moveControl(meta,baseline,name,dx,dy,jawOptions){
  const next=[...baseline];let limited=false;
  if(['surface','belly'].includes(name)){const shape=[...(baseline.tongue_shape??[0,0,0,0])],start=name==='surface'?0:2;for(const [k,d] of [[start,dx],[start+1,dy]]){const [lo,hi]=meta.tongue_shape_limits[k],v=shape[k]+d;shape[k]=Math.max(lo,Math.min(hi,v));limited ||= shape[k]!==v;}return {params:next,tongue_shape:shape,limited};}
  const get=k=>baseline[meta.parameters.findIndex(p=>p.name===k)],set=(key,value)=>{const i=meta.parameters.findIndex(p=>p.name===key),p=meta.parameters[i],v=Math.max(p.min,Math.min(p.max,value));limited ||= v!==value;next[i]=v;};
  // The flexible blade midpoint has 5/8 influence from its two interior
  // controls. Compensate that gain when dragging the surface attachment.
  if(name==='blade'){dx*=1.6;dy*=1.6;}
  for(const [handle,x,y] of [['tongue','TCX','TCY'],['tip','TTX','TTY'],['blade','TBX','TBY'],['root','TRX','TRY'],['hyoid','HX','HY']])if(name===handle){set(x,get(x)+dx);set(y,get(y)+dy);}
  if(name.includes('lip')){const shape=[...(baseline.lip_shape??[0,0,0,0])],start=name==='upper_lip'?0:2;for(const [k,d] of [[start,dx],[start+1,dy]]){const [lo,hi]=meta.lip_shape_limits[k],v=shape[k]+d;shape[k]=Math.max(lo,Math.min(hi,v));limited ||= shape[k]!==v;}return {params:next,lip_shape:shape,limited};}
  if(name==='jaw')return editJaw(meta,baseline,get('JA')+dy*5,get('JX')+dx,jawOptions);
  if(name==='velum'){set('VO',get('VO')-dy*.6);set('VS',get('VS')+dx*.2);}
  if(name.startsWith('side')&&dy!==0){
    const key='TS'+name.slice(-1);
    if(name==='side3'){
      // Invert the native elevation plus M10 lateral relief so the front edge
      // follows centimetres of pointer motion through its saturation regions.
      const p=get(key),height=p<-.15?-.5+(p+.15)*.6/.85:p<=.3?p/.3:1+(p-.3)*.4;
      const h=height+dy;set(key,h<-.5?-.15+(h+.5)*.85/.6:h<=1?h*.3:.3+(h-1)/.4);
    }else set(key,(dy<0?Math.min(.3,get(key)):Math.max(-.15,get(key)))+dy*.3);
  }
  const followed=new Set(),link=jawOptions?.linkTongue===false?null:TONGUE_FOLLOW[name];
  const wall=()=>{
    if(!meta.posterior_limits)return;
    const w=meta.posterior_limits,back=y=>w.x+(y-w.y)*w.slope,index=k=>meta.parameters.findIndex(p=>p.name===k),keep=limited;
    if(followed.has('TCX'))set('TCX',Math.max(next[index('TCX')],back(next[index('TCY')])+Math.hypot(w.rx,w.slope*w.ry)));
    if(followed.has('TRX'))set('TRX',Math.max(next[index('TRX')],back(next[index('TRY')])));
    limited=keep;
  };
  const follow=()=>{
    if(!link)return;
    const index=k=>meta.parameters.findIndex(p=>p.name===k),moved=link.lead.map(k=>(next[index(k)]-baseline[index(k)])/link.gain),keep=limited;
    const span=['TTX','TTY','TCX','TCY'].every(k=>index(k)>=0)?[get('TTX')-get('TCX'),get('TTY')-get('TCY')]:[1,0],length=Math.hypot(...span)||1;
    const axis=length>.2?span.map(v=>v/length):[1,0],along=moved[0]*axis[0]+moved[1]*axis[1],across=[moved[0]-along*axis[0],moved[1]-along*axis[1]];
    for(const [x,y,lengthwise,sideways] of link.parts){
      // An automatic tongue root already follows the body and the hyoid.
      if(index(x)<0||index(y)<0||x==='TRX'&&!jawOptions?.manualRoot)continue;
      set(x,get(x)+along*axis[0]*lengthwise+across[0]*sideways);set(y,get(y)+along*axis[1]*lengthwise+across[1]*sideways);followed.add(x);
    }
    limited=keep;wall();
  };
  if(name!=='tongue')follow();
  if(meta.posterior_limits&&['tongue','root'].includes(name)){
    const w=meta.posterior_limits,back=y=>w.x+(y-w.y)*w.slope;
    const index=k=>meta.parameters.findIndex(p=>p.name===k);
    if(name==='tongue')set('TCX',Math.max(next[index('TCX')],back(next[index('TCY')])+Math.hypot(w.rx,w.slope*w.ry)));
    else set('TRX',Math.max(next[index('TRX')],back(next[index('TRY')])));
  }
  if(name==='tongue')follow();
  return {params:next,limited};
}
const equal=(a,b)=>JSON.stringify(a.lip_shape??[0,0,0,0])===JSON.stringify(b.lip_shape??[0,0,0,0])&&JSON.stringify(a.tongue_shape??[0,0,0,0])===JSON.stringify(b.tongue_shape??[0,0,0,0])&&(a.larynx_height??0)===(b.larynx_height??0)&&(a.manual_root??false)===(b.manual_root??false)&&a.preset===b.preset&&(a.lip_width??1)===(b.lip_width??1)&&(a.f0??150)===(b.f0??150)&&JSON.stringify(a.source||null)===JSON.stringify(b.source||null)&&a.params.every((v,i)=>Math.abs(v-b.params[i])<1e-8);
const copy=s=>({...s,params:[...s.params],lip_shape:[...(s.lip_shape??[0,0,0,0])],...(s.tongue_shape?{tongue_shape:[...s.tongue_shape]}:{}),...(s.source?{source:{...s.source}}:{})});
export class PoseHistory{
  constructor(limit=80){this.limit=limit;this.past=[];this.future=[];this.start=null;}
  begin(state){if(!this.start)this.start=copy(state);}
  commit(state){if(this.start&&!equal(this.start,state)){this.past.push(this.start);this.past=this.past.slice(-this.limit);this.future=[];}this.start=null;}
  undo(state){this.commit(state);if(!this.past.length)return null;this.future.push(copy(state));return this.past.pop();}
  redo(state){this.commit(state);if(!this.future.length)return null;this.past.push(copy(state));return this.future.pop();}
}
