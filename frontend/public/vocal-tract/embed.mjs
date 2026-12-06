// Mounts the M10 vocal-tract view, the sagittal section or the spatial model,
// in any page. The view draws and edits; the geometry itself comes from the
// PhoneticToolbox vocal-tract engine as state objects.
import {VocalTractViewer} from './scene.js';
import {moveControl,PoseHistory} from './controls.mjs';
import {setFrameLocale} from './i18n.mjs';

const THEME={panel:'--panel',ink:'--ink',accent:'--green',muted:'--muted',line:'--line'};
let sheet=null;
function styles(){
  sheet ??= new Promise((resolve,reject)=>{
    const link=document.createElement('link');link.rel='stylesheet';link.href=new URL('./embed.css',import.meta.url).href;
    link.onload=()=>resolve();link.onerror=()=>reject(new Error('vocal-tract view: embed.css could not be loaded'));document.head.append(link);
  });
  return sheet;
}
// The viewer reads its neutral colours from the document root.
function paint(theme){
  if(!theme)return;
  const root=document.documentElement;
  if('dark' in theme){if(theme.dark)root.dataset.theme='dark';else delete root.dataset.theme;}
  for(const [key,name] of Object.entries(THEME))if(theme[key])root.style.setProperty(name,theme[key]);
}
// The part of an engine state that defines the articulation.
export function poseOf(state){
  return {params:[...state.params],tongue_shape:[...(state.tongue_shape??[0,0,0,0])],lip_shape:[...(state.lip_shape??[0,0,0,0])],
    larynx_height:state.larynx_height??0,manual_root:state.manual_root??false,lip_width:state.lip_width??1};
}
// A copy of what the viewer shows, for saving and showing again elsewhere.
export function snapshot(view){return JSON.parse(JSON.stringify({metadata:view.viewer.metadata,state:view.viewer.rawState}));}

// host: an element with a size. metadata and state come from the engine.
// view: 'sagittal' draws the section only and needs no WebGL; 'model' adds the
// spatial model and can switch between both.
// pose: async pose => state. With it the view is editable: a drag asks for the
// state of the new articulation, and Ctrl+Z / Ctrl+Y step through the drags.
export async function mountVocalTract(host,{metadata,state,view='sagittal',pose=null,options={},theme=null,locale=null,linkLips=true,onChange=()=>{},onSelect=()=>{}}={}){
  if(!host||!metadata)throw new Error('vocal-tract view: host and metadata are required');
  await styles();paint(theme);if(locale)await setFrameLocale(locale);
  const frame=document.createElement('div'),compass=document.createElement('div');
  frame.className='vocal-tract-view';frame.tabIndex=-1;compass.className='orientation';frame.append(compass);host.append(frame);
  const planar=String(metadata.speaker??'').endsWith('-2D'),history=new PoseHistory();
  let current=state?poseOf(state):null,busy=false,queued=null,closed=false;
  // Requests are answered in order; while one is under way only the newest
  // articulation is kept.
  async function show(next){
    current=next;onChange(current);
    if(busy){queued=next;return;}
    busy=true;
    try{for(let wanted=next;wanted&&!closed;wanted=queued){queued=null;const answer=await pose(wanted);if(answer&&!closed)viewer.update(answer);}}
    finally{busy=false;}
  }
  function drag(name,dx,dy,baseline,gesture){
    if(!pose||!current)return;
    if(name==='larynx'){show({...current,larynx_height:Math.max(-1,Math.min(1,(baseline.larynx_height??0)+dy))});return;}
    const manual=current.manual_root||name==='root',moved=moveControl(metadata,baseline,name,dx,dy,{manualRoot:manual,linkLips,linkTongue:!gesture?.single});
    show({...current,params:moved.params,manual_root:manual,...(moved.tongue_shape?{tongue_shape:moved.tongue_shape}:{}),...(moved.lip_shape?{lip_shape:moved.lip_shape}:{})});
  }
  const viewer=new VocalTractViewer(frame,drag,{onStart:()=>current&&history.begin(current),onEnd:()=>current&&history.commit(current),onSelect,sagittalOnly:planar||view==='sagittal',editable:!!pose});
  viewer.metadata=metadata;await viewer.load();
  viewer.setOptions({teeth:true,...options});viewer.setView(view!=='model');
  if(state)viewer.update(state);
  const step=back=>{if(!pose||!current)return false;const earlier=back?history.undo(current):history.redo(current);if(earlier)show(earlier);return !!earlier;};
  const keys=e=>{
    if(!(e.ctrlKey||e.metaKey)||e.altKey)return;
    const key=e.key.toLowerCase();
    if(key==='z'||key==='y'){e.preventDefault();step(key==='z'&&!e.shiftKey);}
  };
  frame.addEventListener('keydown',keys);
  return {
    viewer,element:frame,
    // Shows a state from the engine and makes it the articulation that drags start from.
    update(next){current=poseOf(next);viewer.update(next);},
    get pose(){return current;},
    setView(name){if(name==='model'&&viewer.sagittalOnly)throw new Error('vocal-tract view: mounted for the sagittal section only');viewer.setView(name!=='model');},
    setOptions(next){viewer.setOptions(next);},
    select(organ){viewer.select(organ);},
    resetView(){viewer.reset();},
    undo:()=>step(true),redo:()=>step(false),
    // Call after the host theme changed.
    setTheme(next){paint(next);viewer.draw2D();viewer.style3D();},
    destroy(){closed=true;frame.removeEventListener('keydown',keys);viewer.dispose();},
  };
}
