import {ref, watch, onBeforeUnmount} from 'vue';
import {tr} from '../../i18n/index.ts';
import {assistantRequest as defaultRequest} from '../../platform/papers.ts';
import {manualPlayback} from '../../manual/playback.ts';
import {emptyUsage, type Metered, type Usage} from '../../platform/assistant-usage.ts';

export type PaperAudioBackend = 'griffin_lim' | 'nspp' | 'amplitude_aoki_mel';
export interface Figure {
  uid:string; page:number; inner:number[]; outer:number[]; corners?:number[][];
  duration:number|null; low:number|null; high:number|null; axis:string|null;
  evidence:string; wav?:string; dirty?:boolean; backend?:string;
  review?:{status:'verified'|'needs_review'|'manual';reason:string;region?:number[];corner_checks?:boolean[]};
  alignment_before?:{inner:number[];corners?:number[][]|null;geometry_mode?:string|null};
  window_override?:number|null; db_override?:number|null;
  prediction?:{predicted_window_ms?:number; win_length_ms:number; dynamic_range_db:number};
  synthesis?:{window_ms?:number; phase_initialization?:string; pulse_count?:number; gpu?:string; device?:string};
}
type DocumentKey={id:string;language:string};
type PaperState={figures:Figure[];usage:Usage;digest:string;hasResults:boolean};
type RequestFn=<T>(op:string, body?:Record<string,unknown>)=>Promise<T>;

export function usePaperAudio(
  identity:()=>DocumentKey,
  enabled:()=>boolean,
  active:()=>boolean,
  request:RequestFn=defaultRequest,
){
  const figures=ref<Figure[]>([]), busy=ref(false), opened=ref(false);
  const status=ref(''), errors=ref<string[]>([]);
  const usage=ref(emptyUsage()), backend=ref<PaperAudioBackend>('griffin_lim');
  const hasResults=ref(false), loaded=ref(false);
  let digest='';
  let revision=0, playbackSequence=0, stop=false;
  let player:HTMLAudioElement|undefined;
  const editEpochs=new Map<string,number>();

  function applyState(state:PaperState){
    figures.value=state.figures;usage.value=state.usage;digest=state.digest;
    hasResults.value=state.hasResults;loaded.value=true;
  }

  function silence(){
    playbackSequence++;
    if(player){player.pause();manualPlayback.release(player);player=undefined;}
  }

  watch(identity,async doc=>{
    const version=++revision;
    editEpochs.clear();
    silence();figures.value=[];busy.value=enabled();status.value='';errors.value=[];usage.value=emptyUsage();
    hasResults.value=false;loaded.value=false;digest='';
    if(!enabled())return;
    try{
      const saved=await request<PaperState>('paperState',doc);
      if(revision===version)applyState(saved);
    }catch(e){if(revision===version)status.value=String(e);}
    finally{if(revision===version)busy.value=false;}
  },{immediate:true});
  watch(active,on=>{if(!on)silence();});
  onBeforeUnmount(()=>{revision++;editEpochs.clear();silence();});

  function ready(row:Figure){
    return row.review?.status!=='needs_review' && typeof row.duration==='number' && row.duration>0 && row.duration<=30
      && typeof row.low==='number' && row.low>=0 && typeof row.high==='number'
      && row.high>row.low && row.high<=48000
      && (row.axis==='linear'||(row.axis==='log'&&row.low>0));
  }
  async function generate(row:Figure,version:number,method=backend.value){
    const data=await request<Figure[]>('generate',{...identity(),...row,backend:method});
    if(version!==revision)return;
    const fresh=data.find(f=>f.uid===row.uid);
    if(!fresh?.wav)throw Error(tr('modules.paper-reading.audio.error_no_wav'));
    Object.assign(row,fresh);
  }
  async function add(page:number,inner:number[]){
    if(busy.value)return;
    const version=revision;
    busy.value=true;
    try{
      const row=await request<Figure>('addFigure',{...identity(),page,inner});
      if(revision===version){
        figures.value.push(row);
        status.value=tr('modules.paper-reading.audio.status_manual_saved');
      }
    }catch(e){if(revision===version){status.value=String(e);opened.value=true;}}
    finally{if(revision===version)busy.value=false;}
  }
  async function edit(row:Figure,corners?:number[][]){
    if(busy.value)return;
    const version=revision;
    const epoch=(editEpochs.get(row.uid)??0)+1;
    editEpochs.set(row.uid,epoch);
    if(corners){
      const xs=corners.map(p=>p[0]),ys=corners.map(p=>p[1]);
      row.corners=corners;
      row.inner=[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
      busy.value=true;
    }
    row.dirty=true;silence();
    try{
      const saved=await request<Figure>('editFigure',{...identity(),...row});
      if(version!==revision||editEpochs.get(row.uid)!==epoch)return;
      row.prediction=saved.prediction;row.review=saved.review;row.alignment_before=saved.alignment_before;
      if(corners&&row.wav&&ready(row)){
        await generate(row,version,(row.backend as PaperAudioBackend|undefined)??backend.value);
      }
    }catch(e){if(version===revision&&editEpochs.get(row.uid)===epoch){status.value=String(e);opened.value=true;}}
    finally{if(corners&&version===revision)busy.value=false;}
  }
  async function confirm(row:Figure){
    if(busy.value)return;
    const version=revision;
    busy.value=true;
    try{
      const saved=await request<Figure>('confirmFigure',{...identity(),uid:row.uid});
      if(version===revision){row.review=saved.review;status.value=tr('modules.paper-reading.audio.status_confirmed');}
    }catch(e){if(version===revision)status.value=String(e);}
    finally{if(version===revision)busy.value=false;}
  }
  async function align(row:Figure,undo=false){
    if(busy.value)return;
    const version=revision;
    busy.value=true;silence();
    try{
      const saved=await request<Figure>(undo?'undoAlignFigure':'alignFigure',{...identity(),uid:row.uid,page:row.page});
      if(version===revision){
        row.inner=saved.inner;row.corners=saved.corners;row.review=saved.review;
        row.alignment_before=saved.alignment_before;row.prediction=saved.prediction;row.dirty=true;
        status.value=tr(undo?'modules.paper-reading.audio.status_align_undone':'modules.paper-reading.audio.status_aligned');
      }
    }catch(e){if(version===revision)status.value=String(e);}
    finally{if(version===revision)busy.value=false;}
  }
  async function estimate(row:Figure){
    if(busy.value||!ready(row))return;
    const version=revision;
    busy.value=true;
    try{
      const result=await request<Figure['prediction']>('predictFigure',{...identity(),...row});
      if(version===revision)row.prediction=result;
    }catch(e){if(version===revision)status.value=String(e);}
    finally{if(version===revision)busy.value=false;}
  }
  async function one(row:Figure){
    if(busy.value)return;
    const version=revision;
    busy.value=true;silence();
    try{await generate(row,version);}
    catch(e){if(version===revision){status.value=String(e);opened.value=true;}}
    finally{if(version===revision)busy.value=false;}
  }
  async function batch(){
    if(busy.value)return;
    const version=revision;
    const pending=figures.value.filter(r=>ready(r)&&(!r.wav||r.dirty||r.backend!==backend.value));
    busy.value=true;errors.value=[];stop=false;silence();
    let done=0;
    try{
      for(const [index,row] of pending.entries()){
        if(stop||version!==revision)break;
        status.value=tr('modules.paper-reading.audio.status_batch_progress',{current:index+1,total:pending.length});
        try{await generate(row,version);done++;}
        catch(e){if(version===revision)errors.value.push(tr('modules.paper-reading.audio.error_page_detail',{page:row.page,detail:String(e)}));}
      }
      if(version===revision){
        status.value=tr(stop?'modules.paper-reading.audio.status_batch_paused':'modules.paper-reading.audio.status_batch_done',{done,total:pending.length});
      }
    }finally{if(version===revision)busy.value=false;}
  }
  async function scan(pages:number, local=false){
    if(busy.value)return;
    const version=revision,doc=identity();
    busy.value=true;stop=false;errors.value=[];
    try{
      for(let page=1;page<=pages&&version===revision&&!stop;page++){
        status.value=tr(local?'modules.paper-reading.audio.status_scan_local':'modules.paper-reading.audio.status_scan_api',{page,pages});
        try{
          const args={...doc,...(digest?{digest}:{}),page};
          const response=local
            ? await request<Metered<Figure[]>>('locatePage',{...args,_meter:true})
            : await request<Metered<Figure[]>&{cumulative:Usage}>('scanPage',args);
          if(version!==revision)return;
          if('cumulative' in response)usage.value=response.cumulative as Usage;
          if(!response.value)throw Error(response.error);
          hasResults.value=true;
          figures.value=response.value;
          if(local)continue;
          for(const row of figures.value.filter(r=>r.page===page&&!r.wav&&ready(r))){
            if(stop||revision!==version)break;
            try{await generate(row,version);}
            catch(e){if(version===revision)errors.value.push(tr('modules.paper-reading.audio.error_page_synth_detail',{page,detail:String(e)}));}
          }
        }catch(e){
          if(version!==revision)return;
          errors.value.push(tr('modules.paper-reading.audio.error_page_detail',{page,detail:String(e)}));
          if(local||/401|403|429|API Key|视觉 API 连接/.test(String(e)))break;
        }
      }
      if(version===revision){
        const stage=tr(stop?'modules.paper-reading.audio.stage_paused':errors.value.length?'modules.paper-reading.audio.stage_errors':'modules.paper-reading.audio.stage_done');
        status.value=local&&figures.value.length
          ? tr('modules.paper-reading.audio.status_scan_summary_local',{stage,count:figures.value.length})
          : tr('modules.paper-reading.audio.status_scan_summary',{
              stage,
              count:figures.value.length,
              synthesized:figures.value.filter(r=>r.wav&&!r.dirty).length,
              review:figures.value.filter(r=>r.review?.status==='needs_review').length,
            });
      }
    }finally{if(version===revision)busy.value=false;}
  }
  async function play(row:Figure){
    if(busy.value)return;
    const version=revision;
    try{
      if(!row.wav){
        if(!ready(row)){opened.value=true;status.value=tr('modules.paper-reading.audio.status_fill_to_rebuild');return;}
        await one(row);
        if(row.dirty||!row.wav||version!==revision)return;
      }
      silence();
      const sequence=playbackSequence;
      // A saved recording remains playable while its updated geometry awaits
      // review. The page explicitly labels this as the previous recording.
      const url=await request<string>('play',{...identity(),uid:row.uid,previous:row.dirty===true});
      if(version!==revision||sequence!==playbackSequence||!active())return;
      const audio=new Audio(url);
      player=audio;manualPlayback.activate(audio);await audio.play();
    }catch(e){silence();if(version===revision){status.value=String(e);opened.value=true;}}
  }
  async function clear(action:'removeFigure'|'clearFigures'|'clearUsage',uid?:string){
    if(busy.value||!loaded.value)return;
    const version=revision;
    busy.value=true;
    if(action!=='clearUsage')silence();
    try{
      const saved=await request<PaperState>(action,{...identity(),digest,uid});
      if(version===revision){
        applyState(saved);errors.value=[];
        const key={removeFigure:'modules.paper-reading.audio.status_removed',clearFigures:'modules.paper-reading.audio.status_cleared_figures',clearUsage:'modules.paper-reading.audio.status_cleared_usage'}[action];
        status.value=tr(key);
      }
    }catch(e){if(version===revision)status.value=String(e);}
    finally{if(version===revision)busy.value=false;}
  }
  return {figures,usage,hasResults,loaded,clear,confirm,align,backend,estimate,edit,batch,add,busy,opened,status,errors,scan,one,play,ready,cancel:()=>{stop=true;}};
}

