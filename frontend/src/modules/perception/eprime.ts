import {uiError as displayError,uiMessage as displayMessage} from '../module-localization.ts';
import {scoreAttempt} from './analysis.ts';
import {
 copy,effectivePlayCount,expandWithLayout,LIMITS,refFor,roles,stimulusSignature,uid,
 type Project,type RepeatLayout,type Role,type Session,type Trial,
} from './model.ts';

export type ResultFormat='json'|'csv'|'xlsx'|'eprime';

export interface EPrimeImportOptions {
 layout?:RepeatLayout;
 seed?:number;
 avoidAdjacentRepeat?:boolean;
}

export interface EPrimeImportResult {
 trials:Trial[];
 assetRepeatCounts:Record<string,number>;
 skippedZeroWeight:number;
}

export function decodeTextBuffer(bytes:ArrayBuffer):string{
 const view=new Uint8Array(bytes);
 if(view.length>=2&&view[0]===0xff&&view[1]===0xfe){
  return new TextDecoder('utf-16le').decode(view.subarray(2));
 }
 if(view.length>=2&&view[0]===0xfe&&view[1]===0xff){
  return new TextDecoder('utf-16be').decode(view.subarray(2));
 }
 const text=new TextDecoder('utf-8').decode(view);
 return text.startsWith('\uFEFF')?text.slice(1):text;
}

function parseDelimitedLine(line:string,delimiter:string):string[]{
 const cells:string[]=[];
 let current='',inQuotes=false;
 for(let i=0;i<line.length;i++){
  const ch=line[i];
  if(inQuotes){
   if(ch==='"'){
    if(line[i+1]==='"'){current+='"';i++;}
    else inQuotes=false;
   }else{
    current+=ch;
   }
  }else if(ch==='"'&&current===''){
   inQuotes=true;
  }else if(ch===delimiter){
   cells.push(current);current='';
  }else{
   current+=ch;
  }
 }
 cells.push(current);
 return cells;
}

export function parseDelimitedTable(text:string):string[][]{
 const normalized=text.replace(/\r\n/g,'\n').replace(/\r/g,'\n');
 const rawLines=normalized.split('\n').filter(line=>line.trim().length>0);
 if(!rawLines.length)return [];
 const first=rawLines[0];
 const delimiter=first.includes('\t')?'\t':',';
 return rawLines.map(line=>parseDelimitedLine(line,delimiter));
}

export function formatEPrimeKey(key?:string|null):string{
 if(key===undefined||key===null||key==='')return '';
 return key===' '?' {SPACE}'.trim():key.toLowerCase();
}

export function parseEPrimeKey(raw:string):string|undefined{
 if(raw===' ')return ' ';
 const trimmed=raw.trim();
 if(!trimmed)return undefined;
 if(/^(\{space\}|space|空格)$/i.test(trimmed))return ' ';
 return trimmed.toLowerCase();
}

export function tsv(rows:unknown[][]):string{
 return '\uFEFF'+rows.map(row=>row.map(v=>{
  let s=String(v??'').replace(/[\t\r\n]+/g,' ');
  if(/^[=+@\-]/.test(s))s="'"+s;
  return s;
 }).join('\t')).join('\r\n');
}

function normalizeHeader(cell:unknown):string{
 return String(cell??'').trim().toLowerCase().replace(/[\s\-_]+/g,'');
}

function findColumn(headers:string[],candidates:string[]):number{
 for(const name of candidates){
  const idx=headers.indexOf(name);
  if(idx>=0)return idx;
 }
 return -1;
}

function roleColumn(headers:string[],role:Role,paradigm:Project['paradigm']):number{
 const r=role.toLowerCase();
 const base=[`stimulus${r}`,`sound${r}`,`audio${r}`,`file${r}`,r];
 if(role==='X'){
  if(paradigm==='X'){
   return findColumn(headers,['stimulus','stimulusx','sound','soundfile','audio','audiofile','audiox','filepath','filename','file','path','filex','x']);
  }
  return findColumn(headers,[...base,'stimulus','sound','soundfile','audio','audiofile','filepath','filename','file']);
 }
 return findColumn(headers,base);
}

function parsePositiveCount(raw:string,max:number,errorKey:'modules.perception.eprime.invalidWeight'|'modules.perception.eprime.invalidPlayCount',allowZero=false):number|undefined{
 const trimmed=raw.trim();
 if(!trimmed)return undefined;
 if(!/^\d+$/.test(trimmed))throw displayError(displayMessage(errorKey,{v0:trimmed,v1:max}));
 const value=Number(trimmed);
 if((!allowZero&&value<1)||value>max)throw displayError(displayMessage(errorKey,{v0:trimmed,v1:max}));
 return value;
}

export function eprimeListRows(p:Project,prefix=''):unknown[][]{
 const rs=roles(p.paradigm);
 const roleHeaders=rs.map(r=>p.paradigm==='X'?'Stimulus':`Stimulus${r}`);
 const shaHeaders=rs.map(r=>`SHA256_${r}`);
 const cleanPrefix=prefix?prefix.replace(/[\\/]+$/,'')+'/':'';
 return [
  ['Weight','Nested','Procedure',...roleHeaders,'CorrectResp','Instruction','PlayCount',...shaHeaders],
  ...p.trials.map(t=>[
   1,
   '',
   'TrialProc',
   ...rs.map(r=>{
    const ref=t.stimuli[r],asset=p.assets.find(a=>a.id===ref?.id);
    return cleanPrefix+(asset?.path??ref?.name??'');
   }),
   formatEPrimeKey(t.correctKey),
   t.instruction,
   effectivePlayCount(p,t),
   ...rs.map(r=>t.stimuli[r]?.hash??''),
  ]),
 ];
}

export function eprimeListBlob(p:Project,prefix=''):Blob{
 return new Blob([tsv(eprimeListRows(p,prefix))],{type:'text/tab-separated-values;charset=utf-8'});
}

function normalizedPath(path:string){
 return path.replaceAll('\\','/').split('/').filter(part=>part && part!=='.').join('/');
}

function resolveStimulus(assets:Project['assets'],name:string,hash:string|null){
 const missing={id:null,name,hash};
 const candidates=hash ? assets.filter(asset=>asset.hash.toLowerCase()===hash.toLowerCase()) : assets;
 if(hash && candidates.length===1)return refFor(candidates[0]);
 const path=normalizedPath(name);
 if(!path)return missing;
 const exact=candidates.filter(asset=>normalizedPath(asset.path)===path);
 if(exact.length)return exact.length===1 ? refFor(exact[0]) : missing;
 const basename=path.split('/').at(-1);
 const named=candidates.filter(asset=>asset.name===basename);
 return named.length===1 ? refFor(named[0]) : missing;
}

export function rowsToEPrimeImport(rows:unknown[][],p:Project,options:EPrimeImportOptions={}):EPrimeImportResult{
 if(!rows.length)throw displayError(displayMessage('modules.perception.text.6dbdb2ceaea2'));
 const headers=rows[0].map(normalizeHeader);
 const rs=roles(p.paradigm);
 const hasHeader=headers.some(h=>['weight','nested','procedure','stimulus','stimulusa','stimulusb','stimulusx','sound','soundfile','audio','filepath','file','correctresp','cresp','correctkey','instruction','playcount'].includes(h)||/^file[abx]$/.test(h)||/^[abx]$/.test(h));
 const dataRows=rows.slice(hasHeader?1:0).filter(row=>row.some(v=>String(v??'').trim().length>0));
 if(!dataRows.length)throw displayError(displayMessage('modules.perception.text.6dbdb2ceaea2'));

 const weightCol=hasHeader?findColumn(headers,['weight','repeat','repeats','repeatcount','count','重复次数']):-1;
 const playCol=hasHeader?findColumn(headers,['playcount','plays','playbackcount','播放遍数']):-1;
 const correctCol=hasHeader?findColumn(headers,['correctresp','cresp','correctanswer','correctkey','标准答案']):-1;
 const instructionCol=hasHeader?findColumn(headers,['instruction','intertrialinstruction','prompt','展示语','指导语']):-1;

 const layout:RepeatLayout=options.layout??p.config.repeatLayout??'rounds';
 const avoidAdjacent=options.avoidAdjacentRepeat??p.config.avoidAdjacentRepeat??true;
 const seed=options.seed??20260927;
 if(layout==='random'&&(!Number.isInteger(seed)||seed<0||seed>0xffffffff)){
  throw displayError(displayMessage('modules.perception.text.e780ed238577'));
 }

 const groups:Trial[][]=[];
 const assetRepeatCounts:Record<string,number>={};
 let totalTrials=0,skippedZeroWeight=0;

 for(const row of dataRows){
  const weight=weightCol>=0?parsePositiveCount(String(row[weightCol]??''),LIMITS.maxRepeatCount,'modules.perception.eprime.invalidWeight',true)??1:1;
  if(weight===0){skippedZeroWeight++;continue;}
  totalTrials+=weight;
  if(totalTrials>LIMITS.trials)throw displayError(displayMessage('modules.perception.text.4a267dd598e8'));

  const playCount=playCol>=0?parsePositiveCount(String(row[playCol]??''),LIMITS.maxPlayCount,'modules.perception.eprime.invalidPlayCount',false):undefined;
  const stimuli:Trial['stimuli']={};
  for(const [idx,r] of rs.entries()){
   const colIdx=hasHeader?roleColumn(headers,r,p.paradigm):idx;
   const name=colIdx>=0?String(row[colIdx]??'').trim():'';
   const shaCol=hasHeader?findColumn(headers,[`sha256${r.toLowerCase()}`]):-1;
   const hash=shaCol>=0?String(row[shaCol]??'').trim()||null:null;
   stimuli[r]=resolveStimulus(p.assets.filter(asset=>asset.group===r),name,hash);
  }
  const xId=stimuli.X?.id;
  if(xId)assetRepeatCounts[xId]=(assetRepeatCounts[xId]??0)+weight;

  const answerRaw=correctCol>=0?String(row[correctCol]??''):'';
  const correctKey=parseEPrimeKey(answerRaw);
  const instruction=instructionCol>=0?String(row[instructionCol]??''):(!hasHeader?String(row[rs.length]??''):'');

  const copies:Trial[]=[];
  for(let k=0;k<weight;k++){
   copies.push({
    id:uid(),
    stimuli:copy(stimuli),
    instruction,
    ...(correctKey!==undefined?{correctKey}:{}),
    ...(playCount!==undefined?{playCount}:{}),
   });
  }
  groups.push(copies);
 }

 if(!groups.length)throw displayError(displayMessage('modules.perception.text.4a267dd598e8'));
 const trials=expandWithLayout(groups,layout,t=>stimulusSignature(t,p.paradigm),seed,avoidAdjacent);
 return {trials,assetRepeatCounts,skippedZeroWeight};
}

export function eprimeResultRows(s:Session):unknown[][]{
 const q=s.project.questionnaire;
 const first=q.find(item=>item.type==='text'&&/姓名|编号/.test(item.label))??q.find(item=>item.type==='text');
 const pid=first?s.answers[first.id]??'Anonymous':'Anonymous';
 const qHeaders=q.map(item=>'Q_'+item.label.replace(/[\s,，;:]+/g,'_'));
 return [
  [
   'ExperimentName','Subject','Session','SessionID','SessionDate','SessionTime',
   'Procedure[Trial]','Running[Trial]','Trial','Attempt','Status','Reason','Paradigm',
   'Stimulus','StimulusA','StimulusB','StimulusX','PlayCount',
   'Stimulus.CRESP','Stimulus.RESP','Stimulus.ACC','Stimulus.RT','Stimulus.RTTime','Stimulus.OnsetTime',
   'ResponseOpenTime','PlaybackVolume',...qHeaders,
  ],
  ...s.attempts.map(a=>{
   const date=a.finishedAt??a.startedAt;
   const score=scoreAttempt(s,a);
   const playCount=a.playCount??effectivePlayCount(s.project,s.project.trials[a.trialIndex]);
   const onset=a.timing?.planned[0]?.outputStartEstimatePerfMs??a.timing?.preparedPerfMs??'';
   return [
    s.project.config.title,
    pid,
    1,
    s.id,
    date.slice(0,10),
    date.slice(11,19),
    'TrialProc',
    'TrialList',
    a.trialIndex+1,
    a.attempt,
    a.status,
    a.reason??'',
    s.project.paradigm,
    a.roles.X?.name??'',
    a.roles.A?.name??'',
    a.roles.B?.name??'',
    a.roles.X?.name??'',
    playCount,
    formatEPrimeKey(score.correctKey),
    formatEPrimeKey(a.key),
    score.correct===null?'':score.correct?1:0,
    a.rtMs??'',
    a.timing?.keyHandledPerfMs??'',
    onset,
    a.timing?.responseOpenPerfMs??'',
    s.project.config.playbackVolume??1,
    ...q.map(item=>Array.isArray(s.answers[item.id])?(s.answers[item.id] as string[]).join(';'):s.answers[item.id]??''),
   ];
  }),
 ];
}

export function eprimeResultsBlob(s:Session):Blob{
 return new Blob([tsv(eprimeResultRows(s))],{type:'text/tab-separated-values;charset=utf-8'});
}
