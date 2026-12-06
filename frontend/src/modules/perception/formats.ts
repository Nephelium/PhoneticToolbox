import {uiError as displayError,uiMessage as displayMessage} from '../module-localization.ts';
import * as XLSX from './vendor/xlsx.mjs';
import {analysisRows,analysisScoringRows,scoreAttempt} from './analysis.ts';
import {
 decodeTextBuffer,eprimeListBlob,eprimeListRows,eprimeResultRows,eprimeResultsBlob,
 parseDelimitedTable,rowsToEPrimeImport,
 type EPrimeImportOptions,type EPrimeImportResult,type ResultFormat,
} from './eprime.ts';
import {
 copy,defaults,effectivePlayCount,LIMITS,refFor,relink,REPEAT_LAYOUTS,roles,uid,
 type Paradigm,type Project,type Session,type Trial,
} from './model.ts';
export {MEDIA_ACCEPT} from '../../platform/media-formats.ts';
export {eprimeListBlob,eprimeListRows,eprimeResultRows,eprimeResultsBlob,type EPrimeImportOptions,type EPrimeImportResult,type ResultFormat};
export function projectJSON(p:Project){return JSON.stringify(p,null,2);}
export function parseProject(text:string):Project{
 if(text.length>LIMITS.projectBytes)throw displayError(displayMessage('modules.perception.text.0785558433da'));const v=JSON.parse(text);
 if(v.schema==='ptb-m15-project/1'){
  if(!Array.isArray(v.assets)||!Array.isArray(v.trials)||!Array.isArray(v.questionnaire)||!Array.isArray(v.randomizations)||!v.config||!Array.isArray(v.config.validKeys)||!Array.isArray(v.config.keyRanges)||!Array.isArray(v.config.shuffleRanges)||!roles(v.paradigm))throw displayError(displayMessage('modules.perception.text.ff215a22e148'));
  if(typeof v.id!=='string'||!v.id)throw displayError(displayMessage('modules.perception.text.ae8c73bc50ba'));
  const c=v.config;
  if(c.playbackVolume!==undefined&&(typeof c.playbackVolume!=='number'||!Number.isFinite(c.playbackVolume)||c.playbackVolume<0||c.playbackVolume>1))throw displayError(displayMessage('modules.perception.text.22391f93353d'));
  c.playbackVolume??=1;
  if(c.defaultPlayCount!==undefined&&(!Number.isInteger(c.defaultPlayCount)||c.defaultPlayCount<1||c.defaultPlayCount>LIMITS.maxPlayCount))throw displayError(displayMessage('modules.perception.playCount.invalidDefault',{v0:LIMITS.maxPlayCount}));
  if(c.repeatPlayGapMs!==undefined&&(typeof c.repeatPlayGapMs!=='number'||!Number.isFinite(c.repeatPlayGapMs)||c.repeatPlayGapMs<0||c.repeatPlayGapMs>3600000))throw displayError(displayMessage('modules.perception.text.d8fc80407a5d',{v0:'repeatPlayGapMs'}));
  if(c.defaultRepeatCount!==undefined&&(!Number.isInteger(c.defaultRepeatCount)||c.defaultRepeatCount<1||c.defaultRepeatCount>LIMITS.maxRepeatCount))throw displayError(displayMessage('modules.perception.repeat.invalidDefault',{v0:LIMITS.maxRepeatCount}));
  if(c.repeatLayout!==undefined&&(typeof c.repeatLayout!=='string'||!REPEAT_LAYOUTS.includes(c.repeatLayout as typeof REPEAT_LAYOUTS[number])))throw displayError(displayMessage('modules.perception.repeat.invalidLayout'));
  if(c.avoidAdjacentRepeat!==undefined&&typeof c.avoidAdjacentRepeat!=='boolean')throw displayError(displayMessage('modules.perception.text.2847b21fe15c'));
  if(c.responsePrompt!==undefined&&typeof c.responsePrompt!=='string'||c.showResponsePrompt!==undefined&&typeof c.showResponsePrompt!=='boolean')throw displayError(displayMessage('modules.perception.text.0e14f211665c'));
  for(const name of ['title','introText','interTrialText'])if(typeof c[name]!=='string')throw displayError(displayMessage('modules.perception.text.9fa79bc7bc56'));
  for(const name of ['introLargeText','showInterTrialText','largeText','autoPlay','showFilename','useBeep'])if(typeof c[name]!=='boolean')throw displayError(displayMessage('modules.perception.text.2847b21fe15c'));
  const keyList=(ks:any)=>Array.isArray(ks)&&ks.every(k=>k&&typeof k.key==='string'&&typeof k.label==='string');
  if(!keyList(c.validKeys)||c.keyRanges.some((r:any)=>!r||typeof r.notice!=='string'||!keyList(r.keys)))throw displayError(displayMessage('modules.perception.text.0e0091049c9a'));
  for(const q of v.questionnaire)if(!q||typeof q.id!=='string'||typeof q.label!=='string'||typeof q.required!=='boolean'||!['text','radio','checkbox'].includes(q.type)||(q.type!=='text'&&(!Array.isArray(q.options)||q.options.some((x:any)=>typeof x!=='string'))))throw displayError(displayMessage('modules.perception.text.c91312f60115'));
  if(v.assets.length>LIMITS.files||v.trials.length>LIMITS.trials)throw displayError(displayMessage('modules.perception.text.3d6cfaf79cf9'));
  for(const a of v.assets){
   if(typeof a.id!=='string'||!/^[a-f0-9]{64}$/.test(a.hash)||typeof a.name!=='string'||typeof a.path!=='string'||!['audio','text','image'].includes(a.kind)||!['A','B','X'].includes(a.group)||!Number.isFinite(a.size)||a.size<0||a.size>LIMITS.fileBytes)throw displayError(displayMessage('modules.perception.text.93cfa37e1360'));
   if(a.repeatCount!==undefined&&(!Number.isInteger(a.repeatCount)||a.repeatCount<1||a.repeatCount>LIMITS.maxRepeatCount))throw displayError(displayMessage('modules.perception.repeat.invalidItem',{v0:a.name,v1:LIMITS.maxRepeatCount}));
  }
  for(const t of v.trials){
   if(typeof t.id!=='string'||!t.stimuli||typeof t.instruction!=='string'||(t.correctKey!==undefined&&typeof t.correctKey!=='string')||(t.playCount!==undefined&&(!Number.isInteger(t.playCount)||t.playCount<1||t.playCount>LIMITS.maxPlayCount)))throw displayError(displayMessage('modules.perception.text.bd126d541a44'));
   for(const r of roles(v.paradigm)){const x=t.stimuli[r];if(x&&(!(x.id===null||typeof x.id==='string')||typeof x.name!=='string'||!(x.hash===null||typeof x.hash==='string')))throw displayError(displayMessage('modules.perception.text.f7a9b3c6d899'));}
  }
  return copy(v);
 }
 if(!v.playlistConfig&&!v.playlistNames)throw displayError(displayMessage('modules.perception.text.e8fb2195b5fb'));const p=defaults();p.config={...p.config,...v.config};if(v.questionnaire)p.questionnaire=v.questionnaire;
 const items=v.playlistConfig??v.playlistNames.map((fileName:string)=>({fileName}));p.trials=items.map((x:{fileName:string;instruction?:string})=>({id:uid(),instruction:x.instruction??'',stimuli:{X:{id:null,name:x.fileName,hash:null}}}));return p;
}
export function mergeLocalAssets(p:Project,local:Project){const out=copy(p);for(const a of local.assets)if(!out.assets.some(x=>x.id===a.id))out.assets.push(copy(a));return relink(out);}
export function zipBudget(bytes:ArrayBuffer){if(bytes.byteLength>LIMITS.projectBytes)throw displayError(displayMessage('modules.perception.text.6121c0aa22a1'));const v=new DataView(bytes);let entries=0,total=0;for(let i=Math.max(0,v.byteLength-65557);i+22<=v.byteLength;i++)if(v.getUint32(i,true)===0x06054b50){entries=v.getUint16(i+10,true);let offset=v.getUint32(i+16,true);if(entries>2000)throw displayError(displayMessage('modules.perception.text.0c7d54e6623e'));for(let n=0;n<entries;n++){if(offset+46>v.byteLength||v.getUint32(offset,true)!==0x02014b50)throw displayError(displayMessage('modules.perception.text.5fea54372a41'));total+=v.getUint32(offset+24,true);if(total>64*1024*1024)throw displayError(displayMessage('modules.perception.text.65485743f40d'));offset+=46+v.getUint16(offset+28,true)+v.getUint16(offset+30,true)+v.getUint16(offset+32,true);}return;}throw displayError(displayMessage('modules.perception.text.f675df2dab8c'));}
export function workbook(rows:unknown[][],name='Sequence',extra:{name:string;rows:unknown[][]}[]=[]){const wb=XLSX.utils.book_new();XLSX.utils.book_append_sheet(wb,XLSX.utils.aoa_to_sheet(rows),name);for(const sheet of extra)XLSX.utils.book_append_sheet(wb,XLSX.utils.aoa_to_sheet(sheet.rows),sheet.name);return XLSX.write(wb,{type:'array',bookType:'xlsx'});}
export function sequenceRows(p:Project,prefix=''){const rs=roles(p.paradigm);return [[...rs.map(r=>p.paradigm==='X'?'File_Path':'File_'+r),'Inter_Trial_Instruction',...rs.map(r=>'SHA256_'+r),'Correct_Key','Play_Count'],...p.trials.map(t=>[...rs.map(r=>{const ref=t.stimuli[r],a=p.assets.find(a=>a.id===ref?.id);return (prefix?prefix.replace(/[\\/]+$/,'')+'/':'')+(a?.path??ref?.name??'');}),t.instruction,...rs.map(r=>t.stimuli[r]?.hash??''),t.correctKey===' '?'Space':t.correctKey??'',t.playCount??''])];}
export function resourceRows(files:File[],paradigm:Paradigm,prefix=''){const rs=roles(paradigm);return [[...rs.map(r=>paradigm==='X'?'File_Path':'File_'+r),'Inter_Trial_Instruction','Correct_Key','Play_Count'],...files.map(f=>[(prefix?prefix.replace(/[\\/]+$/,'')+'/':'')+(f.webkitRelativePath||f.name),...Array(rs.length+2).fill('')])];}
function readXlsxRows(bytes:ArrayBuffer):unknown[][]{zipBudget(bytes);const wb=XLSX.read(bytes,{type:'array',sheetRows:LIMITS.trials+2,cellFormula:false,cellHTML:false,bookVBA:false});const sheet=wb.Sheets[wb.SheetNames[0]];const range=XLSX.utils.decode_range(sheet['!fullref']??sheet['!ref']??'A1');if(range.e.r>LIMITS.trials||range.e.c>30)throw displayError(displayMessage('modules.perception.text.4f0700045983'));return XLSX.utils.sheet_to_json(sheet,{header:1,defval:''}) as unknown[][];}
export function readSequence(bytes:ArrayBuffer,p:Project):Trial[]{return rowsToTrials(readXlsxRows(bytes),p);}
export function readEPrimeList(bytes:ArrayBuffer,p:Project,options?:EPrimeImportOptions):EPrimeImportResult{
 if(bytes.byteLength>LIMITS.projectBytes)throw displayError(displayMessage('modules.perception.text.6121c0aa22a1'));
 const head=new Uint8Array(bytes,0,Math.min(4,bytes.byteLength));
 const isZip=head.length>=4&&head[0]===0x50&&head[1]===0x4b&&head[2]===0x03&&head[3]===0x04;
 const rows=isZip?readXlsxRows(bytes):parseDelimitedTable(decodeTextBuffer(bytes));
 return rowsToEPrimeImport(rows,p,options);
}
export function rowsToTrials(rows:unknown[][],p:Project):Trial[]{
 if(!rows.length)throw displayError(displayMessage('modules.perception.text.6dbdb2ceaea2'));
 const header=rows[0].map(x=>String(x).trim().toLowerCase()),rs=roles(p.paradigm),hasHeader=header.some(h=>/file|path|instruction|展示语|play_?count|播放遍数|weight|^a$|^b$|^x$/.test(h));
 const col=(r:string)=>header.findIndex(h=>h==='file_'+r.toLowerCase()||h===r.toLowerCase()||(r==='X'&&(h==='file_path'||h==='path')));
 const correct=header.findIndex(h=>h==='correct_key'||h==='correctresp'||h==='标准答案');
 const instruction=header.findIndex(h=>h.includes('instruction')||h.includes('展示语')||h.includes('指导语'));
 const playCol=header.findIndex(h=>h==='play_count'||h==='playcount'||h==='播放遍数');
 const weightCol=header.findIndex(h=>h==='weight'||h==='repeat_count'||h==='重复次数');
 const out:Trial[]=[];
 for(const row of rows.slice(hasHeader?1:0).filter(row=>row.some(v=>String(v).trim()))){
  let weight=1;
  if(hasHeader&&weightCol>=0){
   const rawWeight=String(row[weightCol]??'').trim();
   if(rawWeight){
    if(!/^\d+$/.test(rawWeight)||Number(rawWeight)>LIMITS.maxRepeatCount)throw displayError(displayMessage('modules.perception.eprime.invalidWeight',{v0:rawWeight,v1:LIMITS.maxRepeatCount}));
    weight=Number(rawWeight);
   }
  }
  if(weight===0)continue;
  let playCount:number|undefined;
  if(hasHeader&&playCol>=0){
   const rawPlay=String(row[playCol]??'').trim();
   if(rawPlay){
    if(!/^\d+$/.test(rawPlay)||Number(rawPlay)<1||Number(rawPlay)>LIMITS.maxPlayCount)throw displayError(displayMessage('modules.perception.eprime.invalidPlayCount',{v0:rawPlay,v1:LIMITS.maxPlayCount}));
    playCount=Number(rawPlay);
   }
  }
  const stimuli:Trial['stimuli']={};
  for(const [i,r] of rs.entries()){
   const name=String(row[hasHeader?col(r):i]??'').trim(),hashCol=header.indexOf('sha256_'+r.toLowerCase()),hash=hasHeader&&hashCol>=0?String(row[hashCol]??'').trim():null;
   const matches=p.assets.filter(a=>a.group===r).filter(a=>hash?a.hash===hash:a.path===name||a.name===name||a.name===name.split(/[\\/]/).pop());
   stimuli[r]=matches.length===1?refFor(matches[0]):{id:null,name,hash:hash||null};
  }
  const answer=hasHeader&&correct>=0?String(row[correct]??''):undefined;
  const parsedAnswer=answer!==undefined?(answer===' '||/^(\{space\}|space|空格)$/i.test(answer.trim())?' ':answer.trim().toLowerCase()):undefined;
  const text=String(row[hasHeader?instruction:rs.length]??'');
  for(let k=0;k<weight;k++){
   if(out.length>=LIMITS.trials)throw displayError(displayMessage('modules.perception.text.4a267dd598e8'));
   out.push({id:uid(),stimuli:copy(stimuli),instruction:text,...(parsedAnswer!==undefined?{correctKey:parsedAnswer}:{}),...(playCount!==undefined?{playCount}:{})});
  }
 }
 return out;
}
export function resultRows(s:Session){const q=s.project.questionnaire,first=q.find(q=>q.type==='text'&&/姓名|编号/.test(q.label))??q.find(q=>q.type==='text'),pid=first?s.answers[first.id]??'Anonymous':'Anonymous';return [['Participant_ID','Timestamp_Date','Timestamp_Time',...q.map(q=>'Q_'+q.label.replace(/[\s,，;:]+/g,'_')),'Trial_Index','Audio_Filename','Response_Key','Reaction_Time_ms','Is_Valid_Key','Session_ID','Participant_UUID','Attempt_ID','Attempt','Status','Reason','Paradigm','A_Name','A_SHA256','B_Name','B_SHA256','X_SHA256','RT_Definition','Response_Open_Perf_ms','Key_Event_Perf_ms','Key_Handled_Perf_ms','Time_Origin','Correct_Key','Is_Correct','Playback_Volume','Play_Count'],...s.attempts.map(a=>{const date=a.finishedAt??a.startedAt;return [pid,date.slice(0,10),date.slice(11,19),...q.map(q=>Array.isArray(s.answers[q.id])?(s.answers[q.id] as string[]).join(';'):s.answers[q.id]??''),a.trialIndex+1,a.roles.X?.name??'',a.key??'',a.rtMs??'',a.status==='completed'?'TRUE':'FALSE',s.id,s.participantId,a.id,a.attempt,a.status,a.reason??'',s.project.paradigm,a.roles.A?.name??'',a.roles.A?.hash??'',a.roles.B?.name??'',a.roles.B?.hash??'',a.roles.X?.hash??'',a.rtDefinition,a.timing?.responseOpenPerfMs??'',a.timing?.keyEventPerfMs??'',a.timing?.keyHandledPerfMs??'',a.timing?.timeOrigin??'',scoreAttempt(s,a).correctKey??'',scoreAttempt(s,a).correct===null?'':scoreAttempt(s,a).correct?'TRUE':'FALSE',s.project.config.playbackVolume??1,a.playCount??effectivePlayCount(s.project,s.project.trials[a.trialIndex])];})];}
export function csv(rows:unknown[][]){return '\uFEFF'+rows.map(row=>row.map(v=>{let s=String(v??'');if(/^[=+@\-\t\r]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"';}).join(',')).join('\r\n');}
export function resultsBlob(s:Session,format:ResultFormat){if(format==='json')return new Blob([JSON.stringify({...s,exportedAt:new Date().toISOString(),finalTrialOrder:s.project.trials.map(t=>t.id),formatVersion:'ptb-m15-results/1'},null,2)],{type:'application/json'});if(format==='eprime')return eprimeResultsBlob(s);const rows=resultRows(s);return new Blob([format==='xlsx'?workbook(rows,'Results'):csv(rows)],{type:format==='xlsx'?'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet':'text/csv;charset=utf-8'});}
export function analysisBlob(sessions:Session[],current:Project|undefined,format:'csv'|'xlsx'){const rows=analysisRows(sessions,current);return new Blob([format==='xlsx'?workbook(rows,'Participants',[{name:'Scoring',rows:analysisScoringRows(sessions,current)}]):csv(rows)],{type:format==='xlsx'?'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet':'text/csv;charset=utf-8'});}
export function download(blob:Blob,name:string){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),60000);}
// Old instructions permitted HTML. Keep inert formatting only; no remote resources, style, links or scripts.
export function safeMarkup(value:string){const doc=new DOMParser().parseFromString(value,'text/html');const allowed=new Set(['BR','B','STRONG','I','EM','U','P','SPAN','DIV']);function clean(node:Node):string{if(node.nodeType===3)return (node.textContent??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');if(node.nodeType!==1)return '';const el=node as Element;if(['SCRIPT','STYLE','IFRAME','OBJECT','IMG','SVG','LINK'].includes(el.tagName))return '';const contents=[...el.childNodes].map(clean).join('');return allowed.has(el.tagName)?`<${el.tagName.toLowerCase()}>${contents}</${el.tagName.toLowerCase()}>`:contents;}return [...doc.body.childNodes].map(clean).join('');}
