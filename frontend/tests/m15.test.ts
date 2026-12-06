import test from 'node:test';import assert from 'node:assert/strict';
import {defaults,roles,generate,buildSequence,validate,validateAnswers,shuffle,keys,isCleanKey,refFor,recover,effectivePlayCount,type Asset,type Session} from '../src/modules/perception/model.ts';
import {projectJSON,parseProject,rowsToTrials,readSequence,readEPrimeList,eprimeListRows,eprimeListBlob,eprimeResultRows,resultsBlob,sequenceRows,workbook,csv,zipBudget,resultRows} from '../src/modules/perception/formats.ts';
import {wavInfo,rasterSize,hashBlob,importFiles} from '../src/modules/perception/media.ts';
import {LIMITS} from '../src/modules/perception/model.ts';
import type {LocalStore} from '../src/modules/perception/storage.ts';
const asset=(name:string,group:'A'|'B'|'X',hash='a'.repeat(64)):Asset=>({id:crypto.randomUUID(),hash,name,path:name,group,kind:'audio',size:44,mime:'audio/wav',originalSampleRate:48000});
const fixture=()=>{const p=defaults();p.assets=[asset('a.wav','A'),asset('b.wav','B','b'.repeat(64)),asset('x.wav','X','c'.repeat(64))];p.trials=generate(p);return p;};
test('M15-F01 four legacy stimulus orders and ordinal group pairing',()=>{for(const [paradigm,expected] of [['X',['X']],['AX',['A','X']],['ABX',['A','B','X']],['AXB',['A','X','B']]] as const){const p=fixture();p.paradigm=paradigm;p.trials=generate(p);assert.deepEqual(roles(paradigm),expected);assert.equal(validate(p).length,0);assert.equal(p.trials[0].stimuli.X?.name,'x.wav');}});
test('M15-F01 missing A/B and nonaudio complex stimulus block start',()=>{const p=fixture();p.paradigm='ABX';p.trials=generate(p);p.assets=p.assets.filter(a=>a.group!=='B');assert(validate(p).some(x=>x.includes('B 缺')));p.assets[0].kind='image';assert(validate(p).some(x=>x.includes('仅支持音频')));});
test('M15-F04 zero intervals preserved, negative/NaN/infinite rejected',()=>{const p=fixture();p.config.isi=0;p.config.interTrialInterval=0;assert.deepEqual(validate(p),[]);for(const n of [-1,NaN,Infinity,3600001]){p.config.isi=n;assert(validate(p).some(x=>x.includes('isi')));}});
test('M15-F03 inclusive shuffle fixes endpoints, reproducible seed and actual order',()=>{const p=fixture();p.trials=Array.from({length:8},(_,i)=>({...p.trials[0],id:String(i)}));const a=shuffle(p,42,[{start:2,end:7}]),b=shuffle(p,42,[{start:2,end:7}]);assert.deepEqual(a.trials,b.trials);assert.equal(a.trials[0].id,'0');assert.equal(a.trials[7].id,'7');assert.deepEqual(a.randomizations[0].after,a.trials.map(t=>t.id));assert.deepEqual(a.trials.map(t=>t.id),['0','2','1','5','6','3','4','7']);assert.throws(()=>shuffle(p,1,[{start:0,end:2}]));assert.throws(()=>shuffle(p,-1));});
test('M15-F04 first matching overlap, empty-range fallback and explicit invalid range',()=>{const p=fixture();p.config.keyRanges=[{id:'a',start:1,end:1,keys:[{key:'a',label:'first'}],notice:'stage'},{id:'b',start:1,end:1,keys:[{key:'b',label:'second'}],notice:''}];assert.equal(keys(p,0)[0].key,'a');p.config.keyRanges[0].keys=[];assert.equal(keys(p,0)[0].key,'f');p.config.keyRanges[0].end=2;assert(validate(p).some(x=>x.includes('越界')));});
test('M15-F04 filter repeat, modifier, IME, modifier-only and allow uppercase key without shift',()=>{const event={key:'F',repeat:false,isComposing:false,ctrlKey:false,altKey:false,metaKey:false,shiftKey:false};assert(isCleanKey(event));for(const field of ['repeat','isComposing','ctrlKey','altKey','metaKey','shiftKey'])assert(!isCleanKey({...event,[field]:true}));assert(!isCleanKey({...event,key:'Process'}));});
test('M15-F06 project and XLSX roundtrips preserve A/B/X hashes, Chinese and instructions',()=>{const p=fixture();p.paradigm='AXB';p.trials=generate(p);p.trials[0].instruction='听 a̠，再判断';p.questionnaire.push({id:'check',type:'checkbox',label:'语言',required:true,options:['汉语','英语']});assert.deepEqual(parseProject(projectJSON(p)),p);const bytes=workbook(sequenceRows(p));const rows=readSequence(bytes,p);assert.deepEqual(rows[0].stimuli,p.trials[0].stimuli);assert.equal(rows[0].instruction,p.trials[0].instruction);});
test('M15-F02 same name different contents cannot be auto-associated',()=>{const p=defaults();p.assets=[asset('same.wav','X'),asset('same.wav','X','b'.repeat(64))];assert.equal(rowsToTrials([['File_Path','Instruction'],['same.wav','试次']],p)[0].stimuli.X?.id,null);assert.equal(rowsToTrials([['File_Path','SHA256_X'],['same.wav','b'.repeat(64)]],p)[0].stimuli.X?.id,p.assets[1].id);});
test('M15-F06 legacy JSON retains missing trial rather than falsely ready',()=>{const p=parseProject(JSON.stringify({version:'2.0',config:{isi:0},playlistConfig:[{fileName:'gone.wav',instruction:'a'}]}));assert.equal(p.config.isi,0);assert.equal(p.trials[0].stimuli.X?.id,null);assert(validate(p).some(x=>x.includes('缺素材')));});
test('M15-F07 CSV quoting and formula guard; corrupt XLSX cannot parse',()=>{assert.equal(csv([['a,b','"q"','=SUM(A1)','中文']]),'\uFEFF"a,b","""q""","\'=SUM(A1)","中文"');assert.throws(()=>zipBudget(new ArrayBuffer(40)));});
test('M15-F07 recovery invalidates old running attempt and never creates old RT',()=>{const s={status:'running',attempts:[{status:'running',rtMs:23,finishedAt:null}],events:[]} as unknown as Session;const r=recover(s);assert.equal(r.status,'paused');assert.equal(r.attempts[0].status,'interrupted');assert.equal(r.attempts[0].rtMs,null);assert.equal(s.attempts[0].status,'running');});
test('M15 audio provenance WAV sample rate/channels remain explicit',()=>{const b=new ArrayBuffer(44),v=new DataView(b);for(const [o,s] of [[0,'RIFF'],[8,'WAVE'],[12,'fmt '],[36,'data']] as const)[...s].forEach((c,i)=>v.setUint8(o+i,c.charCodeAt(0)));v.setUint32(16,16,true);v.setUint16(22,2,true);v.setUint32(24,44100,true);v.setUint16(32,4,true);v.setUint32(40,176400,true);assert.deepEqual(wavInfo(b),{rate:44100,channels:2,duration:1});});
test('M15 questionnaire required and choice membership are enforced before persistence',()=>{const p=fixture();p.questionnaire.push({id:'q3',label:'语言',type:'checkbox',required:true,options:['汉语','英语']});assert.throws(()=>validateAnswers(p,{}));assert.throws(()=>validateAnswers(p,{q1:'01',q2:'女',q3:[]}));assert.throws(()=>validateAnswers(p,{q1:'01',q2:'x',q3:['汉语']}));assert.doesNotThrow(()=>validateAnswers(p,{q1:'01',q2:'女',q3:['汉语','英语']}));});
test('M15 inspect raster dimensions before allocation; malformed project is rejected before rendering',()=>{const b=new ArrayBuffer(24),v=new DataView(b);v.setUint32(0,0x89504e47);v.setUint32(16,100000);v.setUint32(20,100000);assert.deepEqual(rasterSize(b),{width:100000,height:100000});const p=fixture();assert.throws(()=>parseProject(JSON.stringify({...p,questionnaire:[{id:'q',label:'x',type:'checkbox',required:true,options:{}}]})));});
test('M15 restored full manifest can relink identical files without double-counting budget',async()=>{const file=new File(['a'],'same.txt',{type:'text/plain'}),a={...asset('same.txt','X',await hashBlob(file)),size:1,kind:'text' as const};const budget=LIMITS.totalBytes,count=LIMITS.files;LIMITS.totalBytes=1;LIMITS.files=1;let writes=0;const store={putAssets:async()=>{writes++;}} as unknown as LocalStore;try{const restored=await importFiles([file],'X',[a],store);assert.equal(restored[0].id,a.id);assert.equal(writes,1);await assert.rejects(importFiles([new File(['b'],'same.txt',{type:'text/plain'})],'X',[a],store));}finally{LIMITS.totalBytes=budget;LIMITS.files=count;}});

test('M15 flexible per-item repeat counts support rounds, consecutive, and seeded non-adjacent random layouts',()=>{
 const p=defaults();
 const a1=asset('s1.wav','X','1'.repeat(64));
 const a2={...asset('s2.wav','X','2'.repeat(64)),repeatCount:2};
 const a3={...asset('s3.wav','X','3'.repeat(64)),repeatCount:3};
 p.assets=[a1,a2,a3];
 p.config.defaultRepeatCount=1;
 p.config.repeatLayout='rounds';
 assert.deepEqual(generate(p).map(t=>t.stimuli.X?.name),['s1.wav','s2.wav','s3.wav','s2.wav','s3.wav','s3.wav']);
 p.config.repeatLayout='consecutive';
 assert.deepEqual(generate(p).map(t=>t.stimuli.X?.name),['s1.wav','s2.wav','s2.wav','s3.wav','s3.wav','s3.wav']);
 p.config.repeatLayout='random';
 p.config.avoidAdjacentRepeat=true;
 const randA=buildSequence(p,20261127),randB=buildSequence(p,20261127);
 assert.deepEqual(randA.trials.map(t=>t.stimuli.X?.name),randB.trials.map(t=>t.stimuli.X?.name));
 assert.equal(randA.trials.length,6);
 assert.equal(randA.randomizations.length,1);
 for(let i=1;i<randA.trials.length;i++)assert.notEqual(randA.trials[i].stimuli.X?.id,randA.trials[i-1].stimuli.X?.id);
 const shuffled=shuffle(randA,99,[],true);
 for(let i=1;i<shuffled.trials.length;i++)assert.notEqual(shuffled.trials[i].stimuli.X?.id,shuffled.trials[i-1].stimuli.X?.id);
 assert.deepEqual(parseProject(projectJSON(randA)),randA);
});

test('M15 within-trial playCount defaults, per-trial overrides, validation and XLSX roundtrip',()=>{
 const p=defaults();
 p.assets=[asset('one.wav','X','1'.repeat(64)),asset('two.wav','X','2'.repeat(64))];
 p.config.defaultPlayCount=2;
 p.config.repeatPlayGapMs=350;
 p.trials=generate(p);
 p.trials[0].playCount=1;
 assert.equal(effectivePlayCount(p,p.trials[0]),1);
 assert.equal(effectivePlayCount(p,p.trials[1]),2);
 assert.deepEqual(validate(p),[]);
 assert.deepEqual(parseProject(projectJSON(p)),p);
 const restored=readSequence(workbook(sequenceRows(p)),p);
 assert.equal(restored[0].playCount,1);
 assert.equal(restored[1].playCount,undefined);
 p.trials[0].playCount=25;
 assert(validate(p).some(m=>m.includes('播放遍数')));
 p.trials[0].playCount=1;
 p.config.defaultPlayCount=0;
 assert(validate(p).some(m=>m.includes('默认播放遍数')));
});

test('M15 E-Prime List bidirectional roundtrip supports Weight, UTF-16LE, PlayCount, {SPACE} and AXB',async()=>{
 const p=fixture();
 p.paradigm='AXB';
 p.config.validKeys.push({key:' ',label:'空格'});
 p.trials=generate(p);
 p.trials[0].correctKey=' ';
 p.trials[0].instruction='判断 X';
 p.trials[0].playCount=2;
 const rows=eprimeListRows(p);
 assert.deepEqual(rows[0].slice(0,9),['Weight','Nested','Procedure','StimulusA','StimulusX','StimulusB','CorrectResp','Instruction','PlayCount']);
 assert.equal(rows[1][6],'{SPACE}');
 assert.equal(rows[1][8],2);
 const exportedBytes=await eprimeListBlob(p).arrayBuffer();
 const reimported=readEPrimeList(exportedBytes,p,{layout:'consecutive'});
 assert.equal(reimported.trials.length,1);
 assert.equal(reimported.trials[0].correctKey,' ');
 assert.equal(reimported.trials[0].playCount,2);
 assert.equal(reimported.trials[0].instruction,'判断 X');
 assert.equal(reimported.trials[0].stimuli.A?.id,p.assets[0].id);
 assert.equal(reimported.trials[0].stimuli.B?.id,p.assets[1].id);
 assert.equal(reimported.trials[0].stimuli.X?.id,p.assets[2].id);

 const px=defaults();
 const x1=asset('alpha.wav','X','1'.repeat(64)),x2=asset('beta.wav','X','2'.repeat(64));
 px.assets=[x1,x2];
 const utf16Text='Weight\tNested\tProcedure\tStimulus\tCorrectResp\tPlayCount\r\n2\t\tTrialProc\talpha.wav\tf\t2\r\n0\t\tTrialProc\tskip.wav\tj\t1\r\n1\t\tTrialProc\tbeta.wav\t{SPACE}\t1\r\n';
 const buf=new Uint8Array(2+utf16Text.length*2);
 buf[0]=0xff;buf[1]=0xfe;
 for(let i=0;i<utf16Text.length;i++){const code=utf16Text.charCodeAt(i);buf[2+i*2]=code&0xff;buf[3+i*2]=code>>8;}
 const parsed=readEPrimeList(buf.buffer,px,{layout:'rounds'});
 assert.equal(parsed.skippedZeroWeight,1);
 assert.deepEqual(parsed.trials.map(t=>t.stimuli.X?.name),['alpha.wav','beta.wav','alpha.wav']);
 assert.equal(parsed.trials[0].playCount,2);
 assert.equal(parsed.trials[1].correctKey,' ');
 assert.equal(parsed.assetRepeatCounts[x1.id],2);
 assert.equal(parsed.assetRepeatCounts[x2.id],1);
});

test('M15 E-Prime E-DataAid result export formats keys, accuracy, RT and playCount cleanly',async()=>{
 const p=fixture();
 p.trials[0].correctKey='j';
 p.trials[0].playCount=2;
 const s={
  schema:'ptb-m15-session/1',id:'sess-1',participantId:'part-1',project:p,answers:{q1:'S01',q2:'女'},
  createdAt:'2026-11-27T10:00:00Z',revision:1,nextIndex:1,status:'completed',
  attempts:[{
   id:'att-1',trialIndex:0,attempt:1,status:'completed',roles:{X:p.assets[2]},order:['X'],playCount:2,
   key:'j',keyLabel:'正确 (J)',rtMs:245.5,rtDefinition:'response-open-to-handler-performance-ms/v1',
   timing:{timeOrigin:1,preparedPerfMs:10,responseOpenPerfMs:100,keyEventPerfMs:340,keyHandledPerfMs:345.5,visualFramePerfMs:null,audioMapping:{audioSeconds:1,performanceMs:50,bracketMs:1},planned:[{role:'X',pass:1,startAudioSeconds:1,endAudioSeconds:1.5,scheduledAtAudioSeconds:.9,scheduledAtPerfMs:40,scheduleLateByMs:0,outputStartEstimatePerfMs:55}],observedEnded:[],endDetectedPerfMs:99,responseDelayFromMappedEndMs:1,outputTimestamp:null},
   reason:null,startedAt:'2026-11-27T10:00:01Z',finishedAt:'2026-11-27T10:00:03Z',
  }],events:[],environment:{},exportRequestedRevision:null,exportConfirmedRevision:null,
 } as Session;
 const rows=eprimeResultRows(s);
 assert.equal(rows[0][0],'ExperimentName');
 assert.equal(rows[1][1],'S01');
 assert.equal(rows[1][rows[0].indexOf('PlayCount')],2);
 assert.equal(rows[1][rows[0].indexOf('Stimulus.CRESP')],'j');
 assert.equal(rows[1][rows[0].indexOf('Stimulus.RESP')],'j');
 assert.equal(rows[1][rows[0].indexOf('Stimulus.ACC')],1);
 assert.equal(rows[1][rows[0].indexOf('Stimulus.RT')],245.5);
 const text=await resultsBlob(s,'eprime').text();
 assert(text.includes('\tStimulus.ACC\tStimulus.RT\t'));
 assert(text.includes('\t1\t245.5\t'));
});

test('E-Prime prefers the exact relative path, resolves a matching hash, and preserves ambiguity',()=>{
 const p=defaults();
 const a={...asset('v.wav','X'),path:'folder A/v.wav'};
 const b={...asset('v.wav','X','b'.repeat(64)),path:'folder B/v.wav'};
 p.assets=[a,b];
 const ref=(path:string,hash='')=>readEPrimeList(new TextEncoder().encode('Stimulus\tSHA256_X\n'+path+'\t'+hash).buffer,p).trials[0].stimuli.X;
 assert.equal(ref('.\\folder A\\v.wav')?.id,a.id);
 assert.equal(ref('v.wav')?.id,null);
 assert.equal(ref('v.wav',b.hash.toUpperCase())?.id,b.id);
 assert.equal(ref(a.path,'c'.repeat(64))?.id,null);
});
