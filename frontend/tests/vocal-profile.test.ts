import test from 'node:test';
import assert from 'node:assert/strict';
import {webVocalPort} from '../src/platform/vocal.ts';
import {LocalAssets,MemoryAssetDatabase} from '../src/platform/local-assets.ts';
import {parseVocalProfile,vocalProfileStore,type VocalProfileStore} from '../src/platform/vocal-profile.ts';

const originals=new Map(['window','AudioContext','sessionStorage'].map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]));
let legacy:string|null=null;
test.before(()=>{
 Object.defineProperty(globalThis,'window',{configurable:true,value:{addEventListener(){},removeEventListener(){}}});
 Object.defineProperty(globalThis,'AudioContext',{configurable:true,value:class {}});
 Object.defineProperty(globalThis,'sessionStorage',{configurable:true,value:{getItem(){return legacy;}}});
});
test.after(()=>{for(const [k,d] of originals)if(d)Object.defineProperty(globalThis,k,d);else Reflect.deleteProperty(globalThis,k);});
const fresh=()=>({version:1,active:'default',sets:[{id:'default',name:'默认构型',presets:[] as any[],favorites:['a']}]});
// Storage/queue fixture only. Real core validation and synthesis are covered in
// parity and owned Chrome/Qt acceptance, not inferred from this fake executor.
class Runtime {
 speaker='JD2';models:any={};audio:any={volume:.8,gain_db:0,device:'browser'};perturbation:any=null;
 get model(){return this.models[this.speaker]??=( {library:fresh(),sequence:{frames:[],pitch_curve:[]}} );}
 async request(op:string,b:any={}){
  if(op==='meta')return {speaker:this.speaker,speaker_options:['JD2','JD2-2D','W02','W02-2D'],audio_settings:{...this.audio}};
  if(op==='speaker/select'){this.speaker=b.speaker;return {speaker:this.speaker};}
  if(op==='library/male-sets')return {speaker:this.speaker.replace('W02','JD2'),sets:fresh().sets};
  if(op==='library/edit'&&b.action==='adapt-male'){
   assert.equal(b.source_snapshot.speaker,this.speaker.replace('W02','JD2'));
   const source=structuredClone(b.source_snapshot.set);
   this.model.library.sets.push({...source,id:'adapted',name:b.name});
   this.model.library.active='adapted';return structuredClone(this.model.library);
  }
  if(op==='library/load')return structuredClone(this.model.library);
  if(op==='library/save'){if(!b.sets)throw Error('invalid library');this.model.library=structuredClone(b);return structuredClone(b);}
  if(op==='presets/save'){this.model.library.sets[0].presets=structuredClone(b.presets);return b.presets;}
  if(op==='favorites/save'){this.model.library.sets[0].favorites=b.ids;return b.ids;}
  if(op==='keyframes/load')return structuredClone(this.model.sequence);
  if(op==='keyframes'){this.model.sequence=structuredClone(b);return {saved:b.frames.length};}
  if(op==='audio/settings'){this.audio={...this.audio,...b};return this.audio;}
  if(op==='source/perturbation'){this.perturbation=structuredClone(b.perturbation);return b;}
  return {};
 }
 close(){}
}
const port=(store:VocalProfileStore,runtime=new Runtime())=>({runtime,port:webVocalPort(async()=>{throw Error('unexpected server');},'project','workspace',()=>runtime,store)});
const changed=(label:string)=>{const l=fresh();l.sets[0]!.name=label;return l;};

test('malformed and rejected saved profiles offer recovery through a stable flag without overwriting bytes',async()=>{
 for(const raw of ['{invalid',JSON.stringify({library:{invalid:true}})]){
  let writes=0;const a=port({read:async()=>raw,write:async()=>{writes++;}});
  await assert.rejects(a.port.request('meta'),(error:any)=>error instanceof Error&&error.recoveryAvailable===true);
  assert.equal(writes,0);await a.port.close();
 }
});

test('saved libraries survive disposal and a new workspace; account/project scopes stay separate',async()=>{
 const db=new MemoryAssetDatabase(),store=vocalProfileStore(new LocalAssets('owner','project',db));
 const a=port(store);await a.port.request('library/save',changed('甲'));await a.port.close(true);
 const b=port(store);await b.port.request('meta');assert.equal((await b.port.request('library/load')).sets[0].name,'甲');await b.port.close();
 for(const [owner,project] of [['other','project'],['owner','other']])assert.equal(await vocalProfileStore(new LocalAssets(owner!,project!,db)).read(),undefined);
});
test('preset deletion commits with favorites, rolls back on quota failure and survives reopening',async()=>{
 const base=vocalProfileStore(new LocalAssets('delete-owner','project',new MemoryAssetDatabase()));let fail=false;
 const store={read:()=>base.read(),write:async(e:any,v:any)=>{if(fail)throw Error('quota');await base.write(e,v);}};
 const a=port(store),original=fresh();original.sets[0]!.presets=[{id:'own-a',name:'a'},{id:'own-i',name:'i'}];original.sets[0]!.favorites=['a','own-a','own-i'];
 original.sets.push({...structuredClone(original.sets[0]!),id:'copy',name:'副本'});
 await a.port.request('library/save',original);await a.port.request('keyframes',{frames:[{name:'a',f0:120}]});
 const before=await base.read(),next=structuredClone(original);next.sets[0]!.presets.splice(0,1);next.sets[0]!.favorites=['a','own-i'];fail=true;
 await assert.rejects(a.port.request('library/save',next),/quota/);
 assert.equal(await base.read(),before);assert.deepEqual(await a.port.request('library/load'),original);
 fail=false;assert.deepEqual(await a.port.request('library/save',next),next);
 await a.port.close();const reopened=port(store);await reopened.port.request('meta');assert.deepEqual(await reopened.port.request('library/load'),next);
 assert.deepEqual(await reopened.port.request('keyframes/load'),{frames:[{name:'a',f0:120}]});await reopened.port.close();
});
test('quota failure rolls back native state and the following queued write still succeeds',async()=>{
 const base=vocalProfileStore(new LocalAssets('owner','project',new MemoryAssetDatabase()));let writes=0;
 const a=port({read:()=>base.read(),write:async(e,v)=>{if(++writes===1)throw Error('quota');await base.write(e,v);}});
 const first=assert.rejects(a.port.request('library/save',changed('失败')),/quota/);
 const second=a.port.request('library/save',changed('成功'));await first;await second;
 assert.equal(writes,2);assert.equal(JSON.parse((await base.read())!).models.JD2.library.sets[0].name,'成功');
 await a.port.close();
});
test('failed first audio write restores the native default and remains retryable',async()=>{
 let fail=true;const base=vocalProfileStore(new LocalAssets('owner','project',new MemoryAssetDatabase()));
 const a=port({read:()=>base.read(),write:async(e,v)=>{if(fail)throw Error('quota');await base.write(e,v);}});
 await assert.rejects(a.port.request('audio/settings',{volume:.3}),/quota/);assert.equal(a.runtime.audio.volume,.8);
 fail=false;await a.port.request('audio/settings',{volume:.4});assert.equal(a.runtime.audio.volume,.4);await a.port.close();
});
test('stale window cannot replace a newer library and rollback restores its previous view',async()=>{
 const store=vocalProfileStore(new LocalAssets('owner','project',new MemoryAssetDatabase())),a=port(store),b=port(store);
 await a.port.request('meta');await b.port.request('meta');await a.port.request('library/save',changed('新记录'));
 await assert.rejects(b.port.request('library/save',changed('过期覆盖')),/另一窗口/);
 assert.equal((await b.port.request('library/load')).sets[0].name,'默认构型');assert.equal(JSON.parse((await store.read())!).models.JD2.library.sets[0].name,'新记录');
 await a.port.close();await b.port.close();
});
test('legacy adoption never overrides a durable record; malformed source bytes remain intact',async()=>{
 const assets=new LocalAssets('owner','project',new MemoryAssetDatabase()),store=vocalProfileStore(assets);
 legacy=JSON.stringify({presets:[{id:'old',name:'a i'}],favorites:['a'],sequence:{frames:[]}});
 const a=port(store);await a.port.request('meta');assert.equal(a.runtime.model.library.sets[0].presets[0].name,'a i');await a.port.close();
 legacy='broken legacy';const b=port(store);await b.port.request('meta');assert.equal(b.runtime.model.library.sets[0].presets[0].name,'a i');await b.port.close();legacy=null;
 for(const raw of ['{broken',JSON.stringify({library:{bad:true}})]){
  await assets.setValue('vocal-profile-v1',raw);const c=port(store);await assert.rejects(c.port.request('meta'),/恢复副本/);assert.equal(await store.read(),raw);await c.port.close();
 }
});
test('speaker-specific sets and keyframes round trip through a new executor',async()=>{
 const store=vocalProfileStore(new LocalAssets('owner','project',new MemoryAssetDatabase())),a=port(store);
 await a.port.request('library/save',changed('男声'));await a.port.request('keyframes',{frames:[{f0:123}]});
 await a.port.request('speaker/select',{speaker:'W02'});await a.port.request('library/save',changed('女声'));await a.port.close();
 const b=port(store);await b.port.request('meta');assert.equal(b.runtime.speaker,'W02');assert.equal((await b.port.request('library/load')).sets[0].name,'女声');
 await b.port.request('speaker/select',{speaker:'JD2'});assert.equal((await b.port.request('library/load')).sets[0].name,'男声');assert.equal((await b.port.request('keyframes/load')).frames[0].f0,123);await b.port.close();
});

test('male planar profile is independent, survives reopening and rolls back a failed model switch',async()=>{
 const base=vocalProfileStore(new LocalAssets('planar-owner','project',new MemoryAssetDatabase()));let fail=false;
 const store={read:()=>base.read(),write:async(e:string|null,v:string)=>{if(fail)throw Error('quota');await base.write(e,v);}};
 const a=port(store);await a.port.request('library/save',changed('三维男声'));
 await a.port.request('keyframes',{frames:[{f0:123}]});
 fail=true;await assert.rejects(a.port.request('speaker/select',{speaker:'JD2-2D'}),/quota/);
 assert.equal(a.runtime.speaker,'JD2');assert.equal((await a.port.request('library/load')).sets[0].name,'三维男声');
 fail=false;await a.port.request('speaker/select',{speaker:'JD2-2D'});
 assert.equal((await a.port.request('library/load')).sets[0].name,'默认构型');
 assert.deepEqual((await a.port.request('keyframes/load')).frames,[]);
 await a.port.request('library/save',changed('二维男声'));await a.port.request('keyframes',{frames:[{f0:189}]});await a.port.close();
 const b=port(store);await b.port.request('meta');assert.equal(b.runtime.speaker,'JD2-2D');
 assert.equal((await b.port.request('library/load')).sets[0].name,'二维男声');assert.equal((await b.port.request('keyframes/load')).frames[0].f0,189);
 await b.port.request('speaker/select',{speaker:'W02'});assert.equal((await b.port.request('library/load')).sets[0].name,'默认构型');
 await b.port.request('speaker/select',{speaker:'JD2'});assert.equal((await b.port.request('keyframes/load')).frames[0].f0,123);
 await b.port.request('speaker/select',{speaker:'W02-2D'});await b.port.request('library/save',changed('二维女声'));
 await b.port.request('keyframes',{frames:[{f0:217}]});
 await b.port.close();
 const c=port(store);await c.port.request('meta');assert.equal(c.runtime.speaker,'W02-2D');
 assert.equal((await c.port.request('library/load')).sets[0].name,'二维女声');assert.equal((await c.port.request('keyframes/load')).frames[0].f0,217);
 await c.port.request('speaker/select',{speaker:'W02'});assert.equal((await c.port.request('library/load')).sets[0].name,'默认构型');
 await c.port.close();
 for(const speaker of ['JD2','JD2-2D','W02','W02-2D'])assert.equal(parseVocalProfile(JSON.stringify({speaker,models:{[speaker]:{}}})).speaker,speaker);
 for(const raw of [{speaker:'JD2-2D-unknown'},{models:{unknown:{}}}])assert.throws(()=>parseVocalProfile(JSON.stringify(raw)));
});

test('female adaptation reads only the matching male bank after a fresh executor opens',async()=>{
 const db=new MemoryAssetDatabase(),store=vocalProfileStore(new LocalAssets('adapt-owner','project',db));
 const a=port(store);await a.port.request('library/save',changed('three'));
 await a.port.request('speaker/select',{speaker:'JD2-2D'});
 const two=changed('two');two.sets[0]!.presets.push({id:'x',name:'edited'});
 await a.port.request('library/save',two);
 await a.port.request('speaker/select',{speaker:'W02-2D'});await a.port.close();
 const b=port(store);await b.port.request('meta');
 assert.equal(b.runtime.models['JD2-2D'],undefined);
 const sources=await b.port.request('library/male-sets');
 assert.equal(sources.speaker,'JD2-2D');assert.deepEqual(sources.sets,[{name:'two',id:'default'}]);
 const result=await b.port.request('library/edit',{action:'adapt-male',id:'default',name:'copy'});
 assert.equal(result.sets[1].presets[0].name,'edited');
 const persisted=JSON.parse((await store.read())!);
 assert.deepEqual(persisted.models['JD2-2D'].library,two);
 assert.equal(persisted.models['W02-2D'].library.active,'adapted');
 assert.equal(persisted.models.JD2.library.sets.length,1);
 await b.port.close();
});
