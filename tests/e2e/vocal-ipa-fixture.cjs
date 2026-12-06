// Prepare exact scientific fixture durations with the public sequence API;
// import the result through the same portable document picker used by the UI.
async function importIpaFixture(page,frame,text,{duration,append=false}={}){
 const body=await frame.evaluate(async({text,duration,append})=>{
  const {request}=await import('./platform.js');
  const meta=await request('meta'),custom=await request('presets/load');
  let presets=custom;
  if(!meta.preset_library?.factory_seeded){
   const {builtinCatalog,applyBuiltinDefaults}=await import('./presets.js');
   applyBuiltinDefaults(meta,await(await fetch('./default-presets.json')).json());
   presets=[...builtinCatalog(meta),...custom];
  }
  const generated=await request('sequence/ipa',{text,presets,stop_timing:true,...(duration===undefined?{}:{duration})});
  if(generated.missing.length)return {missing:generated.missing};
  const previous=append?await request('keyframes/load'):{frames:[]};
  const frames=[...previous.frames,...generated.frames.map(p=>({...p,frame_id:crypto.randomUUID()}))];
  return {doc:await request('document/create',{...previous,frames}),count:frames.length};
 },{text,duration,append});
 if(body.missing)return body.missing;
 const picker=page.waitForEvent('filechooser');await frame.locator('#importFrames').click();
 await(await picker).setFiles({name:'sequence-fixture.ptb-vocal.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(body.doc))});
 await frame.waitForFunction(count=>document.querySelectorAll('.pose-card').length===count,body.count);
 return [];
}
module.exports={importIpaFixture};
