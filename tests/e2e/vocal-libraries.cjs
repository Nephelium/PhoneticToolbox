const {importIpaFixture}=require('./vocal-ipa-fixture.cjs');
// Real UI and Wasm, owned loopback service and Chrome profile.
const fs=require('node:fs/promises'),path=require('node:path'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require(path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const [origin,out,scratch]=process.argv.slice(2);
(async()=>{
 const ctx=await chromium.launchPersistentContext(path.join(scratch,'chrome'),{channel:'chrome',headless:true,viewport:{width:1600,height:1050},acceptDownloads:true,args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 const page=await ctx.newPage(),errors=[],checks=[],evidence={};let frame;page.setDefaultTimeout(45000);
 const announcements=p=>p.addLocatorHandler(p.getByRole('dialog',{name:'公告'}),dialog=>dialog.getByRole('button',{name:'知道了'}).click());
 await announcements(page);
 page.on('pageerror',e=>errors.push(e.message));
 await page.addInitScript(()=>{window.qaSound=[];window.qaOps=[];window.qaSaves=[];const start=AudioBufferSourceNode.prototype.start;AudioBufferSourceNode.prototype.start=function(...args){const y=this.buffer?.getChannelData(0),tail=y?.subarray(Math.floor(y.length/2));window.qaSound.push({samples:this.buffer?.length,state:this.context.state,rms:tail?Math.sqrt(tail.reduce((sum,v)=>sum+v*v,0)/tail.length):0});return start.apply(this,args);};const post=Worker.prototype.postMessage;Worker.prototype.postMessage=function(value,...args){if(value?.op)window.qaOps.push(value.op);if(value?.op==='keyframes')window.qaSaves.push(value.body.global_controls);return post.call(this,value,...args);};});
 const fields=JSON.parse(await fs.readFile(process.env.PTB_VOCAL_QA_FIELDS,'utf8')),saved=new Map();
 await ctx.route('**/api/v1/preferences**',async route=>{const module=new URL(route.request().url()).pathname.split('/')[4];if(!module)return route.fulfill({json:{modules:[...saved.values()],allowed_fields:fields}});if(route.request().method()==='PATCH'){const value=route.request().postDataJSON();saved.set(module,{module,revision:(saved.get(module)?.revision||0)+1,values:{...saved.get(module)?.values,...value.values}});}return route.fulfill({json:saved.get(module)||{module,revision:0,values:{}}});});
 const check=name=>{checks.push(name);console.log('PASS',name);};
 // Run bridge polling in the page's main world: importing platform.js in
 // Playwright's isolated waitForFunction world creates a second request-ID counter.
 const waitState=async(fn,arg)=>{const end=Date.now()+45000;while(Date.now()<end){if(await frame.evaluate(fn,arg))return;await new Promise(r=>setTimeout(r,100));}throw Error('Saved state did not settle');};
 const settled=()=>frame.waitForFunction(()=>document.body.dataset.posePending==='false');
 const call=(op,body={})=>frame.evaluate(async([op,body])=>(await import('./platform.js')).request(op,body),[op,body]);
 const snap=()=>frame.evaluate(async()=>{const {viewer}=await import('./app.js');return {shape:viewer.state.tongue_shape,lip:viewer.state.lip_shape,params:viewer.state.params,limited:viewer.state.limited,handles:Object.fromEntries(viewer.handles().map(h=>[h.name,h.p]))};});
 const drag=async(name,dx,dy)=>{const node=frame.locator('[data-handle="'+name+'"]'),p=await node.evaluate(e=>{const t=e.getScreenCTM();return {x:t.e,y:t.f};}),box=await page.locator('iframe[title="生理参数合成"]').boundingBox();await page.mouse.move(p.x+box.x,p.y+box.y);await page.mouse.down();await page.mouse.move(p.x+box.x+dx,p.y+box.y+dy,{steps:8});await page.mouse.up();await settled();};
 try{
  await page.goto(origin+'/app/');await page.getByLabel('登录名',{exact:true}).fill('vocal-qa');await page.getByLabel('密码',{exact:true}).fill('vocal-qa-local-password');await page.getByRole('button',{name:'登录',exact:true}).click();await page.locator('#tool-sidebar').getByRole('button',{name:'生理参数合成',exact:true}).click();
  frame=await(await page.locator('iframe[title="生理参数合成"]').elementHandle()).contentFrame();await frame.waitForFunction(()=>['ready','failed'].includes(document.body?.dataset.engineState));assert.equal(await frame.locator('body').getAttribute('data-engine-state'),'ready',await frame.locator('#loadIndicator').innerText());await settled();
  evidence.meta=await call('meta');assert.equal(evidence.meta.execution,'browser-wasm');assert.equal(Number(await frame.locator('#f0Range').inputValue()),120);

  const initial=await call('library/load');assert.equal(initial.factory_seeded,true);
  assert.deepEqual(initial.sets.map(s=>s.presets.length),[218,100]);
  await frame.locator('#customPreset').click();
  if(process.env.PTB_M10_FACTORY_ONLY==='1'){
   await frame.locator('#presetSet').selectOption('jlw-pinyin-refit');
   await frame.locator('#presetStatus').filter({hasText:'普通话拼音'}).waitFor();
   await frame.locator('#presetSetDelete').click();await frame.locator('#presetSetDelete').click();
   await waitState(async()=>!(await (await import('./platform.js')).request('library/load')).sets.some(s=>s.id==='jlw-pinyin-refit'));
   await page.reload();await page.locator('#tool-sidebar [data-module-id="M10"]').click();
   frame=await(await page.locator('iframe[title="生理参数合成"]').elementHandle()).contentFrame();
   await frame.waitForFunction(()=>document.body.dataset.engineState==='ready');
   assert.equal((await call('library/load')).sets.length,1);await frame.locator('#customPreset').click();await frame.locator('#presetShare').click();
   await frame.locator('#packFactoryKind').selectOption('pinyin');await frame.locator('#packFactoryBundled').click();
   await frame.locator('#packStatus').filter({hasText:'尚未写入'}).waitFor();
   await frame.locator('#packImport').click();await frame.locator('#packStatus').filter({hasText:'新增 100 个'}).waitFor();
   const result=await call('library/load');assert.equal(result.active,'jlw-pinyin-refit');assert.equal(result.sets.length,2);
   check('Wasm offline defaults, confirmed deletion, IndexedDB reload and selective pack import with canonical bank ID');
   await page.screenshot({path:path.join(out,'restored-factory.png')});
   await fs.writeFile(path.join(out,'factory.json'),JSON.stringify({checks,errors,counts:result.sets.map(s=>s.presets.length)}));assert.deepEqual(errors,[]);return;
  }
  await frame.locator('#presetSetName').fill('个人空套装');await frame.locator('#presetSetCreate').click();
  await frame.locator('#presetStatus').filter({hasText:'当前套装：个人空套装'}).waitFor();
  await frame.locator('#presetCancel').click();
  const savePose=async(name,f0)=>{await frame.locator('#tab-sound').click();await frame.locator('#f0Range').evaluate((e,n)=>{e.value=String(n)},f0);await frame.locator('#f0Range').dispatchEvent('input');await settled();await frame.locator('#tab-organs').click();await frame.locator('#savePreset').click();await frame.locator('#presetInputButton').click();await frame.locator('#presetInput').fill(name);await frame.locator('#presetInputSave').click();await frame.locator('#presetDialog').waitFor({state:'hidden'});};
  await savePose('s',130);await savePose('a i',131);await frame.locator('#customPreset').click();await frame.locator('#presetSetName').fill('甲老师');await frame.locator('#presetSetRename').click();await frame.locator('#presetStatus').filter({hasText:'当前套装：甲老师'}).waitFor();
  const originalLibrary=await call('library/load'),originalId=originalLibrary.active;
  await frame.locator('#presetSetName').fill('乙老师');await frame.locator('#presetSetCreate').click();await frame.locator('#presetStatus').filter({hasText:'当前套装：乙老师'}).waitFor();assert.equal((await call('presets/load')).length,0);const secondId=(await call('library/load')).active;await frame.locator('#presetCancel').click();
  await savePose('s',220);await frame.locator('#customPreset').click();await frame.locator('#presetSetName').fill('乙老师副本');await frame.locator('#presetSetCopy').click();await frame.locator('#presetStatus').filter({hasText:'当前套装：乙老师副本'}).waitFor();assert.equal((await call('presets/load'))[0].f0,220);
  await frame.locator('#presetSet').selectOption(originalId);await frame.locator('#presetStatus').filter({hasText:'当前套装：甲老师'}).waitFor();assert.deepEqual((await call('presets/load')).map(p=>p.f0),[130,131]);
  await frame.locator('#presetCancel').click();await frame.locator('#tab-motion').click();assert.deepEqual(await importIpaFixture(page,frame,'s'),[]);await frame.waitForFunction(()=>document.querySelectorAll('.pose-card').length===1);assert.equal((await call('keyframes/load')).frames[0].f0,130);
  await frame.locator('#tab-organs').click();await frame.locator('#customPreset').click();await frame.locator('#presetSet').selectOption(secondId);await frame.locator('#presetStatus').filter({hasText:'当前套装：乙老师'}).waitFor();await frame.locator('#presetCancel').click();await frame.locator('#tab-motion').click();assert.deepEqual(await importIpaFixture(page,frame,'s',{append:true}),[]);await frame.waitForFunction(()=>document.querySelectorAll('.pose-card').length===2);assert.deepEqual((await call('keyframes/load')).frames.map(p=>p.f0),[130,220]);check('create/copy/rename/switch sets; same IPA uses selected set and existing frames retain their source');
  await frame.locator('#tab-organs').click();await frame.locator('#customPreset').click();await frame.locator('#presetSet').selectOption(originalId);await frame.locator('#presetStatus').filter({hasText:'当前套装：甲老师'}).waitFor();await frame.locator('#presetShare').click();await frame.waitForFunction(()=>!document.querySelector('#packOwn').disabled);const download=page.waitForEvent('download');await frame.locator('#packExport').click();const pack=JSON.parse(await fs.readFile(await(await download).path(),'utf8'));assert.equal(pack.version,3);assert.deepEqual(pack.presets.map(p=>p.name),['s','a i']);check('internal-space name saves and exports consistently');
  const legacy={...pack,version:2,geometry_method:'m10/r20',title:'旧研究者构型'};
  const choose=page.waitForEvent('filechooser');await frame.locator('#packOpen').click();await(await choose).setFiles({name:'old.ptb-poses.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(legacy))});await frame.locator('#packStatus').filter({hasText:'尚未写入'}).waitFor();assert.equal(await frame.locator('#packTarget').inputValue(),'new');assert(await frame.locator('#packImport').isDisabled());assert.equal((await call('library/load')).sets.length,5);
  await page.screenshot({path:path.join(out,'old-pack-confirmation.png')});await frame.locator('#packRecompute').check();await frame.locator('#packImport').click();await frame.locator('#packStatus').filter({hasText:'新增 2 个'}).waitFor();let library=await call('library/load');assert.equal(library.sets.length,6);assert.equal(library.sets.find(s=>s.id===library.active).name,'旧研究者构型');assert.deepEqual(library.sets.find(s=>s.id===originalId),originalLibrary.sets.find(s=>s.id===originalId));check('R20 preview makes no write; explicit recompute imports a separate named set');
  await frame.locator('#packClose').click();await frame.locator('summary').filter({hasText:'管理已存构型'}).click();await frame.getByLabel('构型名称 a i',{exact:true}).fill('a u');await frame.locator('.preset-name-row').nth(1).getByRole('button',{name:'保存名称'}).click();await frame.locator('#presetStatus').filter({hasText:'构型名称已保存'}).waitFor();assert.equal((await call('presets/load'))[1].name,'a u');
  for(const theme of ['light','dark']){
   await frame.locator('#presetCancel').click();await page.locator('button[title=设置]').click();await page.locator('[data-preview-mode='+theme+']').click();await page.locator('#tab-M10').click();await frame.locator('#customPreset').click();await frame.waitForFunction(theme=>document.documentElement.dataset.theme===theme,theme);await frame.getByRole('button',{name:'删除构型 s',exact:true}).click();
   for(const [width,height] of [[1600,1050],[1000,760],[800,600]]){
    await page.setViewportSize({width,height});
    const layout=await frame.locator('.preset-libraries').evaluate(root=>{
     const list=root.querySelector('#presetNames'),bounds=root.getBoundingClientRect(),controls=[...root.querySelectorAll('input,select,button')].filter(e=>e.getClientRects().length);
     const luminance=color=>color.match(/[\d.]+/g).slice(0,3).map(Number).map(v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4;}).reduce((sum,v,i)=>sum+v*[.2126,.7152,.0722][i],0);
     const contrast=(foreground,background)=>{const a=luminance(foreground),b=luminance(background);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);};
     const confirm=getComputedStyle(root.querySelector('[data-confirm-delete]')),label=getComputedStyle(root.querySelector('.preset-library-toolbar>label'));
     return {overflow:list.scrollWidth-list.clientWidth,inside:controls.every(e=>{const r=e.getBoundingClientRect();return r.left>=bounds.left&&r.right<=bounds.right;}),borders:controls.filter(e=>e.tagName==='INPUT'||e.tagName==='SELECT').map(e=>({style:getComputedStyle(e).borderTopStyle,radius:parseFloat(getComputedStyle(e).borderTopLeftRadius)})),contrast:{confirm:contrast(confirm.color,confirm.backgroundColor),label:contrast(label.color,getComputedStyle(root).backgroundColor)}};
    });
    assert(layout.overflow<=1,JSON.stringify(layout));assert(layout.inside,JSON.stringify(layout));assert(layout.borders.every(b=>b.style==='solid'&&b.radius>=6));assert(Object.values(layout.contrast).every(v=>v>=4.5),JSON.stringify(layout));
    (evidence.layout??=[]).push({theme,width,height,...layout});
    await frame.locator('.preset-libraries').screenshot({path:path.join(out,`library-panel-${theme}-${width}.png`)});
   }
   await page.setViewportSize({width:1600,height:1050});await page.screenshot({path:path.join(out,'libraries-'+theme+'.png')});await frame.locator('.preset-delete-confirmation').getByRole('button',{name:'取消',exact:true}).click();
   assert.equal(await frame.getByRole('button',{name:'删除构型 s',exact:true}).evaluate(e=>e===document.activeElement),true);
  }
  check('light/dark library toolbar and deletion confirmation fit 1600/1000/800 px, styled fields and cancel keyboard focus');
  await frame.locator('#presetCancel').click();await savePose('a',132);await frame.locator('#customPreset').click();await frame.locator('#presetFavorites').click();
  const own=await call('presets/load'),ownA=own.find(p=>p.name==='a'),ownS=own.find(p=>p.name==='s');
  for(const p of [ownA,ownS]){await frame.locator('[data-common-id="'+p.id+'"]').click();await frame.waitForFunction(id=>document.querySelector('[data-common-id="'+id+'"]').getAttribute('aria-pressed')==='true'&&!document.querySelector('#presetFavorites').disabled,p.id);}
  const beforeDelete=await call('library/load'),framesBefore=await call('keyframes/load'),poseBefore=await snap();
  const durable=()=>page.evaluate(()=>new Promise((resolve,reject)=>{const open=indexedDB.open('ptb-research-files-v1');open.onerror=()=>reject(open.error);open.onsuccess=()=>{const db=open.result,r=db.transaction('values').objectStore('values').getAll();r.onsuccess=()=>{db.close();resolve(r.result.filter(v=>v.key.endsWith('vocal-profile-v1')));};};}));
  await frame.getByRole('button',{name:'删除构型 a',exact:true}).click();await frame.locator('.preset-delete-confirmation').getByRole('button',{name:'取消',exact:true}).click();assert.deepEqual(await call('library/load'),beforeDelete);
  const beforeBytes=await durable();await page.evaluate(()=>{const original=IDBObjectStore.prototype.put;window.qaFailProfile=true;IDBObjectStore.prototype.put=function(value,...args){if(window.qaFailProfile&&value.key?.endsWith('vocal-profile-v1')){window.qaFailProfile=false;this.transaction.abort();return {};}return original.call(this,value,...args);};});
  await frame.getByRole('button',{name:'删除构型 a',exact:true}).click();await frame.getByRole('button',{name:'确认删除',exact:true}).click();await frame.locator('#presetStatus').filter({hasText:'删除失败'}).waitFor();
  assert.equal(await page.evaluate(()=>qaFailProfile),false);assert.deepEqual(await durable(),beforeBytes);assert.deepEqual(await call('library/load'),beforeDelete);assert.equal(await frame.locator('.preset-name-row').count(),3);assert.equal(await frame.locator('[data-common-id="'+ownA.id+'"]').getAttribute('aria-pressed'),'true');
  await frame.getByRole('button',{name:'确认删除',exact:true}).click();await frame.locator('#presetStatus').filter({hasText:'已删除 /a/'}).waitFor();
  assert.deepEqual((await call('presets/load')).map(p=>p.name),['s','a u']);assert.equal(await frame.locator('#presets [data-preset="'+ownA.id+'"]').count(),0);assert.equal(await frame.locator('#presets [data-preset="'+ownS.id+'"]').count(),1);
  assert.deepEqual(await snap(),poseBefore);assert.equal(await frame.locator('#f0Range').inputValue(),'132');assert.deepEqual(await call('keyframes/load'),framesBefore);
  assert.deepEqual((await call('library/load')).sets.filter(s=>s.id!==beforeDelete.active),beforeDelete.sets.filter(s=>s.id!==beforeDelete.active));check('deletion cancel and real IndexedDB failure preserve state; retry removes only selected preset and favorite, retaining editor/frames/other sets');
  await frame.locator('#presetFavorites').click();assert(await frame.locator('[data-ipa="a"]').isDisabled());check('deleted symbol stays unavailable without a hidden builtin fallback');
  for(const name of ['a u','s']){await frame.getByRole('button',{name:'删除构型 '+name,exact:true}).click();await frame.getByRole('button',{name:'确认删除',exact:true}).click();await frame.locator('#presetStatus').filter({hasText:'已删除 /'+name+'/'}).waitFor();}
  assert.equal(await frame.locator('#customPresetSymbols button').count(),0);assert.equal(await frame.locator('.preset-name-row').count(),0);assert.match(await frame.locator('#presetNames').innerText(),/尚未保存/);assert.deepEqual(await call('presets/load'),[]);assert(!(await call('favorites/load')).includes(ownS.id));assert.deepEqual(await call('keyframes/load'),framesBefore);check('custom symbol and last saved pose disappear, empty set remains usable');
  await frame.locator('#presetCancel').click();const expected=await call('library/load'),sequence=await call('keyframes/load');
  // Real fresh tab: sessionStorage is empty; authenticate the same account if needed.
  await page.close();const next=await ctx.newPage();await announcements(next);next.setDefaultTimeout(45000);next.on('pageerror',e=>errors.push(e.message));await next.goto(origin+'/app/');await Promise.race([next.getByLabel('登录名',{exact:true}).waitFor(),next.locator('#tool-sidebar').waitFor()]);if(await next.getByLabel('登录名',{exact:true}).isVisible()){await next.getByLabel('登录名',{exact:true}).fill('vocal-qa');await next.getByLabel('密码',{exact:true}).fill('vocal-qa-local-password');await next.getByRole('button',{name:'登录',exact:true}).click();}await next.locator('#tool-sidebar').getByRole('button',{name:'生理参数合成',exact:true}).click();frame=await(await next.locator('iframe[title="生理参数合成"]').elementHandle()).contentFrame();await frame.waitForFunction(()=>['ready','failed'].includes(document.body?.dataset.engineState));assert.equal(await frame.locator('body').getAttribute('data-engine-state'),'ready',await frame.locator('#loadIndicator').innerText());await settled();assert.deepEqual(await call('library/load'),expected);assert.deepEqual(await call('keyframes/load'),sequence);assert.equal((await call('meta')).execution,'browser-wasm');check('close original tab and reopen: factory and custom sets, active choice and sequence restored from real IndexedDB');
  await next.screenshot({path:path.join(out,'reopened.png')});assert.deepEqual(errors,[]);await fs.writeFile(path.join(out,'libraries.json'),JSON.stringify({success:true,checks,errors,layout:evidence.layout,sets:expected.sets.map(s=>({name:s.name,count:s.presets.length}))},null,2));
 }catch(error){if(!page.isClosed())await page.screenshot({path:path.join(out,'failure.png')});await fs.writeFile(path.join(out,'failure.json'),JSON.stringify({error:String(error),errors,checks,state:frame?await frame.locator('body').innerText().catch(()=>null):null},null,2));throw error;}
 finally{await ctx.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
