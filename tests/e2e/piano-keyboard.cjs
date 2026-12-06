// Native Chrome wheel/key gestures against the same public piano module and CSS.
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),{spawnSync}=require('node:child_process'),{createHash}=require('node:crypto');
const root=path.resolve(__dirname,'../..');
(async()=>{
 const out=path.join(root,'output/validation/piano-keyboard','chrome-'+Date.now()),scratch=path.join(out,'scratch');await fs.mkdir(scratch,{recursive:true});
 const write=(name,value)=>fs.writeFile(path.join(out,name),JSON.stringify(value,null,2)+'\n');
 const marker={schema:'ptb-test-run/1',owner_pid:process.pid,state:'active',started_at:new Date().toISOString(),recipe:'Owned Chrome profile, native Shift+wheel, real note key audition, three button materials and two themes'};await write('run.json',marker);
 let server,browser;const report={success:false,checks:[],errors:[]};
 try{
  const {createServer}=await import(pathToFileURL(path.join(root,'frontend/node_modules/vite/dist/node/index.js')));server=await createServer({root:path.join(root,'frontend'),server:{host:'127.0.0.1',port:0,watch:null},optimizeDeps:{noDiscovery:true}});await server.listen();
  const {chromium}=require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
  browser=await chromium.launchPersistentContext(path.join(scratch,'profile'),{executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,viewport:{width:1440,height:900}});
  const page=await browser.newPage();page.on('pageerror',e=>report.errors.push(e.message));await page.goto(server.resolvedUrls.local[0]+'tests/piano-keyboard.html');
  const viewport=page.locator('.piano-viewport');await page.locator('[data-midi="64"]').waitFor();
  assert.equal(await page.locator('.piano-keys button').count(),88);
  for(const theme of ['light','dark'])for(const material of ['solid','glass'])for(const mode of ['all','plain','auto']){
   await page.evaluate(({theme,material,mode})=>{Object.assign(document.documentElement.dataset,{theme,buttonMaterial:material,buttonStyle:mode});},{theme,material,mode});
   const colors=await page.evaluate(()=>['.piano-white','.piano-black'].map(s=>{const c=getComputedStyle(document.querySelector(s));return [c.backgroundImage,c.color,c.boxShadow];}));
   assert.match(colors[0][0],/linear-gradient/);assert.match(colors[1][0],/linear-gradient/);assert.notEqual(colors[0][1],colors[1][1]);assert.notEqual(colors[0][2],'none');
  }
  const before=await viewport.evaluate(e=>e.scrollLeft);await viewport.hover();await page.keyboard.down('Shift');await page.mouse.wheel(0,250);await page.keyboard.up('Shift');await page.waitForTimeout(150);
  const after=await viewport.evaluate(e=>e.scrollLeft);assert.notEqual(after,before);report.wheel={before,after};
  await viewport.evaluate(e=>e.scrollLeft=0);await page.keyboard.down('Shift');await page.mouse.wheel(0,500);await page.keyboard.up('Shift');await page.waitForTimeout(150);
  const key=page.locator('[data-midi="64"]');await key.scrollIntoViewIfNeeded();await key.click({position:{x:12,y:95}});
  await page.waitForFunction(()=>document.querySelector('#keyboard').dataset.audition==='playing');assert(Math.abs((await page.evaluate(()=>notes.at(-1)))-329.6275569)<.001);
  await page.screenshot({path:path.join(out,'piano-dark.png')});report.checks.push('88 keys, native Shift+wheel horizontal movement, E4 key audition and assignment, black/white materials under 12 theme/button combinations');assert.deepEqual(report.errors,[]);report.success=true;
 }finally{
  await browser?.close();await server?.close();await write('report.json',report);
  const files=[];async function inventory(dir){for(const e of await fs.readdir(dir,{withFileTypes:true})){assert(!e.isSymbolicLink());const p=path.join(dir,e.name);if(e.isDirectory())await inventory(p);else{const b=await fs.readFile(p);files.push({path:path.relative(scratch,p),bytes:b.length,sha256:createHash('sha256').update(b).digest('hex')});}}}await inventory(scratch);await write('scratch-manifest.json',{schema:'ptb-test-scratch-files/1',files});marker.state='ready';marker.test_outcome=report.success?'completed':'failed';await write('run.json',marker);
  const cleanup=spawnSync('powershell.exe',['-NoProfile','-ExecutionPolicy','Bypass','-File',path.join(root,'scripts/cleanup_test_scratch.ps1'),'-RunDirectory',out],{encoding:'utf8',windowsHide:true});if(cleanup.status)throw Error('Owned scratch cleanup failed');console.log('REPORT='+path.join(out,'report.json'));
 }
})().catch(e=>{console.error(e);process.exitCode=1;});
