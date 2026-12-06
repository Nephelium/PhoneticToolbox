// Verify combined totals and timestamped/imported history in an owned browser.
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process'),{createHash}=require('node:crypto');
const root=path.resolve(__dirname,'..'),fixture=process.env.WEBSITE_STATS_FIXTURE;
const checkRefreshRace=Boolean(process.env.WEBSITE_STATS_RACE_CHECK);
const origin=process.env.WEBSITE_ORIGIN||'https://ptb-verification.invalid/';
const {chromium}=require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
async function main(){
 const out=path.join(root,'output/validation/website','download-stats-ui-'+Date.now()),scratch=path.join(out,'scratch');
 await fs.mkdir(scratch,{recursive:true});
 const write=(name,value)=>fs.writeFile(path.join(out,name),JSON.stringify(value,null,2)+'\n');
 const marker={schema:'ptb-test-run/1',owner_pid:process.pid,state:'active',recipe:'Combined download totals, unknown-time note and platform charts; three languages/two widths; no feedback or download requests'};
 await write('run.json',marker);let browser,race;const report={success:false,checks:[],errors:[]};
 try{
  browser=await chromium.launchPersistentContext(path.join(scratch,'profile'),{executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,reducedMotion:'reduce',userAgent:'Mozilla/5.0 PTB-Website-Verify'});
  if(fixture)await browser.route('**/*',async route=>{
   const url=new URL(route.request().url());
   if(url.origin!==new URL(origin).origin)return route.abort();
   try{
    const name=url.pathname==='/site-stats.json'?'preview-public.json':url.pathname==='/site-stats-history.json'?'preview-history.json':null;
    if(name&&race){
     let data;
     if(name==='preview-public.json')data=++race.summaries===1?race.earlier:race.latest;
     else{
      if(race.summaries>=2){race.secondHistory();await race.gate;}
      data=race.history;
     }
     return route.fulfill({status:200,contentType:'application/json',body:JSON.stringify(data)});
    }
    const file=name?path.join(fixture,name):path.resolve(root,'temporary-site','.'+decodeURIComponent(url.pathname)+(url.pathname.endsWith('/')?'index.html':''));
    assert(name||file.startsWith(path.join(root,'temporary-site')+path.sep));
    const types={'.html':'text/html; charset=utf-8','.js':'application/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json','.svg':'image/svg+xml','.png':'image/png','.jpg':'image/jpeg','.ttf':'font/ttf','.woff2':'font/woff2'};
    await route.fulfill({status:200,contentType:types[path.extname(file)]||'application/octet-stream',body:await fs.readFile(file)});
   }catch(error){await route.fulfill({status:404,body:''});}
  });
  const page=await browser.newPage();page.on('pageerror',e=>report.errors.push(e.message));
  page.on('request',r=>{assert(['GET','HEAD'].includes(r.method()),'Unexpected write request');});
  for(const language of ['zh','en','ja']){
   const response=page.waitForResponse(r=>new URL(r.url()).pathname==='/site-stats.json');
   await page.goto(origin+(language==='zh'?'':language+'/'));const data=await (await response).json();
   await page.waitForFunction(()=>document.querySelector('[data-stat="downloads"]').textContent!=='—');
   await page.waitForFunction(()=>document.querySelectorAll('[data-chart]')[1]?.querySelectorAll('.chart-line').length===3);
   const digits=async selector=>Number((await page.locator(selector).innerText()).replace(/[^0-9]/g,''));
   assert.equal(await digits('[data-stat="downloads"]'),data.downloads.total);
   for(const platform of ['windows','macos','ime'])assert.equal(await digits('[data-stat-platform="'+platform+'"]'),data.downloads[platform]);
   assert.equal(data.downloads.total,data.downloads.windows+data.downloads.macos+data.downloads.ime);
   assert.equal(await page.locator('[data-chart]').nth(1).locator('.chart-line').count(),3);
   await page.locator('[data-chart]').nth(1).locator('input').focus();
   await page.locator('[data-chart]').nth(1).locator('input').press('End');
   const current=await page.locator('[data-chart]').nth(1).locator('output').innerText();
   const currentWindows=data.downloads.windows;
   assert(current.includes(currentWindows.toLocaleString(language==='zh'?'zh-CN':language)),current);
   assert.deepEqual(current.split(' · ').slice(1).map(text=>Number(text.replace(/[^0-9]/g,''))),[data.downloads.windows,data.downloads.macos,data.downloads.ime]);
   assert(await page.locator('[data-stats-download-note]').isVisible());
   for(const width of [1200,390]){
    await page.setViewportSize({width,height:1000});await page.locator('.site-stats').scrollIntoViewIfNeeded();
    await page.evaluate(()=>document.fonts.ready);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.locator('.site-stats').screenshot({path:path.join(out,language+'-'+width+'.png'),animations:'disabled'});
   }
   report.checks.push({language,downloads:data.downloads,windowsAtChartEnd:currentWindows,widths:[1200,390]});
   if(checkRefreshRace){
    assert(fixture,'The refresh boundary check requires local fixtures');
    const sourceHistory=JSON.parse(await fs.readFile(path.join(fixture,'preview-history.json'),'utf8'));
    const generation1=new Date(Date.parse(data.updatedAt)+60000).toISOString();
    const generation2=new Date(Date.parse(data.updatedAt)+120000).toISOString();
    function nextSummary(increment,time){const value=structuredClone(data);for(const key of ['total','windows','portable'])value.downloads[key]+=increment;value.updatedAt=value.historyUpdatedAt=time;return value;}
    const nextHistory=structuredClone(sourceHistory);nextHistory.updatedAt=generation2;
    for(const point of nextHistory.points)if(point[2]!=null)point[2]+=2;
    let release,secondHistory;const gate=new Promise(resolve=>release=resolve),reachedSecondHistory=new Promise(resolve=>secondHistory=resolve);
    race={summaries:0,earlier:nextSummary(1,generation1),latest:nextSummary(2,generation2),history:nextHistory,gate,release,secondHistory};
    await page.evaluate(()=>document.dispatchEvent(new Event('visibilitychange')));
    const retried=await Promise.race([reachedSecondHistory.then(()=>true),new Promise(resolve=>setTimeout(()=>resolve(false),3000))]);
    const during={top:await digits('[data-stat-platform="windows"]'),curve:await page.locator('[data-chart]').nth(1).locator('output').innerText()};
    report.checks.push({language,refreshBoundary:{retried,summaries:race.summaries,during}});
    assert(retried,'Mixed summary/history generations were accepted: '+JSON.stringify(during));
    assert.equal(during.top,data.downloads.windows,'Summary changed while a matching history was pending');
    assert.equal(during.curve,current,'History changed while a matching summary was pending');
    release();await page.waitForFunction(expected=>Number(document.querySelector('[data-stat-platform="windows"]').textContent.replace(/[^0-9]/g,''))===expected,data.downloads.windows+2);
    await page.waitForFunction(expected=>document.querySelectorAll('[data-chart]')[1].querySelector('output').textContent.includes('Windows '+expected),String(data.downloads.windows+2));
    assert.equal(await digits('[data-stat="downloads"]'),data.downloads.total+2);
    const alignedCurve=await page.locator('[data-chart]').nth(1).locator('output').innerText();
    const priorStatus=await page.locator('[data-stats-updated]').textContent();
    const generation3=new Date(Date.parse(data.updatedAt)+180000).toISOString();
    const generation4=new Date(Date.parse(data.updatedAt)+240000).toISOString();
    const mismatchedHistory=structuredClone(sourceHistory);mismatchedHistory.updatedAt=generation4;
    for(const point of mismatchedHistory.points)if(point[2]!=null)point[2]+=4;
    race={summaries:0,earlier:nextSummary(3,generation3),latest:nextSummary(3,generation3),history:mismatchedHistory,gate:Promise.resolve(),release:()=>{},secondHistory:()=>{}};
    await page.evaluate(()=>document.dispatchEvent(new Event('visibilitychange')));
    await page.waitForFunction(previous=>document.querySelector('[data-stats-updated]').textContent!==previous,priorStatus);
    assert.equal(race.summaries,2,'The refresh boundary retry must be bounded');
    assert.equal(await digits('[data-stat="downloads"]'),data.downloads.total+2,'A failed pair replaced the last complete total');
    assert.equal(await digits('[data-stat-platform="windows"]'),data.downloads.windows+2);
    assert.equal(await page.locator('[data-chart]').nth(1).locator('output').innerText(),alignedCurve);
    report.checks.push({language,persistentlyMixedPair:'retained the complete previous snapshot after two attempts'});race=null;
   }
  }
  assert.deepEqual(report.errors,[]);report.success=true;
 }finally{
  race?.release();await browser?.close();await write('report.json',report);
  const files=[];async function inventory(dir){for(const entry of await fs.readdir(dir,{withFileTypes:true})){assert(!entry.isSymbolicLink());const file=path.join(dir,entry.name);if(entry.isDirectory())await inventory(file);else{const data=await fs.readFile(file);files.push({path:path.relative(scratch,file),bytes:data.length,sha256:createHash('sha256').update(data).digest('hex')});}}}await inventory(scratch);
  await write('scratch-manifest.json',{schema:'ptb-test-scratch-files/1',files});await write('run.json',{...marker,state:'ready',test_outcome:report.success?'completed':'failed'});
  const cleanup=spawnSync('powershell.exe',['-NoProfile','-ExecutionPolicy','Bypass','-File',path.join(root,'scripts/cleanup_test_scratch.ps1'),'-RunDirectory',out],{windowsHide:true,encoding:'utf8'});assert.equal(cleanup.status,0,cleanup.stdout+cleanup.stderr);
  console.log(JSON.stringify({out,...report}));
 }
}
main().catch(error=>{console.error(error);process.exitCode=1});
