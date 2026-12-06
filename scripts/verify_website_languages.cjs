// Focused multilingual landing-page checks in a task-owned Chrome profile.
const fs=require('node:fs/promises'),path=require('node:path'),http=require('node:http');
const assert=require('node:assert/strict'),{spawnSync}=require('node:child_process'),{createHash}=require('node:crypto');
const root=path.resolve(__dirname,'..'),site=process.env.WEBSITE_DIRECTORY||path.join(root,'temporary-site');
const publicOrigin=process.env.WEBSITE_ORIGIN?.replace(/\/?$/,'/'),readOnly=Boolean(publicOrigin||process.env.WEBSITE_READONLY);
const userAgent='Mozilla/5.0 PTB-Website-Verify';
const {chromium}=require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const MarkdownIt=require(path.join(root,'frontend/node_modules/markdown-it'));
const notesMarkdown=new MarkdownIt({html:false});
async function main(){
 const out=path.join(root,'output/validation/website','languages-'+Date.now()),scratch=path.join(out,'scratch');
 await fs.mkdir(scratch,{recursive:true});
 const write=(name,value)=>fs.writeFile(path.join(out,name),JSON.stringify(value,null,2)+'\n');
 const marker={schema:'ptb-test-run/1',owner_pid:process.pid,state:'active',started_at:new Date().toISOString(),recipe:'Multilingual website: shared media, static text, downloads, language/anchor navigation and owned Chrome; production checks are read-only'};
 await write('run.json',marker);
 let server,browser,page;const pendingRequests=new Set(),report={success:false,checks:[],errors:[],requests:[]};
 try{
  if(!publicOrigin){server=http.createServer(async(req,res)=>{
   try{
    const url=new URL(req.url,'http://localhost');
    if(url.pathname==='/site-stats-history.json'){const now=Math.floor(Date.now()/1000);return res.writeHead(200,{'Content-Type':'application/json'}).end(JSON.stringify({schema:1,points:[[now-3600,1200,50,20,19,1,2],[now,1234,56,23,20,2,3]]}));}
    if(url.pathname==='/voxfigura-stats-history.json'){const now=Math.floor(Date.now()/1000);return res.writeHead(200,{'Content-Type':'application/json'}).end(JSON.stringify({schema:1,points:[[now-3600,80,40,10,50],[now,100,50,15,53]]}));}
    if(url.pathname==='/site-stats.json')return res.writeHead(200,{'Content-Type':'application/json'}).end(JSON.stringify({schema:1,startedAt:'2026-10-12T00:00:00Z',updatedAt:new Date().toISOString(),pageViews:1234,webUses:23,downloads:{total:61,portable:40,installer:16,macos:2,ime:3},github:{count:20},voxfigura:{pageViews:100,downloads:50,webUses:15,github:{count:53}}}));
    if(url.pathname.startsWith('/api/'))return res.writeHead(400,{'Content-Type':'application/json'}).end(JSON.stringify({detail:'invalid_email'}));
    const pathname=process.env.WEBSITE_DIRECTORY?url.pathname.replace(/^\/site-releases\/r[0-9a-f]{16}\//,'/'):url.pathname;
    const file=path.resolve(site,'.'+decodeURIComponent(pathname)+(pathname.endsWith('/')?'index.html':''));
    assert(file.startsWith(site+path.sep));const data=await fs.readFile(file);
    const types={'.html':'text/html; charset=utf-8','.js':'application/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.svg':'image/svg+xml','.png':'image/png','.webp':'image/webp','.jpg':'image/jpeg','.ttf':'font/ttf','.woff2':'font/woff2','.wav':'audio/wav','.mp4':'video/mp4','.json':'application/json'};
    const headers={'Content-Type':types[path.extname(file)]||'application/octet-stream','Accept-Ranges':'bytes'};
    if(req.headers.range){const match=/^bytes=(\d+)-(\d*)$/.exec(req.headers.range);assert(match);const start=+match[1],end=match[2]?Math.min(+match[2],data.length-1):data.length-1;if(start>=data.length)return res.writeHead(416,{'Content-Range':`bytes */${data.length}`}).end();res.writeHead(206,{...headers,'Content-Range':`bytes ${start}-${end}/${data.length}`,'Content-Length':end-start+1}).end(data.subarray(start,end+1));}
    else res.writeHead(200,{...headers,'Content-Length':data.length}).end(data);
   }catch(error){res.writeHead(404).end();}
  });
  // This host can allocate low ephemeral ports that browsers intentionally ban.
  // Use an ordinary high loopback port; never disable browser port protection.
  for(let attempt=0;attempt<32;attempt++){
   try{await new Promise((resolve,reject)=>{const failed=error=>reject(error);server.once('error',failed);server.listen(20000+Math.floor(Math.random()*30000),'127.0.0.1',()=>{server.off('error',failed);resolve();});});break;}
   catch(error){if(!['EACCES','EADDRINUSE'].includes(error.code)||attempt===31)throw error;}
  }
  }
  const origin=publicOrigin||'http://127.0.0.1:'+server.address().port+'/';report.origin=origin;report.readOnly=readOnly;
  browser=await chromium.launchPersistentContext(path.join(scratch,'profile'),{executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,viewport:{width:1600,height:1000},reducedMotion:'reduce',userAgent});
  report.browser=browser.browser().version();page=await browser.newPage();
  page.on('request',request=>pendingRequests.add(request.url()));page.on('requestfinished',request=>pendingRequests.delete(request.url()));page.on('requestfailed',request=>pendingRequests.delete(request.url()));
  page.on('pageerror',error=>report.errors.push(error.message));
  if(readOnly)page.on('request',request=>{if(!['GET','HEAD'].includes(request.method()))report.errors.push('Unexpected write request: '+request.method()+' '+request.url());});
  page.on('response',response=>{if(response.status()>=400&&!response.url().includes('/api/v1/feedback/'))report.requests.push({url:response.url(),status:response.status()});});
  const translations=(await fs.readdir(path.join(root,'temporary-site/locales'))).filter(name=>name.endsWith('.json')).map(name=>name.slice(0,-5));
  // Public assets have a separate transfer phase; UI assertions keep their default deadlines.
  report.networkLoads=[];
  async function navigate(target,address){
   const started=Date.now();await target.goto(address,{waitUntil:'domcontentloaded'});
   await target.waitForLoadState('load',{timeout:publicOrigin?120000:30000});
   report.networkLoads.push({address,seconds:(Date.now()-started)/1000,fullLoad:true});
  }
  async function chooseLanguage(language){await page.locator('.language-switch').click();await page.locator('.language-option[hreflang="'+language+'"]').click();}
  for(const language of ['zh',...translations]){
   const address=origin+(language==='zh'?'':language+'/');
   await page.setViewportSize({width:1600,height:1000});
   await navigate(page,address);await page.evaluate(()=>document.fonts.ready);
   const popup=page.locator('#voxfigura-popup');
   if(language==='zh'){
    assert.equal(await popup.evaluate(e=>e.open),true,'First visit in zh auto-opens VoxFigura popup once');
    assert.equal(await page.evaluate(()=>localStorage.getItem('ptb-voxfigura-popup-seen-v1')),'1');
   }else{
    assert.equal(await popup.evaluate(e=>e.open),false,language+': returning user must not see auto-popup again');
    await page.evaluate(()=>{location.hash='#voxfigura';});
    await popup.locator('[data-vf-close]').first().waitFor({state:'visible'});
   }
   assert.equal(await popup.locator('.vf-cta').getAttribute('href'),'https://www.zhihu.com/hackathon/project/159?activity_code=zhihu_hackathon_2026_p3');
   assert.equal(await popup.locator('.vf-video').getAttribute('href'),'https://b23.tv/4boLpJ7');
   assert.match(await popup.locator('.vf-video').getAttribute('rel'),/noopener/);
   await popup.locator('.vf-thumb img').evaluateAll(async es=>{for(const e of es){e.loading='eager';await e.decode().catch(()=>{});}});
   assert(await popup.locator('.vf-thumb img').evaluateAll(es=>es.length===3&&es.every(e=>e.complete&&e.naturalWidth>=600)));
   await page.screenshot({path:path.join(out,language+'-voxfigura-popup-1600.png'),animations:'disabled'});
   await page.keyboard.press('Escape');
   assert.equal(await popup.evaluate(e=>e.open),false);
   assert.equal(await page.locator('html').getAttribute('lang'),language==='zh'?'zh-CN':language);
   assert.equal(await page.locator('.language-switch').count(),1);
   assert.equal(await page.locator('.language-option').count(),translations.length+1);
   assert.equal(await page.locator('.web-entry small').count(),0);
   assert.equal(await page.locator('.download.primary').getAttribute('href'),'/releases/windows-x64/'+JSON.parse(await fs.readFile(path.join(site,'assets/downloads.json'),'utf8')).version+'/PhoneticToolbox-windows-x64.exe');
   assert.equal(await page.locator('.download.macos').getAttribute('href'),'/releases/macos-arm64/3.1.1/PhoneticToolbox-3.1.1-macos14-arm64-preview.zip');
   assert((await page.locator('.ime-platform').first().getAttribute('href')).includes('/0.1.9/'));
   assert((await page.locator('.ime-platform').nth(3).getAttribute('href')).includes('/0.1.9/'));
   const guideStyle=await page.locator('.ime-guide-button').evaluate(e=>{const s=getComputedStyle(e);return {bg:s.backgroundColor,border:parseFloat(s.borderTopWidth)};});
   assert(guideStyle.bg!=='rgba(0, 0, 0, 0)'&&guideStyle.border>=1,'IME guide link must keep visible button styling');
   assert.equal(await page.locator('[data-screen]').count(),34);
   assert.equal(await page.locator('[data-release-tab]').count(),10);
   assert.equal(await page.locator('[data-release-tab]').first().getAttribute('data-release-tab'),'release-panel-320');
   const release=page.locator('#release-panel-320'),suffix=language==='zh'?'':'.'+language;
   const notes=(await fs.readFile(path.join(root,'release/notes/3.2.0'+suffix+'.md'),'utf8')).replace(/^# [^\n]+\n+/,'');
   const expected=await page.evaluate(markup=>new DOMParser().parseFromString(markup,'text/html').body.textContent,notesMarkdown.render(notes));
   const normalize=text=>text.replace(/[\s↗]+/g,'');
   assert.equal(normalize(await release.locator('.release-content').textContent()),normalize(expected),'Every approved release-note paragraph must be present');
   assert.equal(await release.locator('.release-content h4').count(),7);assert.equal(await release.locator('.release-content li').count(),20);
   const linkHrefs=await release.locator('.release-content a[target="_blank"]').evaluateAll(els=>els.map(a=>a.getAttribute('href')));
   assert(linkHrefs.includes('https://www.zhihu.com/hackathon/project/159?activity_code=zhihu_hackathon_2026_p3'),language+': Zhihu Hackathon link must be present');
   assert(!linkHrefs.includes('https://www.phonetictoolbox.com/voxfigura/'),language+': release notes should guide via Zhihu Hackathon rather than direct /voxfigura/');
   assert.equal(await release.locator('video,audio').count(),0,'The song belongs in the playground, outside the release notes');
   const inversion=page.locator('#vocal-tract-demo'),movie=page.locator('#next-ipa-demo');
   assert((await inversion.locator('source').getAttribute('src')).endsWith('v3.1.5-inversion-nimen-shi-jiwei.mp4'));
   assert.equal(await inversion.getAttribute('preload'),'none');assert.equal(await inversion.getAttribute('autoplay'),null);
   assert((await movie.locator('source').getAttribute('src')).endsWith('v3.1.5-human-is-cat-stella.mp4'));
   assert.equal(await movie.getAttribute('preload'),'none');assert.equal(await movie.getAttribute('autoplay'),null);
   for(const width of [1600,390]){
    await page.setViewportSize({width,height:1000});await page.locator('.vowel-card').scrollIntoViewIfNeeded();
    await page.locator('.vowel-card').screenshot({path:path.join(out,language+'-inversion-'+width+'.png'),animations:'disabled'});
    await page.locator('#next-ipa').scrollIntoViewIfNeeded();
    await page.locator('#next-ipa').screenshot({path:path.join(out,language+'-cat-mv-'+width+'.png'),animations:'disabled'});
    await release.locator('h3').scrollIntoViewIfNeeded();await page.screenshot({path:path.join(out,language+'-320-notes-'+width+'.png'),animations:'disabled'});
    await release.locator('.release-content li').last().scrollIntoViewIfNeeded();await page.screenshot({path:path.join(out,language+'-320-notes-end-'+width+'.png'),animations:'disabled'});
   }
   await inversion.evaluate(v=>{v.muted=true;v.load();});await page.waitForFunction(()=>document.getElementById('vocal-tract-demo').readyState>=2,{},{timeout:publicOrigin?120000:30000});
   assert(Math.abs(await inversion.evaluate(v=>v.duration)-1.40)<.1);assert.equal(await inversion.evaluate(v=>v.videoWidth),1280);assert.equal(await inversion.evaluate(v=>v.videoHeight),720);
   await inversion.evaluate(v=>v.play());await page.waitForFunction(()=>document.getElementById('vocal-tract-demo').currentTime>.1);await inversion.evaluate(v=>v.pause());
   await movie.evaluate(v=>{v.muted=true;v.load();});await page.waitForFunction(()=>document.getElementById('next-ipa-demo').readyState>=2,{},{timeout:publicOrigin?120000:30000});
   assert(Math.abs(await movie.evaluate(v=>v.duration)-132)<.05);assert.equal(await movie.evaluate(v=>v.videoWidth),1920);assert.equal(await movie.evaluate(v=>v.videoHeight),1080);
   await movie.evaluate(v=>v.play());await page.waitForFunction(()=>document.getElementById('next-ipa-demo').currentTime>.1);await movie.evaluate(v=>v.pause());
   await movie.evaluate(v=>{v.currentTime=120;});await page.waitForFunction(()=>Math.abs(document.getElementById('next-ipa-demo').currentTime-120)<.1);
   await movie.evaluate(v=>{v.currentTime=0;});
   report.checks.push(language+': complete 3.2.0 notes match the approved Markdown; Lab 1.40s inversion video and #next-ipa 132s/1080p movie play and seek; wide/narrow notes and video captured');
   for(const width of [1920,1600,1551,1550,1440,1280,1200,1100,1024,900,850,801,800,768,600,480,390,360,320]){
    await page.setViewportSize({width,height:1000});await page.evaluate(()=>scrollTo(0,0));await page.waitForTimeout(70);
    const layout=await page.evaluate(()=>{
     const rect=e=>{const r=e.getBoundingClientRect();return {x:r.x,y:r.y,right:r.right,bottom:r.bottom,width:r.width,height:r.height};};
     const brandSpan=document.querySelector('.site-header .brand > span');
     const br=document.createRange();br.selectNodeContents(brandSpan);const btr=br.getBoundingClientRect();
     const hitRight=document.elementsFromPoint(Math.max(1,btr.right-2),btr.top+btr.height/2).map(el=>el.className||el.tagName);
     const drawerBtn=document.querySelector('.nav-drawer-toggle');
     return {width:innerWidth,mode:document.querySelector('.site-header').dataset.layout,scroll:document.documentElement.scrollWidth,header:rect(document.querySelector('.site-header')),brand:rect(document.querySelector('.site-header .brand')),brandText:{right:btr.right,left:btr.left,hitRight},language:rect(document.querySelector('.language-switch')),github:rect(document.querySelector('.header-actions .header-github')),drawer:drawerBtn?rect(drawerBtn):null,actions:rect(document.querySelector('.header-actions')),links:[...document.querySelectorAll('.site-header nav>a')].map(rect),downloads:[...document.querySelectorAll('.download,.web-entry')].map(rect)};
    });
    assert(layout.scroll<=width+1,JSON.stringify({language,width,layout}));
    assert(layout.brand.right<=layout.actions.x+1,JSON.stringify({language,width,layout}));
    assert(layout.brandText.right<=layout.actions.x+1,JSON.stringify({language,width,layout}));
    assert(!layout.brandText.hitRight.some(c=>String(c).includes('header-actions')||String(c).includes('language-switch')||String(c).includes('nav-drawer')),JSON.stringify({language,width,hitRight:layout.brandText.hitRight}));
    for(const box of [layout.language,...layout.downloads])assert(box.x>=-1&&box.right<=width+1&&box.width>0,JSON.stringify({language,width,box}));
    if(width<=767){
     assert(layout.header.height<=70,JSON.stringify({language,width,header:layout.header}));
     assert(layout.drawer&&layout.drawer.width>0&&layout.drawer.height>=44&&layout.drawer.right<=width+1,JSON.stringify({language,width,drawer:layout.drawer}));
     assert(Math.abs((layout.drawer.y+layout.drawer.height/2)-(layout.language.y+layout.language.height/2))<2,JSON.stringify({language,width,layout}));
    }else{
     for(const box of [layout.github,...layout.links])assert(box.x>=-1&&box.right<=width+1&&box.width>0,JSON.stringify({language,width,box}));
     assert(Math.abs((layout.github.y+layout.github.height/2)-(layout.language.y+layout.language.height/2))<2,JSON.stringify({language,width,layout}));
     assert.equal(layout.links.length,8);
     if(layout.mode==='stacked')assert(layout.links.every(box=>box.y>=layout.actions.bottom-2),JSON.stringify({language,width,layout}));
     else assert(layout.links.every(box=>box.right<=layout.actions.x+1&&box.x>=layout.brand.right-1),JSON.stringify({language,width,layout}));
     assert(Math.max(...layout.links.map(box=>box.y))<Math.min(...layout.links.map(box=>box.bottom)),JSON.stringify({language,width,layout}));
    }
    if(language==='ja'){
     const title=await page.locator('.ja-heading').evaluate(element=>{
      const copy=element.closest('.hero-copy').getBoundingClientRect();const spans=[...element.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE||node.nodeName==='EM').map(node=>{const range=document.createRange();range.selectNodeContents(node);const rect=range.getBoundingClientRect();return {left:rect.left,right:rect.right,lines:range.getClientRects().length};});
      return {font:parseFloat(getComputedStyle(element).fontSize),copy:{left:copy.left,right:copy.right},spans};
     });
     assert(title.font>=(width<=480?26:36),JSON.stringify({width,title}));assert(title.spans.length===2);
     assert(title.spans.every(span=>span.lines===1&&span.left>=title.copy.left-2&&span.right<=title.copy.right+2),JSON.stringify({width,title}));
    }
    if([1600,1200,1024,768,390,320].includes(width))await page.screenshot({path:path.join(out,language+'-home-'+width+'.png'),animations:'disabled'});
   }
   for(const width of [390,320]){
    await page.setViewportSize({width,height:844});await page.evaluate(()=>scrollTo(0,0));
    await page.locator('.nav-drawer-toggle').click();
    const drawerBox=await page.locator('.nav-drawer-panel').boundingBox();
    assert(drawerBox&&drawerBox.x>=0&&drawerBox.x+drawerBox.width<=width+1,JSON.stringify({language,width,drawerBox}));
    assert.equal(await page.locator('.nav-drawer-link').count(),9);
    if(width===390)await page.screenshot({path:path.join(out,language+'-mobile-drawer.png'),animations:'disabled'});
    await page.keyboard.press('Escape');assert.equal(await page.locator('.nav-drawer').getAttribute('open'),null);
   }
   report.checks.push(language+': nineteen viewport widths, zero brand/action collision down to 320px, mobile drawer + desktop nav, download versions, 34 screenshots and ten releases');
   for(const width of [1200,800,390,320]){
    await page.setViewportSize({width,height:1000});await page.evaluate(()=>scrollTo(0,0));await page.locator('.language-switch').click();
    const menu=await page.locator('.language-options').boundingBox();assert(menu.x>=0&&menu.x+menu.width<=width+1,JSON.stringify({language,width,menu}));
    if(width===390)await page.screenshot({path:path.join(out,language+'-language-menu.png'),animations:'disabled'});
    await page.keyboard.press('Escape');
   }
  }
  if(readOnly){
   for(const from of ['zh-CN',...translations])for(const to of ['zh-CN',...translations]){
    await navigate(page,origin+(from==='zh-CN'?'':from+'/')+'#methods');await chooseLanguage(to);
    await page.waitForFunction(language=>document.documentElement.lang===language&&!location.hash&&scrollY<2,to);
    assert.equal(new URL(page.url()).hash,'');assert((await page.evaluate(()=>scrollY))<2);
   }
   const defaultContext=await browser.browser().newContext({locale:'ja-JP',viewport:{width:1200,height:1000},userAgent});
   await defaultContext.addInitScript(()=>localStorage.setItem('ptb-website-language','en'));
   const defaultPage=await defaultContext.newPage();await navigate(defaultPage,origin);await defaultPage.waitForTimeout(200);
   assert.equal(await defaultPage.locator('html').getAttribute('lang'),'zh-CN');assert.equal(new URL(defaultPage.url()).pathname,'/');
   await defaultContext.close();
   report.checks.push('Default root remains Simplified Chinese with Japanese browser locale and saved English preference; nine language selections clear the old section and start at the page top');
   await navigate(page,origin+'ja/');await page.evaluate(()=>document.fonts.ready);
   const fonts=await page.locator('#next .next-comparison-heading p,#next .next-comparison-heading strong,.author-note p,.author-note strong').evaluateAll(elements=>elements.map(element=>getComputedStyle(element).fontFamily));
   assert(fonts.length>5&&fonts.every(font=>font.includes('Yu Gothic')&&!/Whisper|Playful|KuaiLe/.test(font)));
   await page.locator('#faq-drawer > summary').click();await page.locator('#faq details .faq-list details').nth(1).locator('summary').click();assert((await page.locator('#faq').innerText()).includes('公開ベータテスト'));
   const audio=page.locator('audio').first();await audio.evaluate(element=>element.play());await page.waitForFunction(()=>document.querySelector('audio').currentTime>0);await audio.evaluate(element=>element.pause());
   await page.locator('#next-spectrogram > summary').click();
   for(const width of [1600,390]){await page.setViewportSize({width,height:1000});for(const section of ['a-small-note','next'])await page.locator('#'+section).screenshot({path:path.join(out,'ja-'+section+'-'+width+'.png'),animations:'disabled'});}
   report.checks.push('Japanese font consistency, current public-beta FAQ and real published WAV decoding/playback');
   for(const language of ['zh',...translations]){
    const context=await browser.browser().newContext({javaScriptEnabled:false,viewport:{width:390,height:844},userAgent}),np=await context.newPage();
    await navigate(np,origin+(language==='zh'?'':language+'/'));
    assert.equal(await np.locator('html').getAttribute('lang'),language==='zh'?'zh-CN':language);
    await np.locator('.language-switch').click();assert(await np.locator('.language-option').first().isVisible());assert.equal(await np.locator('[data-screen]').count(),34);assert.equal(await np.locator('#voxfigura-popup').evaluate(e=>e.open),false);await context.close();
   }
   await page.setViewportSize({width:1600,height:1000});
   await page.locator('.site-stats').scrollIntoViewIfNeeded();
   await page.waitForFunction(()=>document.querySelectorAll('.site-stats .chart-line').length===9&&document.querySelectorAll('.site-stats .chart-empty[hidden]').length===4,{},{timeout:15000});
   await page.locator('.site-stats').screenshot({path:path.join(out,'ja-site-stats-1600.png'),animations:'disabled'});
   report.checks.push('All three published routes remain readable and the language dropdown works without JavaScript; live stats curves render; no API writes or external feedback sent');
   assert.deepEqual(report.errors,[]);assert.deepEqual(report.requests,[]);report.success=true;return;
  }
  await page.setViewportSize({width:1600,height:1000});await navigate(page,origin+'en/#methods');
  await page.waitForFunction(()=>document.querySelector('[data-stat="views"]').textContent==='1,334');
  assert.equal(await page.locator('[data-stat="web"]').innerText(),'38');
  assert.equal(await page.locator('[data-stat="stars"]').innerText(),'73');
  assert.equal(await page.locator('#release-panel-320 .release-preview-note').count(),0);
  const slider=page.locator('[data-chart="views"] input[type=range]');await slider.scrollIntoViewIfNeeded();await slider.focus();await page.waitForFunction(()=>!document.querySelector('[data-chart="views"] input[type=range]').disabled);await page.keyboard.press('Home');assert((await page.locator('[data-chart="views"] output').innerText()).length>0);await page.keyboard.press('End');
  report.checks.push('English number formatting and shared history-slider keyboard navigation use consistent local fixtures');
  await chooseLanguage('zh-CN');await page.waitForURL('**/index.html');assert.equal(await page.locator('html').getAttribute('lang'),'zh-CN');assert((await page.evaluate(()=>scrollY))<2);
  await chooseLanguage('en');await page.waitForURL('**/en/index.html');assert.equal(await page.locator('html').getAttribute('lang'),'en');assert((await page.evaluate(()=>scrollY))<2);
  await page.locator('.language-switch').focus();await page.keyboard.press('ArrowDown');assert(await page.locator('.language-picker').getAttribute('open')!==null);await page.keyboard.press('Escape');assert.equal(await page.locator('.language-picker').getAttribute('open'),null);
  report.checks.push('Language round-trip uses real static links, clears the old hash and starts at the top');
  const catalog=page.locator('.reference-catalog').first();await catalog.locator('summary').click();
  const search=catalog.locator('input[type=search]');await search.fill('no-result-phonetics-fixture');assert((await catalog.innerText()).includes('No matching sources'));
  await search.fill('');await catalog.locator('summary').click();
  await page.locator('[data-release-tab]').nth(1).click();assert.equal(await page.locator('[data-release-tab]').nth(1).getAttribute('aria-selected'),'true');
  await page.locator('#feedback-email').fill('research@example.invalid');await page.locator('#feedback-code-send').click();await page.waitForFunction(()=>document.getElementById('feedback-status').textContent.includes('valid email'));
  assert(await page.getByRole('button',{name:'Choose images',exact:true}).isVisible());
  assert.equal(await page.locator('#feedback-file-name').innerText(),'No images selected');
  report.checks.push('English citation empty state, release switching and invalid-email validation; no external email or feedback sent');
  await page.route('https://player.bilibili.com/**',route=>route.fulfill({status:200,contentType:'text/html',body:'<!doctype html><title>Local player fixture</title>'}));
  await page.locator('.tutorial-idle-trigger').click();assert((await page.locator('.tutorial-status').innerText()).includes('introduction'));
  assert((await page.locator('.tutorial-screen iframe').getAttribute('title')).includes('introduction'));
  report.checks.push('Interactive tutorial TV trigger creates the correct English player title; external player body is a local fixture');
  const audio=page.locator('audio').first();await audio.evaluate(element=>element.play());await page.waitForFunction(()=>document.querySelector('audio').currentTime>0);await audio.evaluate(element=>element.pause());
  assert(!(await page.locator('.audio-status').first().innerText()).match(/[\u3400-\u9fff]/));
  const preview=page.locator('[data-screen]').first();await preview.click();assert(await page.locator('#screen-viewer').isVisible());await page.keyboard.press('Escape');
  report.checks.push('Real WAV playback and English audio status; full screenshot viewer opens and closes');
  for(const width of [1600,390]){await page.setViewportSize({width,height:1000});for(const section of ['tutorials','lab','next','feedback']){await page.locator('#'+section).scrollIntoViewIfNeeded();await page.waitForTimeout(80);await page.locator('#'+section).screenshot({path:path.join(out,'en-'+section+'-'+width+'.png'),animations:'disabled'});}}
  const nojs=await browser.browser().newContext({javaScriptEnabled:false,viewport:{width:390,height:844}}),np=await nojs.newPage();await navigate(np,origin+'en/');
  assert.equal(await np.locator('html').getAttribute('lang'),'en');await np.locator('#faq-drawer > summary').click();assert((await np.locator('#faq').innerText()).includes('Portable or installer?'));assert(await np.locator('.language-switch').isVisible());assert.equal(await np.locator('[data-screen]').count(),34);
  assert.equal(await np.locator('.macos-help-toggle, .hero-platform-meta').count(),0);assert((await np.locator('#download-tip-macos').textContent()).includes('3.1.1'));
  assert.equal(await np.locator('.release-paper[role="tabpanel"]:visible').count(),10);
  assert.equal(await np.locator('.tour-panel[role="tabpanel"]:visible').count(),17);
  await np.locator('.nav-drawer-toggle').click();assert.equal(await np.locator('.nav-drawer-link:visible').count(),9);
  await nojs.close();
  report.checks.push('Without JavaScript: English content, macOS install guide in DOM, all 10 release panels, all 17 tour panels, mobile drawer and language menu remain available');
  if(translations.includes('ja')){
   for(const from of ['zh-CN',...translations])for(const to of ['zh-CN',...translations]){
    if(from===to)continue;
    await navigate(page,origin+(from==='zh-CN'?'':from+'/')+'#methods');await chooseLanguage(to);
    await page.waitForFunction(language=>document.documentElement.lang===language&&!location.hash&&scrollY<2,to);assert.equal(new URL(page.url()).hash,'');
   }
   report.checks.push('All six directed language switches clear the old section and start at the top');
   await navigate(page,origin+'ja/');await page.setViewportSize({width:1600,height:1000});
   const japaneseFonts=await page.locator('#next .next-comparison-heading p,#next .next-comparison-heading strong,.author-note p,.author-note strong').evaluateAll(elements=>elements.map(element=>getComputedStyle(element).fontFamily));
   assert(japaneseFonts.length>5);assert(japaneseFonts.every(font=>font.includes('Yu Gothic')&&!/Whisper|Playful|KuaiLe/.test(font)),JSON.stringify(japaneseFonts));
   await page.waitForFunction(()=>document.querySelector('[data-stat="views"]').textContent==='1,334');
  assert.equal(await page.locator('[data-stat="web"]').innerText(),'38');
  assert.equal(await page.locator('[data-stat="stars"]').innerText(),'73');
  assert.equal(await page.locator('#release-panel-320 .release-preview-note').count(),0);
   const jc=page.locator('.reference-catalog').first();await jc.locator('summary').click();await jc.locator('input[type=search]').fill('no-match-fixture');assert((await jc.innerText()).includes('該当する出典がありません'));await jc.locator('summary').click();
   await page.locator('#feedback-email').fill('research@example.invalid');await page.locator('#feedback-code-send').click();await page.waitForFunction(()=>document.getElementById('feedback-status').textContent.includes('有効なメールアドレス'));
   assert(await page.getByRole('button',{name:'画像を選択',exact:true}).isVisible());assert.equal(await page.locator('#feedback-file-name').innerText(),'画像は選択されていません');
   await page.locator('#tutorial-intro').click();assert((await page.locator('#tutorial-status').innerText()).includes('紹介'));
   const ja=page.locator('audio').first();await ja.evaluate(element=>element.play());await page.waitForFunction(()=>document.querySelector('audio').currentTime>0);await ja.evaluate(element=>element.pause());assert((await page.locator('.audio-status').first().innerText()).includes('一時停止'));
   await page.locator('[data-release-tab]').nth(1).click();assert((await page.locator('.release-paper[role=tabpanel]:visible').innerText()).includes('Intensity'));
   await page.locator('[data-release-tab="release-panel-310"]').click();assert((await page.locator('.release-paper[role=tabpanel]:visible').innerText()).includes('言語地図'));
   await page.locator('#next-spectrogram > summary').click();
   for(const width of [1600,390]){await page.setViewportSize({width,height:1000});for(const section of ['tutorials','lab','next','feedback','a-small-note']){await page.locator('#'+section).scrollIntoViewIfNeeded();await page.locator('#'+section).screenshot({path:path.join(out,'ja-'+section+'-'+width+'.png'),animations:'disabled'});}await page.locator('.next-comparison-heading').screenshot({path:path.join(out,'ja-comparison-copy-'+width+'.png'),animations:'disabled'});}
   report.checks.push('Japanese live interaction: statistics, citation empty state, feedback error/attachment controls, tutorial title, WAV pause state and release notes');
   const context=await browser.browser().newContext({javaScriptEnabled:false,viewport:{width:390,height:844}}),jp=await context.newPage();await navigate(jp,origin+'ja/');await jp.locator('#faq-drawer > summary').click();assert((await jp.locator('#faq').innerText()).includes('ポータブル版とインストーラー'));await jp.locator('.language-switch').click();assert(await jp.locator('.language-option[hreflang="en"]').isVisible());await context.close();
   report.checks.push('Without JavaScript: Japanese content and native language dropdown remain usable');
  }
  assert.deepEqual(report.errors,[]);assert.deepEqual(report.requests,[]);report.success=true;
 }catch(error){report.failure=String(error);report.pendingRequests=[...pendingRequests];report.readyState=await page?.evaluate(()=>document.readyState).catch(()=>undefined);await page?.screenshot({path:path.join(out,'failure.png')}).catch(()=>{});throw error;}
 finally{
  await browser?.close();if(server)await new Promise(resolve=>server.close(resolve));await write('report.json',report);
  const files=[];async function inventory(dir){for(const entry of await fs.readdir(dir,{withFileTypes:true})){assert(!entry.isSymbolicLink());const file=path.join(dir,entry.name);if(entry.isDirectory())await inventory(file);else{const data=await fs.readFile(file);files.push({path:path.relative(scratch,file),bytes:data.length,sha256:createHash('sha256').update(data).digest('hex')});}}}await inventory(scratch);
  await write('scratch-manifest.json',{schema:'ptb-test-scratch-files/1',files});await write('run.json',{...marker,state:'ready',test_outcome:report.success?'completed':'failed'});
  const cleanup=spawnSync('powershell.exe',['-NoProfile','-ExecutionPolicy','Bypass','-File',path.join(root,'scripts/cleanup_test_scratch.ps1'),'-RunDirectory',out],{windowsHide:true,encoding:'utf8'});assert.equal(cleanup.status,0,cleanup.stdout+cleanup.stderr);
  console.log(JSON.stringify({out,...report}));
 }
}
main().catch(error=>{console.error(error);process.exitCode=1});
