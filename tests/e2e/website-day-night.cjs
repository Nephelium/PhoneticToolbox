// Archived E2E script for the historical day/night preview (docs/archive/website-day-night-preview/).
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const out = process.env.PTB_DESIGN_OUT, scratch = process.env.PTB_DESIGN_SCRATCH;
const origin = 'http://127.0.0.1:8765';
const report = {checks:[],layouts:[],errors:[],unavailable:[],success:false};
function record(name) {report.checks.push(name);console.log(name);}
(async()=>{
 const context = await chromium.launchPersistentContext(path.join(scratch,'profile'),{executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,viewport:{width:1440,height:1000},colorScheme:'light'});
 try {
  const page=await context.newPage();
  page.on('pageerror',e=>report.errors.push(e.message));
  page.on('response',r=>{if(r.status()>=400){const message=`${r.status()} ${r.url()}`;if(/site-stats|api\/v1\/feedback/.test(r.url()))report.unavailable.push(message);else report.errors.push(message);}});
  await page.goto(origin+'/design-preview/',{waitUntil:'domcontentloaded'});
  await page.waitForURL('**/day-night-preview.html');
  await page.evaluate(()=>document.fonts.ready);
  await page.waitForFunction(()=>[...document.querySelectorAll('.scene img')].every(i=>i.complete&&i.naturalWidth));
  const parity = JSON.parse(await fs.readFile('temporary-site/design-preview/content-parity.json','utf8'));
  assert(parity.controls_identical&&parity.text_order_identical&&parity.media_identical);report.parity=parity;
  await page.screenshot({path:path.join(out,'desktop-day.png')});
  assert.equal(await page.locator('.site-header .brand').innerText(),'PhoneticToolbox');
  assert.equal(await page.locator('h1 .sr-only').innerText(),'语音学工具箱');
  report.nav=await page.locator('.site-header nav>a').allTextContents();
  assert.equal(report.nav.length,9);
  report.headerHeight=await page.locator('.site-header').evaluate(e=>e.getBoundingClientRect().height);
  assert(report.headerHeight<=65,`header ${report.headerHeight}`);
  record('Complete original text, controls, media and nine navigation entries preserved; compact brand and original title');
  assert(!(await page.locator('.macos-help summary').isVisible()));await page.locator('.download.macos').focus();assert(await page.locator('.macos-install-popover').isVisible());await page.keyboard.press('Escape');
  await page.locator('.site-header .brand').focus();await page.mouse.click(600,160);await page.mouse.move(0,0);
  await page.screenshot({path:path.join(out,'desktop-day.png')});
  const geometry=()=>page.evaluate(()=>({y:scrollY,height:document.documentElement.scrollHeight,title:document.querySelector('h1').getBoundingClientRect().height}));
  const before=await geometry();
  const dayField=await page.locator('.painted-world').evaluate(e=>getComputedStyle(e).backgroundColor);
  await page.locator('.theme-toggle').click();await page.waitForTimeout(180);
  const opacity=await page.locator('.scene-night').evaluate(e=>+getComputedStyle(e).opacity);assert(opacity>0&&opacity<1);
  const movingField=await page.locator('.painted-world').evaluate(e=>getComputedStyle(e).backgroundColor);
  assert.notEqual(movingField,dayField);
  await page.waitForFunction(()=>getComputedStyle(document.querySelector('.scene-night')).opacity==='1');
  assert.notEqual(movingField,await page.locator('.painted-world').evaluate(e=>getComputedStyle(e).backgroundColor));
  assert.deepEqual(await geometry(),before);
  await page.screenshot({path:path.join(out,'desktop-night.png')});
  await page.reload({waitUntil:'domcontentloaded'});assert.equal(await page.locator('html').getAttribute('data-theme'),'night');
  await page.locator('.theme-toggle').click();
  record('Theme interpolates, preserves geometry and scroll position, and persists after reload');
  for(const selector of ['.reels-day .reel-left','.reels-day .reel-right']){
   const reel=page.locator(selector),a=await reel.evaluate(e=>getComputedStyle(e).transform);await page.waitForTimeout(150);assert.notEqual(await reel.evaluate(e=>getComputedStyle(e).transform),a);
  }
  await page.locator('.motion-toggle').click();assert.equal(await page.locator('.reel-left').first().evaluate(e=>getComputedStyle(e).animationPlayState),'paused');
  assert.equal(await page.locator('.motion-toggle').innerText(),'播放动效');
  await page.locator('.motion-toggle').click();await page.mouse.wheel(0,340);await page.waitForFunction(()=>scrollY>200);
  assert(parseFloat(await page.locator('.scene-art').evaluate(e=>e.style.marginTop))>0);
  await page.locator('#phonation').scrollIntoViewIfNeeded();await page.waitForFunction(()=>document.querySelector('.scene').classList.contains('motion-paused'));
  record('Both recorder reels rotate; manual/offscreen pause and native wheel parallax work');
  assert.equal(await page.locator('.world-painting').count(),1);
  assert.equal(await page.locator('.world-tile').count(),0);
  for(const selector of ['.scene','.world-scroll']){
   const mask=await page.locator(selector).evaluate(e=>getComputedStyle(e).maskImage);
   assert(mask.includes('.svg')&&!mask.includes('gradient'),mask);
  }
  assert.equal(await page.locator('.world-painting').evaluate(e=>getComputedStyle(e).opacity),'1');
  for(const selector of ['#features','#tutorials','#lab','#methods','#faq','#updates','#next','#feedback','#contact','.author-note','.site-stats','.site-footer']){
   assert(await page.locator(selector).evaluate(e=>!!e.closest('.painted-world')),selector);
  }
  const scenery=[];
  for(const selector of ['#phonation','#feedback','.site-stats']){
   await page.locator(selector).evaluate(e=>e.scrollIntoView({block:'start',behavior:'instant'}));
   await page.waitForTimeout(80);
   const metrics=await page.locator('.world-scroll').evaluate(e=>({top:e.getBoundingClientRect().top,bottom:e.getBoundingClientRect().bottom,viewport:innerHeight,background:getComputedStyle(e.firstElementChild).backgroundRepeat}));
   assert(metrics.top>=0&&metrics.top<100&&metrics.bottom>=metrics.viewport-2,JSON.stringify(metrics));
   assert.equal(metrics.background,'no-repeat');scenery.push({selector,...metrics});
  }
  report.scenery=scenery;
  record('One intact, non-repeating backdrop stays behind the gallery, support sections and footer');
  await page.locator('#phonation').scrollIntoViewIfNeeded();
  await page.waitForTimeout(800);
  assert((await page.locator('.screen-link').evaluateAll(es=>es.map(e=>getComputedStyle(e).transform))).every(value=>value==='none'));
  await page.screenshot({path:path.join(out,'phonation-day.png')});
  assert(await page.locator('.reading-toggle span').isVisible());
  assert((await page.locator('.reading-toggle').boundingBox()).height>=44);
  await page.locator('.reading-toggle').click();assert(await page.locator('.reading-menu').isVisible());
  await page.screenshot({path:path.join(out,'reading-menu-day.png')});await page.keyboard.press('Escape');assert(!(await page.locator('.reading-menu').isVisible()));
  const sound=page.locator('#lab .sound-play').first();await sound.click();
  await page.waitForFunction(()=>[...document.querySelectorAll('#lab audio')].some(a=>a.currentTime>0));
  await page.locator('#lab audio').evaluateAll(items=>items.forEach(a=>a.pause()));
  const video=page.locator('video').first();await video.scrollIntoViewIfNeeded();await video.evaluate(v=>v.play());
  await page.waitForFunction(()=>document.querySelector('video').currentTime>.1);
  const videoGeometry=await video.evaluate(v=>({width:v.clientWidth,height:v.clientHeight,naturalWidth:v.videoWidth,naturalHeight:v.videoHeight}));
  assert.equal(videoGeometry.naturalWidth,1280);assert.equal(videoGeometry.naturalHeight,720);
  assert(Math.abs(videoGeometry.height-videoGeometry.width*9/16)<=1);report.videoGeometry=videoGeometry;
  await video.screenshot({path:path.join(out,'landscape-video.png')});
  await page.locator('.theme-toggle').click();assert.equal(await video.evaluate(v=>v.paused),false);await video.evaluate(v=>v.pause());
  await page.waitForTimeout(1000);await page.screenshot({path:path.join(out,'vocal-night.png')});
  const screen=page.locator('[data-screen]').first();await screen.click();assert(await page.locator('#screen-viewer').isVisible());await page.keyboard.press('Escape');assert(!(await page.locator('#screen-viewer').isVisible()));
  await page.locator('#faq details').first().locator('summary').click();assert.equal(await page.locator('#faq details').first().getAttribute('open'),'');
  await page.locator('#updates [role=tab]').first().focus();await page.keyboard.press('End');assert.equal(await page.locator('#updates [role=tab]').last().getAttribute('aria-selected'),'true');
  record('Existing audio, video, screenshot viewer, FAQ and release keyboard navigation remain functional');
  for(const id of ['phonation','tutorials','methods','faq','updates','next','feedback','contact']){
   await page.locator('#'+id).scrollIntoViewIfNeeded();await page.waitForTimeout(900);await page.screenshot({path:path.join(out,id+'-night.png')});
  }
  assert.equal(await page.locator('#feedback-email').evaluate(e=>getComputedStyle(e,'::placeholder').color),await page.locator('.feedback-paper label').first().evaluate(e=>{const probe=document.createElement('span');probe.style.color='var(--dn-muted)';e.append(probe);const color=getComputedStyle(probe).color;probe.remove();return color;}));
  for(const theme of ['day','night']){
   if(await page.locator('html').getAttribute('data-theme')!==theme)await page.locator('.theme-toggle').click();
   await page.waitForTimeout(1000);
   const buttonContrast=await page.evaluate(()=>{
    const lum=rgb=>{const c=rgb.match(/[\d.]+/g).slice(0,3).map(v=>+v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);return c[0]*.2126+c[1]*.7152+c[2]*.0722;};
    return ['.web-entry','.download','.tutorial-intro','.tutorial-available','.sound-play','.note-button','.reading-toggle','.header-github'].map(selector=>{
     const e=document.querySelector(selector),fg=getComputedStyle(e).color;
     let surface=e,bg='rgba(0, 0, 0, 0)';
     while(surface){
      const own=getComputedStyle(surface),before=getComputedStyle(surface,'::before');
      const painted=before.display!=='none'&&before.content!=='none'&&before.content!=='normal'&&before.backgroundColor!=='rgba(0, 0, 0, 0)';
      bg=painted?before.backgroundColor:own.backgroundColor;
      if(bg!=='rgba(0, 0, 0, 0)')break;
      surface=surface.parentElement;
     }
     const a=lum(fg),b=lum(bg);return{selector,fg,bg,ratio:(Math.max(a,b)+.05)/(Math.min(a,b)+.05)};
    });
   });buttonContrast.forEach(r=>assert(r.ratio>=4.5,JSON.stringify({theme,...r})));report[theme+'ButtonContrast']=buttonContrast;
   for(const width of [320,390,768,1024,1440,1920]){
    await page.setViewportSize({width,height:1000});await page.evaluate(()=>scrollTo({top:0,behavior:'instant'}));await page.waitForTimeout(100);
    const dims=await page.evaluate(()=>({viewport:innerWidth,content:document.documentElement.scrollWidth,clipped:[...document.querySelectorAll('.showcase-copy,.screen-stage,.content-section,.sound-play,.tutorial-channel,.feedback-paper,.release-paper:not([hidden]),.next-example,.contact-card')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&(r.left<-.5||r.right>innerWidth+.5);}).map(e=>e.className)}));report.layouts.push({theme,...dims});
    assert(dims.content<=width,JSON.stringify({theme,...dims}));
    assert.deepEqual(dims.clipped,[],JSON.stringify({theme,...dims}));
    if(width===390){
     await page.screenshot({path:path.join(out,`mobile-${theme}.png`)});
     for(const id of ['phonation','tutorials','feedback']){
      await page.locator('#'+id).evaluate(e=>e.scrollIntoView({block:'start',behavior:'instant'}));await page.waitForTimeout(900);
      await page.screenshot({path:path.join(out,`mobile-${id}-${theme}.png`)});
     }
    }
   }
   const ratios=await page.evaluate(()=>{
    const css=getComputedStyle(document.documentElement);
    function luminance(value){let hex=value.trim().slice(1);if(hex.length===3)hex=[...hex].map(v=>v+v).join('');const c=hex.match(/../g).slice(0,3).map(v=>parseInt(v,16)/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);return c[0]*.2126+c[1]*.7152+c[2]*.0722;}
    return [['--dn-ink','--dn-bg'],['--dn-muted','--dn-bg'],['--dn-muted','--dn-paper'],['--dn-accent-ink','--dn-accent']].map(([fg,bg])=>{const a=luminance(css.getPropertyValue(fg)),b=luminance(css.getPropertyValue(bg));return{fg,bg,ratio:(Math.max(a,b)+.05)/(Math.min(a,b)+.05)};});
   });ratios.forEach(r=>assert(r.ratio>=4.5,JSON.stringify({theme,...r})));report[theme+'Contrast']=ratios;
  }
  record('Twelve viewport/theme layouts without horizontal overflow; primary text and buttons meet AA contrast');
  await page.emulateMedia({reducedMotion:'reduce'});assert.equal(await page.locator('.reel-left').first().evaluate(e=>getComputedStyle(e).animationName),'none');
  await page.locator('.theme-toggle').click();assert.equal(await page.locator('.scene-night').evaluate(e=>getComputedStyle(e).transitionDuration),'0s');
  await page.evaluate(()=>localStorage.removeItem('ptb-design-day-night'));await page.emulateMedia({colorScheme:'dark'});await page.reload({waitUntil:'domcontentloaded'});assert.equal(await page.locator('html').getAttribute('data-theme'),'night');
  await page.emulateMedia({colorScheme:'light'});await page.waitForFunction(()=>document.documentElement.dataset.theme==='day');
  await page.locator('.theme-toggle').click();await page.emulateMedia({colorScheme:'dark'});await page.emulateMedia({colorScheme:'light'});assert.equal(await page.locator('html').getAttribute('data-theme'),'night');
  record('Reduced-motion and system preference settings work; explicit choice takes precedence');
  const fallback=await context.browser().newContext({javaScriptEnabled:false,viewport:{width:390,height:1000}});
  try{const p=await fallback.newPage();await p.goto(origin+'/day-night-preview.html');assert(await p.locator('h1').isVisible());assert.equal(await p.locator('.site-header nav>a').count(),9);assert.equal(await p.locator('audio').count(),await page.locator('audio').count());}finally{await fallback.close();}
  record('Original content and navigation retained with JavaScript disabled');
  assert.deepEqual(report.errors,[]);report.success=true;
 }finally{await fs.writeFile(path.join(out,'report.json'),JSON.stringify(report,null,2)+'\n');await context.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
