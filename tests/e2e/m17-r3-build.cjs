// Verify static publication of curated content; no source file is modified.
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
(async()=>{
 const root=path.resolve(__dirname,'../..'),out=path.join(root,'output/validation/m17-r3','build-'+Date.now());await fs.mkdir(out,{recursive:true});
 const {build,preview}=await import(pathToFileURL(path.join(root,'frontend/node_modules/vite/dist/node/index.js'))),catalog=JSON.parse(await fs.readFile(path.join(root,'frontend/src/modules/ipa-plus/data/catalog.json'),'utf8'));
 const id=value=>catalog.entries.find(e=>e.system==='ipa'&&e.insertText===value&&!e.isExample).id;
 const content={version:1,entries:{[id('p')]:{notesZh:'源码内容分发验证',media:{audio:'m17-media/demo.wav'}},[id('b')]:{media:{video:'m17-media/demo.webm'}},[id('t')]:{media:{audio:'m17-media/demo.wav',video:'m17-media/demo.webm'}}}};
 const dist=path.join(out,'frontend');
 await build({root:path.join(root,'frontend'),plugins:[{name:'m17-build-fixture-only',enforce:'pre',load(file){if(file.split('?')[0].replaceAll('\\','/').endsWith('/ipa-plus/data/symbol-content.json'))return JSON.stringify(content);}}],build:{outDir:dist,emptyOutDir:false},logLevel:'error'});
 const assets=[];async function scan(dir){for(const item of await fs.readdir(dir,{withFileTypes:true})){const file=path.join(dir,item.name);if(item.isDirectory())await scan(file);else if(/\.(js|html)$/.test(item.name))assets.push(await fs.readFile(file,'utf8'));}}await scan(dist);
 assert(assets.some(x=>x.includes('源码内容分发验证')));assert(!assets.some(x=>/__m17_author|X-M17-Session|m17-author-server|音标内容维护/.test(x)),'ordinary build excludes owner editor and write API');
 const server=await preview({root:path.join(root,'frontend'),build:{outDir:dist},preview:{host:'127.0.0.1',port:0},logLevel:'error'}),{chromium}=require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright')),browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true}),page=await browser.newPage({viewport:{width:1920,height:1080}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 try{
  await page.goto(server.resolvedUrls.local[0]+'#M17');await page.locator('.m17-body[data-loaded=true][data-font-ready=true]').waitFor();await page.getByLabel('点击播放',{exact:true}).check();
  for(const value of ['p','b','t']){
   await page.locator(`[data-symbol-id="${id(value)}"]`).click();
   await page.waitForFunction(()=>{const a=document.querySelector('dialog .reference-playback audio');return a?.currentTime>0&&a.readyState>=2;});
   assert((await page.locator('dialog audio').getAttribute('src')).includes('/ipa-reference-media/'));
   await page.locator('dialog .gram .heat').waitFor();await page.locator('dialog .tract svg path').first().waitFor({state:'attached'});
   const sample=async seconds=>page.evaluate(async t=>{
    const audio=document.querySelector('dialog audio');
    audio.pause();audio.currentTime=t;
    await new Promise(resolve=>audio.addEventListener('seeked',resolve,{once:true}));
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    return [...document.querySelectorAll('dialog .tract svg g path[d]')].map(path=>path.getAttribute('d')).join(' ');
   },seconds);
   const onset=await sample(.04),vowel=await sample(.24);
   assert(onset.length>500 && onset!==vowel,'recorded geometry follows a paused seek');
   if(value==='p')await page.screenshot({path:path.join(out,'tract-original-1920.png')});
   assert.equal(await page.locator('dialog video').count(),0);
   await page.keyboard.press('Escape');
  }
  assert.equal((await fetch(server.resolvedUrls.local[0]+'__m17_author/content',{method:'PUT',headers:{'Content-Type':'application/json'},body:'{}'})).status,404);assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(out,'report.json'),JSON.stringify({passed:true,dist,checks:['curated source content included in static production build','owner editor and write API absent from normal build, PUT 404','original recordings and aligned figures on the static 1920x1080 playback page'],errors},null,2));console.log(out);
 }finally{await browser.close();await new Promise(r=>server.httpServer.close(r));}
})().catch(e=>{console.error(e);process.exitCode=1;});
